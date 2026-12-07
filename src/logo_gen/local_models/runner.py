"""The runner process: local diffusion, Real-ESRGAN and rembg, away from the server.

A native crash in PyTorch, CUDA, bitsandbytes or onnxruntime (an access violation, an
abort, the system killing the process for memory) ends the process it happens in. Running
that work here means it ends this process; the server notices, marks the images failed or
retries with safer settings, and starts a new runner (supervisor.py).

Protocol, one JSON object per line. The server writes commands to stdin:

    {"op": "generate", "id": 1, "model_id": ..., "prompts": [...], "seeds": [...],
     "negatives": [...], "options": {...}, "level": 0}
    {"op": "calibrate", "id": 2, "model_id": ..., "max_batch": 8, "resolution": 1024, "level": 0}
    {"op": "upscale", "id": 3, "src": ..., "method": ..., "scale": 4, "tile": 512}
    {"op": "rembg", "id": 4, "src": ..., "model": ..., "alpha_matting": false, "erode_pixels": 0}
    {"op": "unload", "id": 5, "model_id": null}
    {"op": "stop", "id": 1}        stop job 1 at its next step
    {"op": "exit"}

and reads events from stdout: ready, hb (a heartbeat every second), status (with a phase,
load or run), step, image (a base64 PNG), row (a speed test row), done and error. Anything
a library prints goes to stderr, which the server keeps the end of for crash reports.
When stdin closes (the server is gone) the process exits.

Test hook: LOGO_GEN_TEST_CRASH makes the process crash at a chosen step, as
``[model:]kind@step[:condition]``, several separated by ";". Kinds: segfault, abort, exit,
hang (stuck, heartbeats go on), freeze (heartbeats stop too), cuda (a CUDA error), oom.
Conditions: batch>N, res>N, level<N. Example: ``test-tiny:segfault@2:batch>1``. Naming
``upscale`` or ``rembg`` instead of a model crashes that op when it starts.
"""

from __future__ import annotations

import base64
import faulthandler
import io
import json
import os
import queue
import sys
import threading
import time

HEARTBEAT_SECONDS = 1.0

_out = None
_out_lock = threading.Lock()
_stopped: set[int] = set()
_frozen = threading.Event()


def emit(ev: dict) -> None:
    line = json.dumps(ev, separators=(",", ":"))
    with _out_lock:
        _out.write(line + "\n")
        _out.flush()


def _heartbeat() -> None:
    while True:
        time.sleep(HEARTBEAT_SECONDS)
        if not _frozen.is_set():
            emit({"ev": "hb"})


def _read_commands(commands, jobs: queue.Queue) -> None:
    for raw in commands:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except json.JSONDecodeError:
            continue
        if cmd.get("op") == "stop":
            _stopped.add(int(cmd.get("id", -1)))
        elif cmd.get("op") == "exit":
            jobs.put(None)
            return
        else:
            jobs.put(cmd)
    # stdin closed: the server is gone (or killed us on purpose). Don't outlive it holding the GPU.
    os._exit(0)


# ── Crash injection for tests ────────────────────────────────────────


class OutOfMemoryError(RuntimeError):
    """Named like torch's, so diffusion.is_oom treats it the same."""


def _parse_rules(text: str) -> list[dict]:
    rules = []
    for part in filter(None, (p.strip() for p in text.split(";"))):
        model = None
        head, _, cond = part.partition("@")
        if ":" in head:
            model, head = head.split(":", 1)
        step_text, _, cond = cond.partition(":")
        rules.append({"model": model, "kind": head, "step": int(step_text or 1), "cond": cond})
    return rules


def _matches(cond: str, batch: int, res: int, level: int) -> bool:
    if not cond:
        return True
    for op in (">", "<"):
        if op in cond:
            key, value = cond.split(op, 1)
            have = {"batch": batch, "res": res, "level": level}[key.strip()]
            return have > int(value) if op == ">" else have < int(value)
    return True


def _crash(kind: str) -> None:
    # faulthandler's helpers make a real access violation / abort and turn off the Windows
    # crash dialog first. (ctypes on Windows would catch a bad read and raise OSError instead.)
    if kind == "segfault":
        faulthandler._read_null()
    elif kind == "abort":
        faulthandler._sigabrt()
    elif kind == "exit":
        os._exit(13)
    elif kind in ("hang", "freeze"):
        if kind == "freeze":
            _frozen.set()
        while True:
            time.sleep(3600)
    elif kind == "cuda":
        raise RuntimeError("CUDA error: an illegal memory access was encountered")
    elif kind == "oom":
        raise OutOfMemoryError("CUDA out of memory (test)")


_rules: list[dict] = []


def _op_crash(op: str) -> None:
    """Crash rules can name an op instead of a model (``rembg:abort@1``) to crash the upscaler or rembg."""
    for r in _rules:
        if r["model"] == op:
            _crash(r["kind"])


def _install_crash_hook() -> None:
    rules = _parse_rules(os.environ.get("LOGO_GEN_TEST_CRASH", ""))
    _rules[:] = rules
    if not rules:
        return
    from logo_gen.local_models import diffusion

    def hook(model_id: str, step: int, batch: int, res: int, level: int) -> None:
        for r in rules:
            if (r["model"] in (None, model_id)) and r["step"] == step and _matches(r["cond"], batch, res, level):
                sys.stderr.write(f"test crash: {r['kind']} at step {step}, batch {batch}, {res} px, level {level}\n")
                sys.stderr.flush()
                _crash(r["kind"])

    diffusion.step_hook = hook


# ── Jobs ─────────────────────────────────────────────────────────────


def _png(im) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _generate(cmd: dict, should_stop) -> dict:
    from logo_gen.local_models import diffusion

    cid = cmd["id"]

    def on_images(first: int, images: list) -> None:
        for i, im in enumerate(images):
            emit({"ev": "image", "id": cid, "index": first + i, "png": _png(im)})

    made = diffusion.generate(
        cmd["model_id"], cmd["prompts"], cmd["seeds"],
        lambda step, total: emit({"ev": "step", "id": cid, "step": step, "total": total}),
        lambda text: _status(cid, text), should_stop, on_images,
        cmd.get("negatives"), cmd.get("options"), int(cmd.get("level") or 0),
    )
    return {"made": made}


def _status(cid: int, text: str) -> None:
    emit({"ev": "status", "id": cid, "text": text, "phase": "load" if text.startswith(("Loading", "Unloading")) else "run"})


def _calibrate(cmd: dict, should_stop) -> dict:
    from logo_gen.local_models import diffusion

    cid = cmd["id"]
    return diffusion.calibrate(
        cmd["model_id"], int(cmd["max_batch"]), lambda text: _status(cid, text), should_stop,
        lambda row: emit({"ev": "row", "id": cid, "row": row}),
        resolution=cmd.get("resolution"), level=int(cmd.get("level") or 0),
        on_step=lambda step, total: emit({"ev": "step", "id": cid, "step": step, "total": total}),
    )


def _upscale(cmd: dict, should_stop) -> dict:
    from pathlib import Path

    from logo_gen import upscaler

    _op_crash("upscale")
    out = upscaler.upscale_image(Path(cmd["src"]), cmd["method"], int(cmd["scale"]), int(cmd.get("tile") or 512))
    return {"path": str(out)}


def _rembg(cmd: dict, should_stop) -> dict:
    from pathlib import Path

    from logo_gen import postprocess

    _op_crash("rembg")
    out = postprocess.remove_background(Path(cmd["src"]), cmd["model"], bool(cmd.get("alpha_matting")),
                                        int(cmd.get("erode_pixels") or 0))
    return {"path": str(out)}


def _unload(cmd: dict, should_stop) -> dict:
    if "logo_gen.local_models.diffusion" in sys.modules:
        from logo_gen.local_models import diffusion

        diffusion.unload(cmd.get("model_id"))
    return {}


OPS = {"generate": _generate, "calibrate": _calibrate, "upscale": _upscale, "rembg": _rembg, "unload": _unload,
       "ping": lambda cmd, stop: {}}


def _handle(cmd: dict) -> None:
    cid = int(cmd.get("id", 0))
    fn = OPS.get(cmd.get("op", ""))
    if fn is None:
        emit({"ev": "error", "id": cid, "message": f"unknown op {cmd.get('op')}"})
        return
    try:
        result = fn(cmd, lambda: cid in _stopped)
        emit({"ev": "done", "id": cid, "result": result, "stopped": cid in _stopped})
    except Exception as e:  # noqa: BLE001
        from logo_gen.local_models.diffusion import is_fatal, is_oom

        message = getattr(e, "message", None) or str(e) or e.__class__.__name__
        sys.stderr.write(f"{e.__class__.__name__}: {message}\n")
        emit({"ev": "error", "id": cid, "message": message, "type": e.__class__.__name__,
              "oom": is_oom(e), "fatal": is_fatal(e)})
    finally:
        _stopped.discard(cid)


def main() -> int:
    global _out
    # The protocol gets its own copy of stdout; fd 1 then points at stderr, so whatever
    # PyTorch, diffusers or a C library prints can't corrupt it.
    _out = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    # Commands come in on a copy of stdin too, and the real stdin becomes NUL. On Windows a
    # thread blocked reading the stdin pipe makes anything else that touches the standard
    # handles wait for it (importing numpy did, through a subprocess call), so nothing else
    # may see that pipe.
    commands = os.fdopen(os.dup(sys.stdin.fileno()), "rb")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, sys.stdin.fileno())
    os.close(null)
    sys.stdin = open(os.devnull, encoding="utf-8")
    # Native crashes print a Python traceback to stderr before the process dies.
    faulthandler.enable(file=sys.stderr, all_threads=False)
    jobs: queue.Queue = queue.Queue()
    threading.Thread(target=_read_commands, args=(commands, jobs), daemon=True).start()
    threading.Thread(target=_heartbeat, daemon=True).start()
    if os.environ.get("LOGO_GEN_TEST_MODELS"):
        from logo_gen.local_models.registry import register_test_models

        register_test_models()
    _install_crash_hook()
    emit({"ev": "ready", "pid": os.getpid()})
    while True:
        cmd = jobs.get()
        if cmd is None:
            break
        _handle(cmd)
    # Free the GPU before exiting, so a restart right after doesn't find it busy.
    _unload({}, None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
