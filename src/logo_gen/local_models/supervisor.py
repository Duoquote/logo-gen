"""Start, watch and restart the runner processes (runner.py) that do native image work.

Two runners, each started on first use and kept alive between jobs so a loaded model stays
loaded: one for local diffusion models, one for Real-ESRGAN and rembg. Calls are blocking
(run them in a thread) and one at a time per runner.

While a call runs, the supervisor watches for three things: the process exiting (a native
crash: the exit code or signal says which), heartbeats stopping (the whole process is stuck),
and progress stopping (a step that hangs while the heartbeat thread still runs). In each case
it kills the process if needed and raises WorkerCrashed with a plain cause. A CUDA error that
the runner caught but that leaves the GPU context unusable is handled the same way.

Standard library only: the server imports this on cloud-only installs too.
"""

from __future__ import annotations

import atexit
import base64
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Callable

from logo_gen import paths, system
from logo_gen.local_models import safety
from logo_gen.local_models.registry import LocalModel
from logo_gen.spawn import NO_CONSOLE


class WorkerCrashed(Exception):
    """The runner process died, hung, or hit a GPU error it can't recover from."""

    def __init__(self, kind: str, cause: str, label: str = "local model") -> None:
        self.kind = kind  # crash | hang | fatal
        self.cause = cause
        self.label = label
        super().__init__(self.reason("running"))

    def reason(self, doing: str) -> str:
        if self.kind == "hang":
            return f"The {self.label} process stopped responding ({self.cause}) while {doing}."
        if self.kind == "fatal":
            return f"The {self.label} process hit a GPU error ({self.cause}) while {doing}."
        return f"The {self.label} process crashed ({self.cause}) while {doing}."


class WorkerError(Exception):
    """A job failed with a Python error inside the runner. The runner is fine and stays up."""

    def __init__(self, message: str, oom: bool = False) -> None:
        self.message = message
        self.oom = oom
        super().__init__(message)


# Windows NTSTATUS codes a crashed process exits with.
_NTSTATUS = {
    0xC0000005: "access violation",
    0xC00000FD: "stack overflow",
    0xC0000409: "fail-fast abort",
    0xC000001D: "illegal instruction",
    0xC0000374: "heap corruption",
    0xC0000142: "DLL initialization failed",
    0xC0000135: "a DLL was not found",
    0xC0000017: "out of system memory",
    0xC000012D: "out of page file memory",
    0xC0000094: "integer division by zero",
    0xC000013A: "interrupted",
    0xE06D7363: "unhandled C++ exception",
    0x80000003: "breakpoint",
}

_SIGNALS = {
    "SIGSEGV": "segmentation fault",
    "SIGABRT": "aborted",
    "SIGKILL": "killed, usually by the system when it runs out of memory",
    "SIGBUS": "bus error",
    "SIGILL": "illegal instruction",
    "SIGFPE": "arithmetic error",
}

# What the last lines of stderr can add about why.
_HINTS = (
    ("illegal memory access", "a CUDA illegal memory access"),
    ("device-side assert", "a CUDA device-side assert"),
    ("unspecified launch failure", "a GPU driver reset"),
    ("paging file is too small", "Windows running out of page file"),
    ("cublas_status", "a cuBLAS error"),
    ("cudnn_status", "a cuDNN error"),
    ("out of memory", "running out of memory"),
)


def describe_exit(code: int | None, stderr_tail: str = "") -> str:
    """'access violation', 'aborted after a CUDA illegal memory access', 'exit code 1'."""
    if code is None:
        what = "no exit code"
    elif os.name == "nt" and (code & 0xFFFFFFFF) in _NTSTATUS:
        what = _NTSTATUS[code & 0xFFFFFFFF]
    elif os.name == "nt" and code == 3:
        what = "aborted"  # abort() in the C runtime exits with 3 on Windows
    elif code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        what = _SIGNALS.get(name, name)
    else:
        what = f"exit code {code}"
    tail = stderr_tail.lower()
    hint = next((h for k, h in _HINTS if k in tail), None)
    return f"{what} after {hint}" if hint else what


def fatal_cause(message: str) -> str:
    text = message.lower()
    return next((h for k, h in _HINTS if k in text), "CUDA error")


_EOF = object()


def _python(env: dict) -> str:
    """The interpreter to start the runner with.

    In a venv on Windows, sys.executable is a small launcher that starts the real Python as
    its own child. Killing the launcher would leave that child running with the model on the
    GPU, so start the base interpreter directly and tell it which venv it's in, the same way
    multiprocessing does (bpo-35797).
    """
    base = getattr(sys, "_base_executable", sys.executable)
    if os.name == "nt" and base and os.path.normcase(base) != os.path.normcase(sys.executable):
        env["__PYVENV_LAUNCHER__"] = sys.executable
        return base
    return sys.executable


class Worker:
    """One runner process, started on demand. Timeouts are in seconds; tests make them short."""

    READY_TIMEOUT = 120.0
    HEARTBEAT_TIMEOUT = 30.0
    LOAD_TIMEOUT = 1800.0  # loading a model from disk; a first load of a large one takes minutes
    FIRST_STEP_TIMEOUT = 600.0  # from "generating" to the first step: text encoding and offload warm-up
    STEP_TIMEOUT = 180.0  # at least this long between steps, or 10x the slowest step so far
    OP_TIMEOUT = 900.0  # ops without steps (upscale, rembg)
    STOP_GRACE = 20.0  # after asking a job to stop, how long until the process is killed

    def __init__(self, name: str, label: str) -> None:
        self.name = name
        self.label = label
        self.proc: subprocess.Popen | None = None
        self.pid: int | None = None
        self.starts = 0
        self.model_id: str | None = None  # the model the runner has loaded, as far as we know
        self._events: queue.Queue = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=200)
        self._lock = threading.Lock()
        self._next_id = 0

    # ── Process ──────────────────────────────────────────────────────

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _start(self) -> None:
        env = os.environ.copy()
        env["LOGO_GEN_HOME"] = str(paths.ROOT)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        self._events = queue.Queue()
        self._stderr.clear()
        proc = subprocess.Popen(
            [_python(env), "-m", "logo_gen.local_models.runner"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=str(paths.ROOT),
            **NO_CONSOLE,
        )
        self.proc = proc
        self.model_id = None
        self.starts += 1
        threading.Thread(target=self._read_events, args=(proc, self._events), daemon=True,
                         name=f"{self.name}-events").start()
        threading.Thread(target=self._read_stderr, args=(proc,), daemon=True, name=f"{self.name}-stderr").start()
        deadline = time.monotonic() + self.READY_TIMEOUT
        while True:
            try:
                ev = self._events.get(timeout=max(0.05, deadline - time.monotonic()))
            except queue.Empty:
                self.kill()
                raise WorkerError(f"The {self.label} process did not start within {int(self.READY_TIMEOUT)} s.")
            if ev is _EOF:
                code = proc.wait()
                raise WorkerError(f"The {self.label} process failed to start ({describe_exit(code, self.stderr_tail())}). "
                                  f"{self.stderr_tail(1)}".strip())
            if ev.get("ev") == "ready":
                self.pid = ev.get("pid")
                return
            if time.monotonic() > deadline:
                self.kill()
                raise WorkerError(f"The {self.label} process did not start within {int(self.READY_TIMEOUT)} s.")

    @staticmethod
    def _read_events(proc: subprocess.Popen, events: queue.Queue) -> None:
        assert proc.stdout
        for raw in proc.stdout:
            try:
                events.put(json.loads(raw))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
        events.put(_EOF)

    def _read_stderr(self, proc: subprocess.Popen) -> None:
        assert proc.stderr
        for raw in proc.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self._stderr.append(line)
                print(f"[{self.name}] {line}", file=sys.stderr, flush=True)

    def stderr_tail(self, n: int = 30) -> str:
        return "\n".join(list(self._stderr)[-n:])

    def _send(self, cmd: dict) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write((json.dumps(cmd) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def kill(self) -> None:
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for pipe in (proc.stdin,):  # the reader threads close stdout and stderr when they hit EOF
            try:
                if pipe:
                    pipe.close()
            except OSError:
                pass
        self.model_id = None

    def shutdown(self, timeout: float = 10.0) -> None:
        """Ask the runner to exit (it unloads the model first), then kill it if it doesn't."""
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            self._send({"op": "exit"})
            proc.stdin.close()
            proc.wait(timeout=timeout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        self.kill()

    # ── Calls ────────────────────────────────────────────────────────

    def call(self, cmd: dict, on_event: Callable[[dict], None] | None = None,
             should_stop: Callable[[], bool] = lambda: False, steps: bool = True) -> dict:
        """Run one op in the runner and return its done event.

        Raises WorkerCrashed when the process dies, hangs or hits a fatal GPU error (it is
        dead afterwards and the next call starts a new one), and WorkerError for an ordinary
        failure. A stop request that the runner doesn't honor in time kills it.
        """
        with self._lock:
            if not self.alive():
                self._start()
            self._next_id += 1
            cid = self._next_id
            try:
                self._send(cmd | {"id": cid})
            except OSError:
                return self._died()
            if cmd.get("model_id"):
                self.model_id = cmd["model_id"]
            return self._wait(cid, on_event, should_stop, steps)

    def _died(self) -> dict:
        assert self.proc
        try:
            code = self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.kill()
            code = self.proc.returncode
        time.sleep(0.2)  # let the stderr reader catch the last lines
        self.model_id = None
        raise WorkerCrashed("crash", describe_exit(code, self.stderr_tail()), self.label)

    def _hung(self, cause: str) -> dict:
        self.kill()
        raise WorkerCrashed("hang", cause, self.label)

    def _wait(self, cid: int, on_event, should_stop, steps: bool) -> dict:
        now = time.monotonic()
        last_any = last_progress = now
        phase = "start"
        stepped = False
        slowest = 0.0
        stop_deadline: float | None = None
        last_loop = now
        while True:
            try:
                ev = self._events.get(timeout=0.2)
            except queue.Empty:
                ev = None
            now = time.monotonic()
            if now - last_loop > 10:
                # This loop wakes every 0.2 s. A long gap means the machine slept or the server
                # stalled, not that the runner hung, so don't count that time against it.
                gap = now - last_loop
                last_any += gap
                last_progress += gap
            last_loop = now
            if ev is _EOF:
                return self._died()
            if ev is not None:
                last_any = now
                kind = ev.get("ev")
                if kind != "hb" and ev.get("id") not in (None, cid):
                    continue  # left over from an earlier call
                if kind == "done":
                    return ev
                if kind == "error":
                    if ev.get("fatal"):
                        self.kill()
                        raise WorkerCrashed("fatal", fatal_cause(ev.get("message", "")), self.label)
                    raise WorkerError(ev.get("message") or "The local model failed.", bool(ev.get("oom")))
                if kind == "status":
                    phase = ev.get("phase", "run")
                    stepped = False
                    last_progress = now
                elif kind == "step":
                    if stepped:
                        slowest = max(slowest, now - last_progress)
                    stepped = True
                    phase = "run"
                    last_progress = now
                elif kind in ("image", "row"):
                    last_progress = now
                if kind != "hb" and on_event:
                    on_event(ev)
            if stop_deadline is None and should_stop():
                try:
                    self._send({"op": "stop", "id": cid})
                except OSError:
                    pass
                stop_deadline = now + max(self.STOP_GRACE, 3 * slowest)
            if stop_deadline is not None and now > stop_deadline:
                self.kill()
                return {"ev": "done", "id": cid, "result": {}, "stopped": True, "killed": True}
            # Loading can hold the GIL in C code for a while, so heartbeats get more slack there.
            if now - last_any > self.HEARTBEAT_TIMEOUT * (4 if phase in ("start", "load") else 1):
                return self._hung(f"no heartbeat for {int(now - last_any)} s")
            if not steps:
                limit = self.OP_TIMEOUT
            elif phase == "load":
                limit = self.LOAD_TIMEOUT
            elif stepped:
                limit = max(self.STEP_TIMEOUT, 10 * slowest)
            else:
                limit = self.FIRST_STEP_TIMEOUT
            if now - last_progress > limit:
                return self._hung(f"no progress for {int(now - last_progress)} s")


diffusion_worker = Worker("local-model", "local model")
tools_worker = Worker("image-tools", "image tools")
WORKERS = (diffusion_worker, tools_worker)


def shutdown_all() -> None:
    for w in WORKERS:
        w.shutdown()


atexit.register(shutdown_all)


def release(model_id: str) -> None:
    """Before a model's files are deleted: stop the runner if it has that model loaded."""
    if diffusion_worker.alive() and diffusion_worker.model_id in (model_id, None):
        diffusion_worker.shutdown()


def status() -> dict:
    w = diffusion_worker
    return {"running": w.alive(), "pid": w.pid if w.alive() else None, "model_id": w.model_id if w.alive() else None,
            "restarts": max(0, w.starts - 1)}


# ── Local diffusion ──────────────────────────────────────────────────


def generate(
    model_id: str,
    prompts: list[str],
    seeds: list[int],
    settings: safety.RunSettings,
    on_step: Callable[[int, int], None],
    on_status: Callable[[str], None],
    on_image: Callable[[int, bytes], None],
    should_stop: Callable[[], bool],
    negatives: list[str] | None = None,
    options: dict | None = None,
) -> int:
    """One batch in the runner. Images go to on_image(index, PNG bytes) as they arrive. Returns how many came back."""
    made = 0

    def on_event(ev: dict) -> None:
        nonlocal made
        kind = ev.get("ev")
        if kind == "step":
            on_step(ev["step"], ev["total"])
        elif kind == "status":
            on_status(ev["text"])
        elif kind == "image":
            made += 1
            on_image(int(ev["index"]), base64.b64decode(ev["png"]))

    opts = dict(options or {}) | {"resolution": settings.resolution}
    diffusion_worker.call(
        {"op": "generate", "model_id": model_id, "prompts": prompts, "seeds": seeds,
         "negatives": negatives or [""] * len(prompts), "options": opts, "level": settings.level},
        on_event, should_stop,
    )
    return made


def calibrate(spec: LocalModel, max_batch: int, on_status: Callable[[str], None], should_stop: Callable[[], bool],
              on_step: Callable[[int, int], None] | None = None) -> dict:
    """The speed test, in the runner, with the crash history respected and updated.

    It starts from the known-good resolution and memory mode, skips batch sizes at or above
    one that crashed, and records a crash like a generation job does. A crash after some
    sizes worked ends the test with those; a crash before any worked retries one rung safer.
    """
    start, _ = safety.start_settings(spec, max_batch, spec.resolution)
    cur = replace(start, batch=1)
    notes: list[str] = []
    history = safety.learned(spec) or {}
    crashed = history.get("crashed")
    if crashed and int(crashed.get("batch", 0)) > 1 and int(crashed["batch"]) <= max_batch:
        old = safety.RunSettings.from_dict(crashed)
        if old.resolution <= cur.resolution and old.level >= cur.level:
            max_batch = old.batch - 1
            notes.append(f"Skipped batches of {old.batch} and up: that crashed before. Reset the crash history to test them.")
    attempts = 0
    load_seconds: float | None = None
    while True:
        rows: list[dict] = []
        testing = {"batch": 1}
        t0 = time.monotonic()

        def on_event(ev: dict) -> None:
            nonlocal load_seconds
            kind = ev.get("ev")
            if kind == "status":
                text = ev["text"]
                if text.startswith("Testing a batch of "):
                    testing["batch"] = int(text.rsplit(" ", 1)[1])
                    if load_seconds is None:
                        load_seconds = round(time.monotonic() - t0, 1)
                on_status(text)
            elif kind == "row":
                rows.append(ev["row"])
            elif kind == "step" and on_step:
                on_step(ev["step"], ev["total"])

        try:
            done = diffusion_worker.call(
                {"op": "calibrate", "model_id": spec.id, "max_batch": max_batch, "resolution": cur.resolution,
                 "level": cur.level},
                on_event, should_stop,
            )
            data = done.get("result") or {"results": rows}
            break
        except WorkerCrashed as e:
            at = replace(cur, batch=testing["batch"])
            safety.record_crash(spec, at, e.cause)
            if any(r["ok"] for r in rows):
                rows.append({"batch": at.batch, "ok": False, "error": f"the local model process crashed ({e.cause})"})
                data = {"results": rows, "load_seconds": load_seconds, "vram_gb": None, "device": system.device_kind()}
                notes.append(e.reason(f"testing a batch of {at.batch}"))
                break
            attempts += 1
            nxt = safety.next_settings(spec, at)
            if nxt is None or attempts > safety.MAX_RETRIES:
                raise WorkerError(e.reason(f"warming up for the speed test at {at.resolution} px"))
            notes.append(f"{e.reason('warming up')} Retried {nxt.what_changed(at)}.")
            on_status(f"Crashed ({e.cause}); retrying {nxt.what_changed(at)}")
            cur = nxt
    results = data.get("results") or []
    ok = [r for r in results if r["ok"]]
    if ok and (crashed or attempts or any(not r["ok"] and "crashed" in (r.get("error") or "") for r in results)):
        # Part of the crash history now: the biggest batch that worked is known-good.
        safety.record_success(spec, replace(cur, batch=max(r["batch"] for r in ok)))
    vram = data.get("vram_gb")
    return data | {"model_id": spec.id, "resolution": cur.resolution, "level": cur.level, "notes": notes,
                   "options": safety.calibration_options(results, vram)}


# ── Image tools ──────────────────────────────────────────────────────


def _tool(cmd: dict, doing: str, advice: str, retry: dict | None = None) -> Path:
    """Run an image tool in its runner. After a crash, retry once (with `retry` merged in) on a fresh process."""
    try:
        return Path(tools_worker.call(cmd, steps=False)["result"]["path"])
    except WorkerCrashed:
        try:
            return Path(tools_worker.call(cmd | (retry or {}), steps=False)["result"]["path"])
        except WorkerCrashed as e:
            raise WorkerError(f"{e.reason(doing)} It crashed on a second try too. {advice}") from e


def upscale(src: Path, method: str, scale: int) -> Path:
    """Real-ESRGAN in the image-tools runner. A crash is retried once with smaller tiles."""
    return _tool({"op": "upscale", "src": str(src), "method": method, "scale": scale, "tile": 512},
                 f"upscaling with {method}", "Lanczos needs no GPU and still works.", {"tile": 256})


def remove_background(src: Path, model: str, alpha_matting: bool, erode_pixels: int) -> Path:
    """rembg (onnxruntime) in the image-tools runner. A crash is retried once."""
    return _tool({"op": "rembg", "src": str(src), "model": model, "alpha_matting": alpha_matting,
                  "erode_pixels": erode_pixels},
                 f"removing the background with {model}", "A smaller model (U2-Net) or the color key may work.")
