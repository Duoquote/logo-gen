"""Run installed local models with diffusers. One pipeline is kept in memory.

This runs inside the runner process (runner.py), never in the server: a native crash
here takes down only that process, and the server restarts it (supervisor.py).
"""

from __future__ import annotations

import gc
import sys
import threading
import time
from typing import Callable

from PIL import Image

from logo_gen import system
from logo_gen.local_models.manager import is_installed, model_dir
from logo_gen.local_models.registry import MODELS, LocalModel

_lock = threading.Lock()
_pipe = None
_pipe_key: tuple[str, int] | None = None  # (model id, memory level)

# Set by runner.py for the crash-injection tests: called before every step with
# (model id, step, batch size, resolution, memory level).
step_hook: Callable[[str, int, int, int, int], None] | None = None


def _torch():
    import torch

    return torch


def _nf4(torch, components: list[str]):
    from diffusers.quantizers import PipelineQuantizationConfig

    return PipelineQuantizationConfig(
        quant_backend="bitsandbytes_4bit",
        quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16},
        components_to_quantize=components,
    )


def _load(spec: LocalModel, level: int = 0):
    if spec.pipeline == "fake":
        from logo_gen.local_models import fake

        pipe = fake.load()
        _save_memory(pipe, spec, level, "cpu")
        return pipe
    torch = _torch()
    path = str(model_dir(spec))
    device = system.device_kind()
    if spec.support(device) == "no":
        raise RuntimeError(f"{spec.name} needs an NVIDIA GPU with CUDA.")

    if spec.pipeline == "zimage":
        from diffusers import ZImagePipeline

        pipe = ZImagePipeline.from_pretrained(path, dtype=torch.bfloat16, disable_mmap=True)
        pipe.enable_model_cpu_offload()
    elif spec.pipeline == "flux":
        from diffusers import FluxPipeline

        pipe = FluxPipeline.from_pretrained(
            path, dtype=torch.bfloat16, disable_mmap=True,
            quantization_config=_nf4(torch, ["transformer", "text_encoder_2"]),
        )
        pipe.enable_model_cpu_offload()
    elif spec.pipeline == "flux2":
        from diffusers import Flux2KleinPipeline

        if device == "cuda":
            pipe = Flux2KleinPipeline.from_pretrained(
                path, dtype=torch.bfloat16, disable_mmap=True,
                quantization_config=_nf4(torch, ["transformer", "text_encoder"]),
            )
            pipe.enable_model_cpu_offload()
        else:
            # bitsandbytes 4-bit is CUDA only; run in bf16 on Apple Silicon.
            pipe = Flux2KleinPipeline.from_pretrained(path, dtype=torch.bfloat16).to(device)
    elif spec.pipeline == "sd":
        from diffusers import AutoPipelineForText2Image

        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        pipe = AutoPipelineForText2Image.from_pretrained(
            path, dtype=dtype, variant=spec.variant,
            safety_checker=None, feature_extractor=None, requires_safety_checker=False,
        )
        pipe = pipe.to(device)
    else:
        raise ValueError(f"unknown pipeline {spec.pipeline}")
    pipe.set_progress_bar_config(disable=True)
    _save_memory(pipe, spec, level, device)
    return pipe


def _save_memory(pipe, spec: LocalModel, level: int, device: str) -> None:
    """Turn on the memory-saving modes for a level (safety.LEVELS) that this pipeline has."""
    if level >= 1:
        vae = getattr(pipe, "vae", None)
        for name in ("enable_slicing", "enable_tiling"):
            fn = getattr(vae, name, None)
            if fn:
                try:
                    fn()
                except Exception:  # noqa: BLE001  (some VAEs don't support it; skip that mode)
                    pass
        # Attention slicing only helps UNet pipelines; the transformer ones already use SDPA.
        if spec.pipeline in ("sd", "fake") and hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
    if level >= 2 and (device == "cuda" or spec.pipeline == "fake"):
        pipe.enable_sequential_cpu_offload()


def _free() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def unload(model_id: str | None = None) -> None:
    global _pipe, _pipe_key
    with _lock:
        if model_id is None or (_pipe_key and _pipe_key[0] == model_id):
            _pipe = None
            _pipe_key = None
            _free()


def loaded() -> str | None:
    return _pipe_key[0] if _pipe_key else None


def _get(spec: LocalModel, level: int, on_status: Callable[[str], None]):
    global _pipe, _pipe_key
    if _pipe_key == (spec.id, level) and _pipe is not None:
        return _pipe
    if _pipe is not None:
        on_status("Unloading previous model")
    _pipe = None
    _pipe_key = None
    _free()
    on_status(f"Loading {spec.name} (first run takes a while)")
    _pipe = _load(spec, level)
    _pipe_key = (spec.id, level)
    return _pipe


def is_oom(e: BaseException) -> bool:
    return "OutOfMemoryError" in type(e).__name__ or "out of memory" in str(e).lower()


# A CUDA error other than out-of-memory leaves the context unusable: every later call fails
# too, so the runner process has to be restarted, the same as after a native crash.
_FATAL = ("cuda error", "illegal memory access", "device-side assert", "unspecified launch failure",
          "cublas_status", "cudnn_status", "cuda driver", "misaligned address", "an illegal instruction")


def is_fatal(e: BaseException) -> bool:
    text = f"{type(e).__name__}: {e}".lower()
    return not is_oom(e) and any(k in text for k in _FATAL)


def _run(
    pipe, spec: LocalModel, prompts: list[str], seeds: list[int], on_step, should_stop,
    negatives: list[str] | None = None, options: dict | None = None, level: int = 0,
) -> list[Image.Image]:
    """One pipeline call: one image per (prompt, seed) pair.

    Prompts arrive fully written (prompting/render.py adds the logo framing).
    `options` can override steps, guidance and resolution from the model's
    prompt profile. Negative prompts are only passed when guidance is on,
    because distilled models at guidance 0 or 1 ignore them anyway.
    """
    options = options or {}
    steps = int(options.get("steps") or spec.steps)
    guidance = float(options.get("guidance", spec.guidance))
    size = int(options.get("resolution") or spec.resolution)
    if spec.pipeline == "fake":
        generators: list = list(seeds)
    else:
        torch = _torch()
        # CPU generators give the same image for a seed on every device.
        generators = [torch.Generator("cpu").manual_seed(int(s)) for s in seeds]

    def callback(p, step: int, timestep, kwargs):
        on_step(step + 1, steps)
        if should_stop():
            p._interrupt = True
        elif step_hook and step + 1 < steps:
            step_hook(spec.id, step + 2, len(seeds), size, level)
        return kwargs

    if step_hook:
        step_hook(spec.id, 1, len(seeds), size, level)
    kwargs = dict(
        prompt=list(prompts),
        num_inference_steps=steps,
        guidance_scale=guidance,
        height=size,
        width=size,
        num_images_per_prompt=1,
        generator=generators,
        callback_on_step_end=callback,
    )
    if negatives and guidance > 1.0 and any(negatives):
        kwargs["negative_prompt"] = list(negatives)
    if spec.pipeline == "flux":
        kwargs["max_sequence_length"] = 256
    return list(pipe(**kwargs).images)


def _run_stepping_down(
    pipe, spec, prompts, seeds, on_step, on_status, should_stop, negatives, options, level, on_images, offset=0,
) -> int:
    """Run a batch; on out-of-memory, free VRAM and retry as two halves, down to one image.

    Images go to on_images(first index, images) as each sub-batch finishes, so a crash
    later in the batch doesn't lose them. Returns how many were made.
    """
    try:
        images = _run(pipe, spec, prompts, seeds, on_step, should_stop, negatives, options, level)
    except Exception as e:
        if not is_oom(e):
            raise
        _free()
        if len(seeds) == 1:
            raise
        half = len(seeds) // 2
        on_status(f"Out of memory at a batch of {len(seeds)}; retrying in batches of {half}")
        made = _run_stepping_down(pipe, spec, prompts[:half], seeds[:half], on_step, on_status, should_stop,
                                  negatives[:half], options, level, on_images, offset)
        if should_stop():
            return made
        return made + _run_stepping_down(pipe, spec, prompts[half:], seeds[half:], on_step, on_status, should_stop,
                                         negatives[half:], options, level, on_images, offset + half)
    if should_stop():
        return 0
    on_images(offset, images)
    return len(images)


def _check(model_id: str) -> LocalModel:
    spec = MODELS.get(model_id)
    if spec is None:
        raise ValueError(f"Unknown local model {model_id}")
    if not is_installed(spec):
        raise RuntimeError(f"{spec.name} is not installed. Install it on the Models page.")
    return spec


def generate(
    model_id: str,
    prompts: list[str],
    seeds: list[int],
    on_step: Callable[[int, int], None],
    on_status: Callable[[str], None],
    should_stop: Callable[[], bool],
    on_images: Callable[[int, list[Image.Image]], None],
    negatives: list[str] | None = None,
    options: dict | None = None,
    level: int = 0,
) -> int:
    """Blocking. One image per (prompt, seed) pair, in one batched call when memory allows.

    `options["resolution"]` and `level` come from the supervisor's retry ladder (safety.py).
    """
    spec = _check(model_id)
    negatives = negatives or [""] * len(prompts)
    with _lock:
        pipe = _get(spec, level, on_status)
        size = int((options or {}).get("resolution") or spec.resolution)
        on_status(f"{spec.name}: generating a batch of {len(seeds)} at {size} px")
        return _run_stepping_down(pipe, spec, prompts, seeds, on_step, on_status, should_stop, negatives, options, level,
                                  on_images)


CALIBRATION_PROMPT = "A flat geometric logo icon of a fox head built from triangles, two colors"
CALIBRATION_SIZES = (1, 2, 3, 4, 6, 8, 12, 16)


def calibrate(
    model_id: str,
    max_batch: int,
    on_status: Callable[[str], None],
    should_stop: Callable[[], bool],
    on_row: Callable[[dict], None],
    resolution: int | None = None,
    level: int = 0,
    on_step: Callable[[int, int], None] | None = None,
) -> dict:
    """Time batch sizes 1, 2, 4, ... and record peak GPU memory for each.

    Stops at the first out-of-memory, when a batch spills past the card's
    memory (Windows then pages into shared system memory and gets very slow),
    or at max_batch. Each row also goes to on_row as soon as it is measured.
    """
    spec = _check(model_id)
    options = {"resolution": resolution} if resolution else None
    step = on_step or (lambda *_: None)
    cuda = False
    total_gb = None
    if spec.pipeline != "fake":
        torch = _torch()
        cuda = torch.cuda.is_available() and system.device_kind() == "cuda"
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if cuda else None
    results: list[dict] = []

    def add(row: dict) -> None:
        results.append(row)
        on_row(row)

    with _lock:
        t0 = time.perf_counter()
        pipe = _get(spec, level, on_status)
        on_status("Warming up")
        _run(pipe, spec, [CALIBRATION_PROMPT], [1], step, should_stop, options=options, level=level)
        load_s = time.perf_counter() - t0
        sizes = [b for b in CALIBRATION_SIZES if b <= max_batch]
        for b in sizes:
            if should_stop():
                break
            ok = [r for r in results if r["ok"] and r.get("peak_gb")]
            if total_gb and len(ok) >= 2:
                # Peak memory grows about linearly with batch size; skip a size that can't fit.
                a, z = ok[-2], ok[-1]
                per = (z["peak_gb"] - a["peak_gb"]) / (z["batch"] - a["batch"])
                predicted = z["peak_gb"] + per * (b - z["batch"])
                if predicted > total_gb:
                    add({"batch": b, "ok": False, "error": f"skipped, would need about {predicted:.1f} GB"})
                    break
            on_status(f"Testing a batch of {b}")
            _free()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            try:
                _run(pipe, spec, [CALIBRATION_PROMPT] * b, list(range(1, b + 1)), step, should_stop,
                     options=options, level=level)
            except Exception as e:
                if not is_oom(e):
                    raise
                _free()
                add({"batch": b, "ok": False, "error": "out of memory"})
                break
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_reserved() / 1e9 if cuda else None
            row = {"batch": b, "ok": True, "seconds": round(elapsed, 2), "per_image": round(elapsed / b, 2),
                   "peak_gb": round(peak, 2) if peak is not None else None}
            if total_gb and peak and peak > total_gb:
                row["note"] = "spilled past the card's memory into system RAM, so it slowed down"
            elif total_gb and peak and peak > total_gb * 0.95:
                row["note"] = "at the card's memory limit"
            add(row)
            if "note" in row:
                break
            ok = [r for r in results if r["ok"]]
            # Two sizes in a row slower per image than the best: bigger won't help.
            if len(ok) >= 3 and ok[-1]["per_image"] > min(r["per_image"] for r in ok[:-1]) and (
                ok[-2]["per_image"] > min(r["per_image"] for r in ok[:-2])
            ):
                break
    return {"model_id": model_id, "device": system.device_kind(), "vram_gb": round(total_gb, 1) if total_gb else None,
            "load_seconds": round(load_s, 1), "results": results}
