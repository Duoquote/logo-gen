"""Safer settings after the local model process crashes, and what we remember about it.

A native crash (an access violation in a CUDA kernel or in bitsandbytes, a CUDA error that
leaves the GPU context unusable, the system killing the process for memory) can't be caught
in Python, so local models run in a separate process (runner.py) that the server restarts
(supervisor.py). This module decides what to retry with: one image at a time, then one
resolution notch down, then memory-saving modes. It keeps, per model and device, the
settings that last crashed and the safest ones that worked, so the next job starts there.

Standard library only (plus the library database): the server imports it on cloud-only installs.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace

from logo_gen import library, system
from logo_gen.local_models.registry import LocalModel

# 0: as loaded normally. 1: VAE slicing and tiling, and attention slicing where the pipeline has it.
# 2: also sequential CPU offload.
LEVELS = {0: "", 1: "low-memory VAE and attention", 2: "sequential CPU offload"}
# Crashes one job may recover from before its remaining images are marked failed.
MAX_RETRIES = 4


@dataclass(frozen=True)
class RunSettings:
    batch: int
    resolution: int
    level: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> RunSettings:
        return cls(int(d["batch"]), int(d["resolution"]), int(d.get("level") or 0))

    def describe(self) -> str:
        parts = ["one image at a time" if self.batch == 1 else f"in batches of {self.batch}", f"at {self.resolution} px"]
        if self.level:
            parts.append(f"with {LEVELS[self.level]}")
        return " ".join(parts)

    def what_changed(self, before: RunSettings) -> str:
        """'one image at a time, at 768 px': the parts that differ from `before`."""
        parts = []
        if self.batch != before.batch:
            parts.append("one image at a time" if self.batch == 1 else f"in batches of {self.batch}")
        if self.resolution != before.resolution:
            parts.append(f"at {self.resolution} px")
        if self.level != before.level:
            parts.append(f"with {LEVELS[self.level]}")
        return ", ".join(parts) or self.describe()


def max_level(spec: LocalModel, device: str) -> int:
    # Sequential offload needs an accelerator, and fails on bitsandbytes 4-bit weights.
    if spec.pipeline == "fake":
        return 2
    return 2 if device == "cuda" and spec.sequential_offload else 1


def next_settings(spec: LocalModel, cur: RunSettings, device: str | None = None) -> RunSettings | None:
    """The next rung down after a crash at `cur`, or None when there is nothing safer left to try."""
    if cur.batch > 1:
        return replace(cur, batch=1)
    lower = [r for r in spec.sizes if r < cur.resolution]
    if lower:
        return replace(cur, resolution=max(lower))
    if cur.level < max_level(spec, device or system.device_kind()):
        return replace(cur, level=cur.level + 1)
    return None


def device_key() -> str:
    """What the crash history is keyed on besides the model: the device kind and the GPU's name."""
    kind = system.device_kind()
    gpu = system.gpu() if kind == "cuda" else {}
    return f"{kind}:{gpu['name']}" if gpu.get("name") else kind


def learned(spec: LocalModel) -> dict | None:
    return library.get_local_safety(spec.id, device_key())


def _day(ts: float) -> str:
    t = time.localtime(ts)
    return f"{time.strftime('%b', t)} {t.tm_mday}"


def start_settings(spec: LocalModel, batch: int, resolution: int) -> tuple[RunSettings, str | None]:
    """What a job should start with: the request, made no riskier than what worked after the last crash."""
    want = RunSettings(max(1, batch), resolution, 0)
    data = learned(spec)
    safe = data.get("safe") if data else None
    if not safe:
        return want, None
    known = RunSettings.from_dict(safe)
    start = RunSettings(min(want.batch, known.batch), min(want.resolution, known.resolution), known.level)
    if start == want:
        return want, None
    when = (data.get("crashed") or {}).get("at") or data.get("updated_at") or time.time()
    return start, (f"{spec.name}: started {start.what_changed(want)}, because it crashed with larger settings "
                   f"on {_day(when)}. Reset this on the Models page.")


def record_crash(spec: LocalModel, settings: RunSettings, cause: str) -> None:
    data = learned(spec) or {}
    data["crashed"] = settings.to_dict() | {"cause": cause, "at": time.time()}
    data["crashes"] = int(data.get("crashes") or 0) + 1
    safe = data.get("safe")
    if safe and RunSettings.from_dict(safe) == settings:
        # It crashed at what we thought was safe: that is not known-good any more.
        data.pop("safe", None)
    library.save_local_safety(spec.id, device_key(), data)


def record_success(spec: LocalModel, settings: RunSettings) -> None:
    data = learned(spec) or {}
    data["safe"] = settings.to_dict() | {"at": time.time()}
    library.save_local_safety(spec.id, device_key(), data)


def reset(spec: LocalModel) -> None:
    library.delete_local_safety(spec.id, device_key())


def summary(spec: LocalModel) -> dict | None:
    """For the Models page: what crashed, what we run with now, and a sentence saying so."""
    data = learned(spec)
    if not data:
        return None
    crashed, safe = data.get("crashed"), data.get("safe")
    when = _day((crashed or {}).get("at") or data["updated_at"])
    cause = f" ({crashed['cause']})" if crashed and crashed.get("cause") else ""
    if safe:
        s = RunSettings.from_dict(safe)
        default = RunSettings(spec.max_batch, spec.resolution, 0)
        text = f"Runs {s.what_changed(default) if s != default else s.describe()} after a crash{cause} on {when}."
    else:
        text = f"Crashed{cause} on {when} at every setting we tried."
    return {"text": text, "safe": safe, "crashed": crashed, "crashes": data.get("crashes", 0), "updated_at": data["updated_at"]}


def calibration_options(results: list[dict], total_gb: float | None) -> list[dict]:
    """The batch sizes worth offering after a speed test: fastest, one at a time, and fast with VRAM to spare."""
    ok = [r for r in results if r["ok"]]
    if not ok:
        return []
    fastest = min(ok, key=lambda r: r["per_image"])
    balanced = next(
        (r for r in ok if r["per_image"] <= fastest["per_image"] * 1.15
         and (not total_gb or not r["peak_gb"] or r["peak_gb"] <= total_gb * 0.8)),
        fastest,
    )
    one = ok[0]
    options, seen = [], set()
    for key, label, r in (
        ("fastest", "Fastest overall", fastest),
        ("single", "One image at a time (lowest VRAM)", one),
        ("balanced", "Fast, with VRAM to spare", balanced),
    ):
        if r["batch"] in seen:
            continue
        seen.add(r["batch"])
        options.append({"key": key, "label": label, **r})
    return options
