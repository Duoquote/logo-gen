"""A stand-in for a diffusers pipeline, for tests. It needs no weights and no PyTorch.

It takes the same call arguments the real pipelines get from diffusion.py, waits a little
per step (LOGO_GEN_TEST_STEP_SECONDS, default 0.02), calls the step callback, and draws a
square whose color comes from the seed. `memory_modes` records which memory-saving modes
the runner turned on, so tests can check them.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

from PIL import Image, ImageDraw


class _FakeVae:
    def __init__(self, modes: list[str]) -> None:
        self._modes = modes

    def enable_slicing(self) -> None:
        self._modes.append("VAE slicing")

    def enable_tiling(self) -> None:
        self._modes.append("VAE tiling")


class FakePipeline:
    def __init__(self) -> None:
        self._interrupt = False
        self.memory_modes: list[str] = []
        self.vae = _FakeVae(self.memory_modes)

    def set_progress_bar_config(self, **_) -> None:
        pass

    def enable_attention_slicing(self) -> None:
        self.memory_modes.append("attention slicing")

    def enable_sequential_cpu_offload(self) -> None:
        self.memory_modes.append("sequential offload")

    def __call__(self, prompt, num_inference_steps, height, width, generator, callback_on_step_end=None, **_):
        self._interrupt = False
        delay = float(os.environ.get("LOGO_GEN_TEST_STEP_SECONDS", "0.02"))
        for step in range(num_inference_steps):
            if self._interrupt:
                break
            time.sleep(delay)
            if callback_on_step_end:
                callback_on_step_end(self, step, step, {})
        images = []
        for seed in generator:
            s = int(seed)
            color = (s * 67 % 256, s * 131 % 256, s * 197 % 256)
            im = Image.new("RGB", (width, height), "white")
            ImageDraw.Draw(im).rectangle((width // 4, height // 4, width * 3 // 4, height * 3 // 4), fill=color)
            images.append(im)
        return SimpleNamespace(images=images)


def load() -> FakePipeline:
    return FakePipeline()
