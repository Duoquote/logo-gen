"""Local models run in a separate process. A native crash or hang there must not take the server down:
the images are retried with safer settings or marked failed with the reason, and what worked is remembered.

These use the fake test models (local_models/fake.py) and LOGO_GEN_TEST_CRASH (runner.py), so they need
no weights, no GPU and no PyTorch.
"""

import asyncio
import os
import subprocess
import sys
import threading
import time

import httpx
import pytest
from PIL import Image

from logo_gen import config, generator, library, paths, server
from logo_gen.jobs import Job
from logo_gen.local_models import registry, safety, supervisor
from logo_gen.local_models.registry import MODELS
from logo_gen.local_models.safety import RunSettings

CRASH_CAUSE = "access violation" if os.name == "nt" else "segmentation fault"


@pytest.fixture
def runner(home, monkeypatch):
    monkeypatch.setenv("LOGO_GEN_TEST_MODELS", "1")
    monkeypatch.setenv("LOGO_GEN_TEST_STEP_SECONDS", "0.01")
    monkeypatch.setenv("LOGO_GEN_DEVICE", "cpu")
    monkeypatch.delenv("LOGO_GEN_TEST_CRASH", raising=False)
    registry.register_test_models()
    for w in supervisor.WORKERS:
        w.shutdown()
        monkeypatch.setattr(w, "HEARTBEAT_TIMEOUT", 3.0)
        monkeypatch.setattr(w, "FIRST_STEP_TIMEOUT", 3.0)
        monkeypatch.setattr(w, "STEP_TIMEOUT", 1.5)
        monkeypatch.setattr(w, "STOP_GRACE", 1.5)
        monkeypatch.setattr(w, "starts", 0)
    config.update_settings({"local_batch": {"test-tiny": 4, "test-broken": 4}})
    yield supervisor.diffusion_worker
    supervisor.shutdown_all()
    for mid in ("test-tiny", "test-broken"):
        MODELS.pop(mid, None)


def crash(monkeypatch, rule: str) -> None:
    """Set the crash rule for the next runner process (the current one is stopped)."""
    monkeypatch.setenv("LOGO_GEN_TEST_CRASH", rule)
    for w in supervisor.WORKERS:
        w.shutdown()


def run_job(model: str = "local/test-tiny", directions: int = 1, per: int = 4) -> Job:
    prompts = [{"concept": f"Fox {i}", "style": "flat", "prompt": f"a fox head {i}"} for i in range(directions)]
    job = Job(id=f"j{time.monotonic_ns()}", kind="generate", title="t")
    asyncio.run(generator.run(job, prompts, [model], per))
    return job


def sizes(job: Job) -> list[int]:
    out = []
    for image_id in job.image_ids:
        with Image.open(paths.resolve_output(library.get_image(image_id)["path"])) as im:
            out.append(im.size[0])
    return out


def test_a_normal_job_runs_in_the_runner_and_keeps_it_warm(runner):
    job = run_job()
    assert len(job.image_ids) == 4 and not job.errors and not any("crash" in n for n in job.notes)
    pid = runner.pid
    job = run_job(per=2)
    assert len(job.image_ids) == 2
    assert runner.pid == pid and runner.starts == 1  # same process, model still loaded
    assert sizes(job) == [256, 256]


def test_native_crash_mid_batch_retries_one_at_a_time_and_remembers(runner, monkeypatch):
    crash(monkeypatch, "test-tiny:segfault@2:batch>1")
    job = run_job()
    # The server (this process) is fine, the runner was restarted, and every image was made one at a time.
    assert len(job.image_ids) == 4 and not job.errors
    assert runner.starts == 2
    assert any(f"crashed ({CRASH_CAUSE})" in n and "a batch of 4 at 256 px" in n for n in job.notes), job.notes
    assert any("retried one image at a time after a crash" in n for n in job.notes)
    assert job.result["recovered"][0]["to"] == {"batch": 1, "resolution": 256, "level": 0}

    spec = MODELS["test-tiny"]
    data = safety.learned(spec)
    assert data["crashed"]["batch"] == 4 and data["crashed"]["cause"] == CRASH_CAUSE
    assert data["safe"]["batch"] == 1
    assert "Runs one image at a time after a crash" in safety.summary(spec)["text"]

    # The next job starts from the known-good settings and doesn't crash again.
    job = run_job()
    assert len(job.image_ids) == 4 and not job.errors
    assert runner.starts == 2
    assert any("started one image at a time" in n for n in job.notes)

    # Reset forgets it.
    safety.reset(spec)
    assert safety.summary(spec) is None


def test_ladder_goes_batch_then_resolution_then_memory_modes(runner, monkeypatch):
    crash(monkeypatch, "test-tiny:abort@1:level<2")
    job = run_job(per=2)
    assert len(job.image_ids) == 2 and not job.errors
    assert job.result["recovered"][0]["to"] == {"batch": 1, "resolution": 192, "level": 2}
    assert job.result["recovered"][0]["crashes"] == 4
    assert sizes(job) == [192, 192]
    crashed = [n for n in job.notes if "crashed (" in n]
    assert [n.rsplit("Retried ", 1)[1] for n in crashed] == [
        "one image at a time.", "at 192 px.", "with low-memory VAE and attention.", "with sequential CPU offload.",
    ]
    assert "aborted" in crashed[0]


def test_python_oom_still_steps_down_inside_the_runner(runner, monkeypatch):
    crash(monkeypatch, "test-tiny:oom@1:batch>1")
    job = run_job()
    assert len(job.image_ids) == 4 and not job.errors
    assert runner.starts == 1  # no restart for an ordinary out-of-memory
    assert any("Out of memory at a batch of 4" in n for n in job.notes)
    assert safety.learned(MODELS["test-tiny"]) is None


def test_cuda_error_restarts_the_runner_like_a_crash(runner, monkeypatch):
    crash(monkeypatch, "test-tiny:cuda@2:batch>1")
    job = run_job()
    assert len(job.image_ids) == 4 and not job.errors
    assert runner.starts == 2
    assert any("hit a GPU error (a CUDA illegal memory access)" in n for n in job.notes)


def test_a_hung_step_is_killed_and_retried(runner, monkeypatch):
    crash(monkeypatch, "test-tiny:hang@2:batch>1")
    t0 = time.monotonic()
    job = run_job()
    assert len(job.image_ids) == 4 and not job.errors
    assert any("stopped responding (no progress for" in n for n in job.notes)
    assert time.monotonic() - t0 < 30


def test_a_frozen_process_is_caught_by_the_heartbeat(runner, monkeypatch):
    crash(monkeypatch, "test-tiny:freeze@2:batch>1")
    monkeypatch.setattr(runner, "STEP_TIMEOUT", 60.0)  # only the heartbeat can catch it
    job = run_job()
    assert len(job.image_ids) == 4 and not job.errors
    assert any("stopped responding (no heartbeat for" in n for n in job.notes)


def test_a_model_that_always_crashes_ends_failed_with_the_reason(runner, monkeypatch):
    crash(monkeypatch, "test-broken:exit@1")
    job = run_job("local/test-broken", directions=2, per=2)
    assert job.status == "error" and not job.image_ids
    assert runner.starts == 5  # the first try and four retries, then it stops
    failed = job.result["failed"]
    assert failed[0]["count"] == 4 and failed[0]["concepts"] == ["Fox 0", "Fox 1"]
    assert "crashed (exit code 13) while rendering one image at 192 px" in failed[0]["reason"]
    assert "Tried 5 times" in failed[0]["reason"]
    assert job.message == job.errors[0]
    summary = safety.summary(MODELS["test-broken"])
    assert summary["safe"] is None and "at every setting we tried" in summary["text"]


def test_cancel_stops_at_the_next_step_and_keeps_the_runner(runner, monkeypatch):
    monkeypatch.setenv("LOGO_GEN_TEST_STEP_SECONDS", "0.3")
    supervisor.shutdown_all()
    stop = threading.Event()
    steps = []

    def on_step(step, total):
        steps.append(step)
        stop.set()

    t0 = time.monotonic()
    made = supervisor.generate("test-tiny", ["a"], [1], RunSettings(1, 256), on_step, lambda m: None,
                               lambda i, b: None, stop.is_set)
    assert made == 0 and steps[0] == 1 and len(steps) <= 2
    assert time.monotonic() - t0 < 5
    assert runner.alive() and runner.starts == 1


def test_cancel_kills_a_runner_that_does_not_stop(runner, monkeypatch):
    crash(monkeypatch, "test-tiny:hang@2")
    monkeypatch.setattr(runner, "STEP_TIMEOUT", 60.0)
    stop = threading.Event()
    result = {}

    def go():
        result["made"] = supervisor.generate("test-tiny", ["a"], [1], RunSettings(1, 256), lambda *a: stop.set(),
                                             lambda m: None, lambda i, b: None, stop.is_set)

    t = threading.Thread(target=go)
    t.start()
    t.join(15)
    assert not t.is_alive() and result["made"] == 0
    assert not runner.alive()  # killed after the grace period; the next call starts a new one


def test_cancel_a_job_through_the_job(runner, monkeypatch):
    monkeypatch.setenv("LOGO_GEN_TEST_STEP_SECONDS", "0.2")
    supervisor.shutdown_all()
    job = Job(id="jc", kind="generate", title="t")

    async def go():
        task = asyncio.create_task(generator.run(job, [{"concept": "Fox", "prompt": "fox"}], ["local/test-tiny"], 4))
        for _ in range(200):
            if "step" in job.message or task.done():
                break
            await asyncio.sleep(0.05)
        assert "step" in job.message, (job.message, job.errors)
        job._cancel.set()
        await asyncio.wait_for(task, 10)

    asyncio.run(go())
    assert not job.image_ids and not job.errors


def test_speed_test_records_a_crash_and_skips_that_size_next_time(runner, monkeypatch):
    crash(monkeypatch, "test-tiny:segfault@1:batch>2")
    spec = MODELS["test-tiny"]
    data = supervisor.calibrate(spec, 4, lambda m: None, lambda: False)
    rows = {r["batch"]: r for r in data["results"]}
    assert rows[1]["ok"] and rows[2]["ok"] and not rows[3]["ok"]
    assert CRASH_CAUSE in rows[3]["error"]
    assert [o["batch"] for o in data["options"]] == [2, 1]
    learned = safety.learned(spec)
    assert learned["crashed"]["batch"] == 3 and learned["safe"]["batch"] == 2

    starts = runner.starts
    data = supervisor.calibrate(spec, 4, lambda m: None, lambda: False)
    assert [r["batch"] for r in data["results"]] == [1, 2]
    assert any("Skipped batches of 3 and up" in n for n in data["notes"])
    assert runner.starts == starts + 1  # the crashed runner restarted once, and nothing crashed again


def test_background_removal_crash_is_an_error_not_a_dead_server(runner, monkeypatch):
    crash(monkeypatch, "rembg:segfault@1")
    src = paths.GENERATED_DIR / "a.png"
    src.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), "white").save(src)
    img = library.add_image(src, "generated")

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test") as c:
            r = await c.post(f"/api/images/{img['id']}/remove-background", json={"method": "ai", "model": "u2netp"})
            assert r.status_code == 502
            assert f"crashed ({CRASH_CAUSE}) while removing the background with u2netp" in r.json()["error"]
            assert (await c.get("/api/health")).json() == {"ok": True}
            r = await c.post(f"/api/images/{img['id']}/remove-background", json={"method": "color"})
            assert r.status_code == 200

    asyncio.run(go())
    assert supervisor.tools_worker.starts == 2


def test_models_page_shows_and_resets_the_crash_history(runner, monkeypatch):
    spec = MODELS["test-tiny"]
    safety.record_crash(spec, RunSettings(4, 256), "access violation")
    safety.record_success(spec, RunSettings(1, 256))

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test") as c:
            models = (await c.get("/api/local-models")).json()["models"]
            m = next(m for m in models if m["id"] == "test-tiny")
            assert m["safety"]["text"].startswith("Runs one image at a time after a crash (access violation) on ")
            assert (await c.delete("/api/local-models/test-tiny/safety")).json()["ok"]
            models = (await c.get("/api/local-models")).json()["models"]
            assert next(m for m in models if m["id"] == "test-tiny")["safety"] is None

    asyncio.run(go())


def test_server_shutdown_stops_the_runner(runner, monkeypatch):
    async def nothing(*a, **k):
        return None

    monkeypatch.setattr(server.manager, "refresh_remote", nothing)
    monkeypatch.setattr(server, "_warm_rembg", lambda: None)
    monkeypatch.setattr(server, "_warm_catalog", nothing)

    async def go():
        async with server.lifespan(server.app):
            await asyncio.to_thread(supervisor.generate, "test-tiny", ["a"], [1], RunSettings(1, 256),
                                    lambda *a: None, lambda m: None, lambda i, b: None, lambda: False)
            proc = runner.proc
            assert proc.poll() is None
        return proc

    proc = asyncio.run(go())
    assert proc.poll() is not None


def test_the_runner_exits_when_the_server_disappears(runner):
    supervisor.generate("test-tiny", ["a"], [1], RunSettings(1, 256), lambda *a: None, lambda m: None,
                        lambda i, b: None, lambda: False)
    proc = runner.proc
    proc.stdin.close()  # what the OS does when the server process dies
    proc.wait(timeout=10)


def test_ladder_for_a_real_model():
    spec = MODELS["zimage-turbo"]
    s = RunSettings(4, 1024)
    seen = []
    while s:
        seen.append(s)
        s = safety.next_settings(spec, s, "cuda")
    assert seen == [RunSettings(4, 1024), RunSettings(1, 1024), RunSettings(1, 768), RunSettings(1, 768, 1)]
    # SD-Turbo isn't quantized, so it gets sequential offload as the last rung on CUDA, and has no lower size.
    sd = MODELS["sd-turbo"]
    assert safety.next_settings(sd, RunSettings(1, 512, 1), "cuda") == RunSettings(1, 512, 2)
    assert safety.next_settings(sd, RunSettings(1, 512, 1), "cpu") is None


def test_exit_codes_read_as_plain_causes():
    if os.name == "nt":
        assert supervisor.describe_exit(0xC0000005) == "access violation"
        assert supervisor.describe_exit(-1073741819) == "access violation"  # the same code, signed
        assert supervisor.describe_exit(3) == "aborted"
    else:
        assert supervisor.describe_exit(-11) == "segmentation fault"
        assert supervisor.describe_exit(-9).startswith("killed")
    tail = "RuntimeError: CUDA error: an illegal memory access was encountered"
    assert supervisor.describe_exit(1, tail) == "exit code 1 after a CUDA illegal memory access"


def test_cloud_only_paths_never_import_torch(home):
    """The server, the supervisor and the job code must not import PyTorch until a local job runs in the runner."""
    code = r"""
import asyncio, sys, httpx
from logo_gen import server, generator
from logo_gen.local_models import supervisor, safety, registry, manager
async def nothing(*a, **k):
    return None
manager.refresh_remote = nothing
async def go():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test") as c:
        for url in ("/api/health", "/api/system", "/api/local-models", "/api/tools", "/api/settings"):
            assert (await c.get(url)).status_code == 200, url
asyncio.run(go())
bad = sorted(m for m in ("torch", "diffusers", "transformers", "accelerate", "bitsandbytes") if m in sys.modules)
print("IMPORTED", bad)
"""
    env = os.environ | {"LOGO_GEN_HOME": str(home), "LOGO_GEN_DEVICE": "cpu"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert "IMPORTED []" in out.stdout, out.stdout + out.stderr


def test_a_job_with_one_good_and_one_broken_model_counts_the_failed_images(runner, monkeypatch):
    crash(monkeypatch, "test-broken:exit@1")
    job = Job(id="jm", kind="generate", title="t")
    asyncio.run(generator.run(job, [{"concept": "Fox", "prompt": "a fox head"}], ["local/test-tiny", "local/test-broken"], 2))
    assert len(job.image_ids) == 2 and job.message == "2 images, 2 failed"
    assert job.result["failed"][0]["model"] == "local/test-broken"
