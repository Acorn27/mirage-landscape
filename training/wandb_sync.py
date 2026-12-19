"""Mirror a train_lora run to Weights & Biases, without touching the trainer.

Follows build/runs/NAME/log.jsonl and samples/step_N.jpg and pushes anything new. Safe to stop
and restart: progress is kept in build/runs/NAME/wandb_sync.json and the wandb run id is fixed
per run name, so it resumes the same wandb run. Reads WANDB_API_KEY from the environment or
from ./.env (gitignored).

    uv run --group training python -m training.wandb_sync --run main1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

RUNS = Path("build/runs")


def load_env(path: Path = Path(".env")) -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            k, sep, v = line.partition("=")
            if sep and not k.strip().startswith("#"):
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--project", default="mirage-landscape")
    ap.add_argument("--entity", default=None)
    ap.add_argument("--poll", type=float, default=60.0)
    ap.add_argument("--once", action="store_true", help="push what exists, then exit")
    a = ap.parse_args()

    load_env()
    import wandb

    out = RUNS / a.run
    cfg = json.loads((out / "config.json").read_text())
    state_path = out / "wandb_sync.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"offset": 0, "samples": []}
    state.setdefault("run_id", f"{a.run}-{int(time.time())}")
    state_path.write_text(json.dumps(state))

    run = wandb.init(project=a.project, entity=a.entity, name=a.run, id=state["run_id"],
                     resume="allow", config=cfg, job_type="train")
    wandb.define_metric("train/step")
    wandb.define_metric("*", step_metric="train/step")

    last_step = 0
    while True:
        with (out / "log.jsonl").open() as f:
            f.seek(state["offset"])
            while (line := f.readline()).endswith("\n"):
                r = json.loads(line)
                last_step = r["step"]
                wandb.log({"train/step": r["step"], **{f"train/{k}": v for k, v in r.items()
                                                       if k != "step" and v is not None}})
                state["offset"] = f.tell()

        for p in sorted((out / "samples").glob("step_*.jpg")):
            if p.name in state["samples"] or time.time() - p.stat().st_mtime < 15:
                continue  # done, or possibly still being written
            step = int(re.search(r"step_(\d+)", p.name)[1])
            wandb.log({"train/step": step,
                       "samples": wandb.Image(str(p), caption=f"step {step}: seeds 0-5, rows cfg 1 / 2")})
            state["samples"].append(p.name)

        state_path.write_text(json.dumps(state))
        done = last_step >= cfg["steps"] and f"step_{cfg['steps']:06d}.jpg" in state["samples"]
        if a.once or done:
            break
        time.sleep(a.poll)
    run.finish()


if __name__ == "__main__":
    main()
