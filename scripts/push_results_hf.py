"""Publish a tap-bench run to the Hugging Face Hub (dataset), and optionally the live chart (Space).

    python scripts/push_results_hf.py                       # dry run: prints what would be uploaded
    python scripts/push_results_hf.py --yes                 # upload results/trials.csv + a card
    python scripts/push_results_hf.py --space VitruvianHackathon/tap-bench-chart --yes

Both repos are PUBLIC, so nothing is uploaded without --yes. The dataset repo comes from --repo,
else HF_RESULTS_REPO (env or .env), else VitruvianHackathon/tap-bench-results. It uses the login
from `hf auth login`; the token is never read or printed here (docs/LIVE_CHART.md).
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.bench import DEFAULT_LOG  # noqa: E402

DEFAULT_REPO = "VitruvianHackathon/tap-bench-results"
CHART_PAGE = config.REPO_ROOT / "chart" / "index.html"
SPACE_CARD = config.REPO_ROOT / "space" / "README.md"


@dataclass(frozen=True)
class Upload:
    repo_id: str
    repo_type: str  # "dataset" or "space"
    path_in_repo: str
    content: bytes


def run_stats(csv_path: Path) -> dict[str, float | int]:
    with csv_path.open(newline="", encoding="utf-8") as f:
        errors = [float(row["error_mm"]) for row in csv.DictReader(f)]
    if not errors:
        raise SystemExit(f"{csv_path} has no taps yet")

    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    return {"taps": len(errors), "first10": mean(errors[:10]), "last20": mean(errors[-20:])}


def dataset_card(repo_id: str, stats: dict[str, float | int]) -> str:
    better = 1 - stats["last20"] / stats["first10"] if stats["first10"] else 0.0
    return f"""---
license: mit
pretty_name: Tap bench results
tags: [robotics, calibration, benelux-robotics-hackathon]
configs:
- config_name: default
  data_files: trials.csv
---

# Tap bench results

A robot arm taps targets on a tablet, the touchscreen measures where it landed, and the arm corrects
itself after every tap. One row per tap. Built at the Benelux Robotics Hackathon (Embodied track,
northstar, 3-4 Dec 2026): https://github.com/gonnzalofr/Benelux_Hack

Latest run: {stats["taps"]} taps. Mean error over the first 10 taps {stats["first10"]:.2f} mm,
over the last 20 taps {stats["last20"]:.2f} mm ({better:.0%} better).

Columns: `trial_id, target_x_mm, target_y_mm, command_x_mm, command_y_mm, touch_x_mm, touch_y_mm,
error_mm, time` (arm frame, millimetres; `time` in Unix seconds). Live chart:
https://huggingface.co/spaces/{repo_id.split("/")[0]}/tap-bench-chart
"""


def plan(csv_path: Path, repo_id: str, space_id: str | None) -> list[Upload]:
    """Every file to upload, built before anything is sent."""
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} does not exist: run the tap bench first")
    stats = run_stats(csv_path)
    uploads = [
        Upload(repo_id, "dataset", "trials.csv", csv_path.read_bytes()),
        Upload(repo_id, "dataset", "README.md", dataset_card(repo_id, stats).encode()),
    ]
    if space_id:
        uploads += [
            Upload(space_id, "space", "index.html", CHART_PAGE.read_bytes()),
            Upload(space_id, "space", "README.md", SPACE_CARD.read_bytes()),
        ]
    return uploads


def publish(uploads: list[Upload], api: Any) -> None:
    for repo_id, repo_type in dict.fromkeys((u.repo_id, u.repo_type) for u in uploads):
        extra = {"space_sdk": "static"} if repo_type == "space" else {}
        api.create_repo(repo_id, repo_type=repo_type, private=False, exist_ok=True, **extra)
    for u in uploads:
        api.upload_file(
            path_or_fileobj=u.content,
            path_in_repo=u.path_in_repo,
            repo_id=u.repo_id,
            repo_type=u.repo_type,
            commit_message=f"Update {u.path_in_repo}",
        )


def main(argv: list[str] | None = None, api: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--repo", help=f"dataset repo (default: HF_RESULTS_REPO or {DEFAULT_REPO})")
    parser.add_argument("--space", help="also publish the live chart to this Space repo")
    parser.add_argument("--yes", action="store_true", help="really upload (the repos are public)")
    args = parser.parse_args(argv)

    repo_id = args.repo or config.get("HF_RESULTS_REPO") or DEFAULT_REPO
    uploads = plan(args.csv, repo_id, args.space)
    print("Will upload (public):")
    for u in uploads:
        print(f"  {u.repo_type:<7} {u.repo_id}/{u.path_in_repo}  ({len(u.content)} bytes)")
    if not args.yes:
        print("Dry run: nothing uploaded. Add --yes to publish.")
        return 2
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    publish(uploads, api)
    print(f"Published: https://huggingface.co/datasets/{repo_id}")
    if args.space:
        print(f"Chart: https://huggingface.co/spaces/{args.space}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
