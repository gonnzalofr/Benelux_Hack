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
import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.bench import DEFAULT_LOG  # noqa: E402

DEFAULT_REPO = "VitruvianHackathon/tap-bench-results"
DEFAULT_REMOTE_NAME = "trials.csv"
DEFAULT_SOURCE = "unspecified"
VALID_SOURCES = ("hardware", "sim", "unspecified")
REMOTE_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\.csv\Z")
DEFAULT_SPACE_CSV_SUFFIX = "/resolve/main/trials.csv"
BUMP_DEFAULT_JS = "const BUMP_JUMP_MM = Number.isFinite(rawBump) && rawBump > 0 ? rawBump : 2.0;"
CHART_PAGE = config.REPO_ROOT / "chart" / "index.html"
SPACE_CARD = config.REPO_ROOT / "space" / "README.md"


@dataclass(frozen=True)
class Upload:
    repo_id: str
    repo_type: str  # "dataset" or "space"
    path_in_repo: str
    content: bytes


RECENT = 20  # taps in both means, as in the chart (chart/index.html)
MIN_TAPS = 5  # the chart shows no improvement before this many taps


def _number(cell: str | None) -> float:
    """A CSV cell as a float; empty, missing or unreadable cells (a half-written row) are NaN."""
    try:
        return float(cell) if cell and cell.strip() else math.nan
    except ValueError:
        return math.nan


def run_stats(csv_path: Path) -> dict[str, Any]:
    """The run's numbers, computed exactly like the live chart (chart/index.html).

    `corrected` is the mean `error_mm` of the last 20 taps. `uncorrected` is the mean distance
    between `touch` and `command` over the same taps: the command already includes the correction,
    so that distance is the error the system would have without it (arm, tablet mounting,
    calibration and touch noise together). `improvement` is 1 - corrected / uncorrected, or None
    when it can't be computed (fewer than 5 taps, or no `command_*` / `touch_*` columns).
    """
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "error_mm" not in (reader.fieldnames or []):
            raise SystemExit(f"{csv_path} has no error_mm column: is it a tap-bench log?")
        rows = [r for r in reader if math.isfinite(_number(r.get("error_mm")))]
    if not rows:
        raise SystemExit(f"{csv_path} has no taps yet")

    recent = rows[-RECENT:]
    corrected = statistics.fmean(_number(r["error_mm"]) for r in recent)
    gaps = [
        math.hypot(
            _number(r.get("touch_x_mm")) - _number(r.get("command_x_mm")),
            _number(r.get("touch_y_mm")) - _number(r.get("command_y_mm")),
        )
        for r in recent
    ]
    gaps = [g for g in gaps if math.isfinite(g)]
    uncorrected = statistics.fmean(gaps) if gaps else None
    improvement = (
        1 - corrected / uncorrected
        if uncorrected is not None and uncorrected > 0 and len(rows) >= MIN_TAPS
        else None
    )
    return {
        "taps": len(rows),
        "recent": len(recent),
        "corrected": corrected,
        "uncorrected": uncorrected,
        "improvement": improvement,
    }


def validate_bump_mm(bump_mm: float | None) -> float | None:
    """Validate optional `--bump-mm` threshold (must be a positive finite float)."""
    if bump_mm is None:
        return None
    if isinstance(bump_mm, bool) or not isinstance(bump_mm, int | float):
        raise ValueError(f"--bump-mm must be a positive finite number, got {bump_mm!r}")
    val = float(bump_mm)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"--bump-mm must be a positive finite number, got {bump_mm!r}")
    return val


def validate_remote_name(remote_name: str) -> str:
    """Validate `--remote-name` as a plain `.csv` filename with no slashes or `..`."""
    if (
        not isinstance(remote_name, str)
        or ".." in remote_name
        or not REMOTE_NAME_RE.match(remote_name)
    ):
        raise ValueError(
            "--remote-name must be a simple .csv filename without slashes or '..', "
            f"got {remote_name!r}"
        )
    return remote_name


def validate_source(source: str) -> str:
    """Validate `--source` provenance value."""
    if source not in VALID_SOURCES:
        raise ValueError(f"--source must be one of {', '.join(VALID_SOURCES)}, got {source!r}")
    return source


def _clean_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(str(value).split())
    return cleaned or None


def space_url(space_id: str, bump_mm: float | None = None) -> str:
    """Public Space URL, appending `?bump=<mm>` when a custom bump threshold is set."""
    bump = validate_bump_mm(bump_mm)
    base = f"https://huggingface.co/spaces/{space_id}"
    return f"{base}?bump={bump}" if bump is not None else base


def dataset_card(
    repo_id: str,
    stats: dict[str, Any],
    space_id: str | None = None,
    *,
    bump_mm: float | None = None,
    corrector: str | None = None,
    source: str = DEFAULT_SOURCE,
    note: str | None = None,
    remote_name: str = DEFAULT_REMOTE_NAME,
) -> str:
    bump = validate_bump_mm(bump_mm)
    src = validate_source(source)
    rname = validate_remote_name(remote_name)
    clean_corrector = _clean_text(corrector)
    clean_note = _clean_text(note)

    summary = f"Mean error over the last {stats['recent']} taps: {stats['corrected']:.2f} mm."
    if stats["improvement"] is not None:
        pct = round(stats["improvement"] * 100)
        if pct >= 0:
            summary += (
                f" Without the correction the same taps would have been off by"
                f" {stats['uncorrected']:.2f} mm on average, so the correction removes"
                f" {pct}% of the error."
            )
        else:
            summary += (
                f" Without the correction the same taps would have been off by"
                f" {stats['uncorrected']:.2f} mm on average, so the corrected taps had"
                f" {abs(pct)}% more error."
            )
    chart = f" Live chart: {space_url(space_id, bump)}" if space_id else ""
    provenance_lines = [
        f"- File: `{rname}`",
        f"- Source: `{src}`",
    ]
    if clean_corrector is not None:
        provenance_lines.append(f"- Corrector: `{clean_corrector}`")
    if bump is not None:
        provenance_lines.append(f"- Bump threshold: `{bump} mm`")
    if clean_note is not None:
        provenance_lines.append(f"- Note: {clean_note}")
    provenance_block = "\n".join(provenance_lines)

    return f"""---
license: mit
pretty_name: Tap bench results
tags: [robotics, calibration, northstar, imec-nl-and-partners, beneluxroboticshackhton]
configs:
- config_name: default
  data_files: {rname}
---

# Tap bench results

A robot arm taps targets on a tablet, the touchscreen measures where it landed, and the arm corrects
itself after every tap. One row per tap. Built at the Benelux Robotics Hackathon (Embodied track,
northstar, imec NL and partners, #beneluxroboticshackhton, 3-4 Dec 2026):
https://github.com/gonnzalofr/Benelux_Hack

Latest run: {stats["taps"]} taps. {summary}

## Run provenance

{provenance_block}

Columns: `trial_id, target_x_mm, target_y_mm, command_x_mm, command_y_mm, touch_x_mm, touch_y_mm,
error_mm, time` (arm frame, millimetres; `time` in Unix seconds). `command` is the corrected command
sent to the arm; `touch` is the measured touch, converted to the arm frame through the tablet
calibration. `error_mm` is the distance from `touch` to the target. `touch` minus `command` is the
uncorrected system error: arm, tablet mounting, calibration and touch noise together, not the arm
alone. Improvement = 1 - mean `error_mm` / mean |`touch` - `command`| over the same last
{RECENT} taps, as in the live chart.{chart}
"""


def plan(
    csv_path: Path,
    repo_id: str,
    space_id: str | None,
    *,
    bump_mm: float | None = None,
    corrector: str | None = None,
    source: str = DEFAULT_SOURCE,
    note: str | None = None,
    remote_name: str = DEFAULT_REMOTE_NAME,
) -> list[Upload]:
    """Every file to upload, built before anything is sent."""
    bump = validate_bump_mm(bump_mm)
    src = validate_source(source)
    rname = validate_remote_name(remote_name)
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} does not exist: run the tap bench first")
    stats = run_stats(csv_path)
    card = dataset_card(
        repo_id,
        stats,
        space_id,
        bump_mm=bump,
        corrector=corrector,
        source=src,
        note=note,
        remote_name=rname,
    )
    uploads = [
        Upload(repo_id, "dataset", rname, csv_path.read_bytes()),
        Upload(repo_id, "dataset", "README.md", card.encode("utf-8")),
    ]
    if space_id:
        uploads += [
            Upload(
                space_id,
                "space",
                "index.html",
                for_space_page(CHART_PAGE, repo_id, bump_mm=bump, remote_name=rname),
            ),
            Upload(space_id, "space", "README.md", for_dataset(SPACE_CARD, repo_id)),
        ]
    return uploads


def for_dataset(path: Path, repo_id: str) -> bytes:
    """`path` with the default dataset id replaced by `repo_id`, so the Space page reads (and its
    card links) the dataset that was actually published, not always the default one."""
    text = path.read_text(encoding="utf-8")
    if DEFAULT_REPO not in text:
        raise SystemExit(f"{path} no longer names {DEFAULT_REPO}: update push_results_hf.py")
    return text.replace(DEFAULT_REPO, repo_id).encode("utf-8")


def for_space_page(
    path: Path,
    repo_id: str,
    *,
    bump_mm: float | None = None,
    remote_name: str = DEFAULT_REMOTE_NAME,
) -> bytes:
    """Return an in-memory Space `index.html` for `repo_id`, patching optional `bump_mm` and CSV."""
    bump = validate_bump_mm(bump_mm)
    rname = validate_remote_name(remote_name)
    text = for_dataset(path, repo_id).decode("utf-8")
    if rname != DEFAULT_REMOTE_NAME:
        if DEFAULT_SPACE_CSV_SUFFIX not in text:
            raise SystemExit(
                f"{path} no longer references {DEFAULT_SPACE_CSV_SUFFIX}: update push_results_hf.py"
            )
        text = text.replace(DEFAULT_SPACE_CSV_SUFFIX, f"/resolve/main/{rname}", 1)
    if bump is not None:
        if BUMP_DEFAULT_JS not in text:
            raise SystemExit(
                f"{path} no longer defines the default BUMP_JUMP_MM line: update push_results_hf.py"
            )
        patched = (
            f"const BUMP_JUMP_MM = Number.isFinite(rawBump) && rawBump > 0 ? rawBump : {bump};"
        )
        text = text.replace(BUMP_DEFAULT_JS, patched, 1)
    return text.encode("utf-8")


def add_operation(upload: Upload) -> Any:
    from huggingface_hub import CommitOperationAdd

    return CommitOperationAdd(path_in_repo=upload.path_in_repo, path_or_fileobj=upload.content)


def publish(uploads: list[Upload], api: Any) -> None:
    """One commit per repo, dataset first, so each repo is updated all at once or not at all.

    If the Space commit fails after the dataset one, the dataset is already current and the Space
    still shows the previous page: rerun with --yes (creating and overwriting are safe to repeat).
    """
    for repo_id, repo_type in dict.fromkeys((u.repo_id, u.repo_type) for u in uploads):
        extra = {"space_sdk": "static"} if repo_type == "space" else {}
        api.create_repo(repo_id, repo_type=repo_type, private=False, exist_ok=True, **extra)
        files = [u for u in uploads if (u.repo_id, u.repo_type) == (repo_id, repo_type)]
        api.create_commit(
            repo_id=repo_id,
            repo_type=repo_type,
            operations=[add_operation(u) for u in files],
            commit_message=f"Update {', '.join(u.path_in_repo for u in files)}",
        )


def main(argv: list[str] | None = None, api: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--repo", help=f"dataset repo (default: HF_RESULTS_REPO or {DEFAULT_REPO})")
    parser.add_argument("--space", help="also publish the live chart to this Space repo")
    parser.add_argument(
        "--bump-mm",
        type=float,
        default=None,
        help="custom bump threshold in mm for the Space default and card link (default: 2.0)",
    )
    parser.add_argument(
        "--corrector",
        default=None,
        help="corrector name recorded in the dataset README (e.g. affine, neural, map)",
    )
    parser.add_argument(
        "--source",
        choices=VALID_SOURCES,
        default=DEFAULT_SOURCE,
        help="run source recorded in the dataset README (hardware, sim, or unspecified)",
    )
    parser.add_argument(
        "--note",
        default=None,
        help="short human note shown in the generated dataset README",
    )
    parser.add_argument(
        "--remote-name",
        default=DEFAULT_REMOTE_NAME,
        help=f"CSV filename in the HF dataset repo (default: {DEFAULT_REMOTE_NAME})",
    )
    parser.add_argument("--yes", action="store_true", help="really upload (the repos are public)")
    args = parser.parse_args(argv)

    try:
        bump_mm = validate_bump_mm(args.bump_mm)
        remote_name = validate_remote_name(args.remote_name)
        source = validate_source(args.source)
    except ValueError as err:
        parser.error(str(err))

    repo_id = args.repo or config.get("HF_RESULTS_REPO") or DEFAULT_REPO
    uploads = plan(
        args.csv,
        repo_id,
        args.space,
        bump_mm=bump_mm,
        corrector=args.corrector,
        source=source,
        note=args.note,
        remote_name=remote_name,
    )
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
        print(f"Chart: {space_url(args.space, bump_mm)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
