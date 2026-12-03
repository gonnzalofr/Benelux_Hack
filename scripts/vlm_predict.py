"""Predict a normalized (x, y) grab point for an image using the VLM server.

    python scripts/vlm_predict.py --image photo.jpg --object mug
    python scripts/vlm_predict.py --image app/static/images/mug.svg --append-objects
    python scripts/vlm_predict.py --image photo.jpg --url http://127.0.0.1:8090 --json

Connects to `VLM_URL` (env/.env) or `http://127.0.0.1:<VLM_PORT or 8090>` by default.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack.vlm_grab import (  # noqa: E402
    DEFAULT_TIMEOUT_S,
    VLMError,
    VLMGrabClient,
    default_vlm_url,
)


def objects_json_entry(image_path: Path, label: str, x: float, y: float) -> dict[str, object]:
    """Format a prediction as an `app/objects.json` entry (normalised top-left coordinates)."""
    return {
        "object": label,
        "image": image_path.name,
        "grab": {"x": round(x, 4), "y": round(y, 4)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, required=True, help="path to top-down object image")
    parser.add_argument("--object", dest="object_name", help="object label (default: image stem)")
    parser.add_argument("--prompt", help="optional custom prompt override")
    parser.add_argument(
        "--url",
        help="VLM server URL (default: VLM_URL or http://127.0.0.1:<VLM_PORT or 8090>)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"HTTP timeout in seconds (default: {DEFAULT_TIMEOUT_S})",
    )
    parser.add_argument("--json", dest="as_json", action="store_true", help="print JSON output")
    parser.add_argument(
        "--append-objects",
        action="store_true",
        help="dry-run preview of the entry to add to app/objects.json (does not modify files)",
    )
    args = parser.parse_args(argv)

    client = VLMGrabClient(url=args.url or default_vlm_url(), timeout_s=args.timeout)
    try:
        pred = client.predict_file(args.image, object_name=args.object_name, prompt=args.prompt)
    except (FileNotFoundError, OSError, ValueError, VLMError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if args.as_json:
        payload: dict[str, object] = asdict(pred)
        if args.append_objects:
            payload["objects_entry_preview"] = objects_json_entry(
                args.image, pred.label, pred.x, pred.y
            )
        print(json.dumps(payload, indent=2))
        return 0

    print(f"object:    {pred.label}")
    print(f"grab:      ({pred.x:.4f}, {pred.y:.4f})")
    print(f"model:     {pred.model}")
    print(f"latency:   {pred.latency_ms:.1f} ms")
    if pred.reasoning:
        print(f"reasoning: {pred.reasoning}")
    if args.append_objects:
        entry = objects_json_entry(args.image, pred.label, pred.x, pred.y)
        print("\nDry-run preview for app/objects.json (no file modified):")
        print(json.dumps(entry))
    return 0


if __name__ == "__main__":
    sys.exit(main())
