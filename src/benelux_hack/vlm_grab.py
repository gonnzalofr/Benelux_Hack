"""Client and output parser for the GPU VLM grab-point prediction service.

Standard library only (no torch, PIL, or requests) so the laptop tap bench and CI work without
GPU dependencies. Coordinates follow `app/API.md`: normalized to [0.0, 1.0], origin at top-left,
x right, y down.
"""

from __future__ import annotations

import base64
import io
import json
import math
import mimetypes
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from benelux_hack import config

DEFAULT_VLM_PORT = 8090
DEFAULT_TIMEOUT_S = 30.0
MAX_RESPONSE_BYTES = 1_000_000
_MAX_ERROR_BODY_BYTES = 4096

SYSTEM_PROMPT = (
    "You are a robotic manipulation vision system. Given a top-down image of an object, "
    "predict the single best 2D grasp or tap point for a robot arm. "
    "Coordinates are normalized to [0.0, 1.0] with origin (0.0, 0.0) at the top-left corner "
    "(x increases right, y increases down). "
    'Respond ONLY with a JSON object: {"x": <float 0..1>, "y": <float 0..1>, '
    '"reasoning": "<short phrase>"}.'
)

_MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
}

DEFAULT_SVG_WIDTH = 800
DEFAULT_SVG_HEIGHT = 500
DEFAULT_SVG_BACKGROUND = "#111111"
_MAX_SVG_BYTES = 2_000_000
_MAX_SVG_RENDER_DIM = 2048
_ROTATE_RE = re.compile(
    r"rotate\(\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)"
    r"(?:[\s,]+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)[\s,]+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?))?\s*\)"
)
_URL_REF_RE = re.compile(r"url\(\s*#([^)\s]+)\s*\)")
_NUM_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
# Every command letter is a token, so an unsupported one (S, T, ...) is seen and rejected instead of
# its numbers being read as more line points.
_PATH_TOKEN_RE = re.compile(r"[A-Za-z]|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_SUPPORTED_PATH_COMMANDS = frozenset("MmLlHhVvQqCcAaZz")

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_PAIR_RE = re.compile(
    r"[\[(]\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*,\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*[\])]"
)


class VLMError(RuntimeError):
    """The VLM grab-point server could not be reached or returned an invalid response."""


@dataclass(frozen=True)
class GrabPrediction:
    x: float
    y: float
    label: str
    reasoning: str
    latency_ms: float
    model: str


def _validate_http_url(raw_url: str) -> str:
    """Validate that a base URL uses http(s) with a host and no query or fragment."""
    cleaned = raw_url.strip().rstrip("/")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"VLM URL must use http:// or https:// with a host, got {raw_url!r}")
    if parts.query or parts.fragment:
        raise ValueError(f"VLM base URL must not include a query or fragment, got {raw_url!r}")
    return cleaned


def _validate_timeout(timeout_s: float) -> float:
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError(f"timeout_s must be a positive finite number, got {timeout_s!r}")
    return float(timeout_s)


def default_vlm_url() -> str:
    """Return `VLM_URL` from env/.env, else `http://127.0.0.1:<VLM_PORT or 8090>`.

    Uses `127.0.0.1` instead of `localhost` to avoid Windows IPv6 loopback resolution delays.
    """
    explicit = config.get("VLM_URL")
    if explicit:
        return _validate_http_url(explicit)
    raw_port = config.get("VLM_PORT")
    if raw_port is None:
        port = DEFAULT_VLM_PORT
    else:
        try:
            port = int(raw_port)
        except ValueError:
            raise ValueError(f"VLM_PORT must be an integer, got {raw_port!r}") from None
        if not (1 <= port <= 65535):
            raise ValueError(f"VLM_PORT must be between 1 and 65535, got {port}")
    return f"http://127.0.0.1:{port}"


def build_grasp_prompt(object_name: str = "object", custom_prompt: str | None = None) -> str:
    """Build the user prompt asking a VLM for a normalized (x, y) grasp point."""
    if custom_prompt and custom_prompt.strip():
        return custom_prompt.strip()
    label = (object_name or "object").strip() or "object"
    return (
        f"Find the best grasp point on the {label} in this top-down image. "
        "Return normalized coordinates in [0.0, 1.0] (origin top-left, x right, y down) "
        'as JSON: {"x": <0..1>, "y": <0..1>, "reasoning": "<short reason>"}.'
    )


def infer_mime(image_path: Path | str) -> str:
    """Infer an image MIME type from a file path suffix."""
    path = Path(image_path)
    mime = _MIME_BY_SUFFIX.get(path.suffix.lower())
    if mime is not None:
        return mime
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "image/jpeg"


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _svg_float(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        parsed = float(value.strip().rstrip("px"))
    except ValueError:
        return default
    return parsed if math.isfinite(parsed) else default


def _parse_svg_rotations(transform: str | None) -> list[tuple[float, float, float]]:
    """Parse a transform list made only of `rotate(...)`; raise ValueError on anything else.

    The Pillow renderer applies rotations only, so `translate`, `scale`, `matrix` or `skew` would
    draw the shape in the wrong place: refuse them rather than send an altered picture.
    """
    if not transform:
        return []
    rotations: list[tuple[float, float, float]] = []
    rest = transform
    for match in _ROTATE_RE.finditer(transform):
        angle = float(match.group(1))
        cx = float(match.group(2)) if match.group(2) is not None else 0.0
        cy = float(match.group(3)) if match.group(3) is not None else 0.0
        if not (math.isfinite(angle) and math.isfinite(cx) and math.isfinite(cy)):
            raise ValueError(f"non-finite SVG rotation in {transform!r}")
        rotations.append((angle, cx, cy))
        rest = rest.replace(match.group(0), " ", 1)
    if rest.replace(",", " ").strip():
        raise ValueError(f"unsupported SVG transform {transform!r} (only rotate() is drawn)")
    return rotations


# Inline `style` properties: these are applied like the attributes of the same name; the
# cosmetic ones are ignored as their attributes are; anything else (display, transform, ...)
# could change the geometry, so the picture is refused instead.
_STYLE_APPLIED = frozenset({"fill", "stroke", "stroke-width", "fill-rule"})
_STYLE_IGNORED = frozenset(
    {
        "opacity",
        "fill-opacity",
        "stroke-opacity",
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-miterlimit",
    }
)


def _svg_presentation(elem: ET.Element) -> dict[str, str]:
    """The element's presentation attributes, with inline `style` declarations taking priority."""
    props = {k: v for k, v in elem.attrib.items() if k in _STYLE_APPLIED}
    for declaration in elem.attrib.get("style", "").split(";"):
        if not declaration.strip():
            continue
        name, sep, value = declaration.partition(":")
        name = name.strip().lower()
        if not sep or name not in _STYLE_APPLIED | _STYLE_IGNORED:
            raise ValueError(f"unsupported SVG style {declaration.strip()!r}")
        if name in _STYLE_APPLIED:
            props[name] = value.strip()
    return props


def _apply_svg_rotations(
    x: float, y: float, rotations: list[tuple[float, float, float]]
) -> tuple[float, float]:
    # Innermost rotation applies first (SVG transform list order: outer -> inner).
    for angle, cx, cy in reversed(rotations):
        rad = math.radians(angle)
        ca, sa = math.cos(rad), math.sin(rad)
        dx, dy = x - cx, y - cy
        x = cx + dx * ca - dy * sa
        y = cy + dx * sa + dy * ca
    return x, y


def _resolve_svg_color(raw: str | None, gradients: dict[str, str]) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "none":
        return None
    match = _URL_REF_RE.fullmatch(cleaned)
    if match:
        return gradients.get(match.group(1))
    return cleaned


def _collect_svg_gradients(root: ET.Element) -> dict[str, str]:
    gradients: dict[str, str] = {}
    for elem in root.iter():
        if _strip_ns(elem.tag) not in ("linearGradient", "radialGradient"):
            continue
        grad_id = elem.attrib.get("id")
        if not grad_id:
            continue
        stops = [
            child.attrib.get("stop-color", "").strip()
            for child in elem
            if _strip_ns(child.tag) == "stop" and child.attrib.get("stop-color", "").strip()
        ]
        if stops:
            gradients[grad_id] = stops[len(stops) // 2]
    return gradients


def _parse_svg_path_subpaths(d: str) -> list[tuple[list[tuple[float, float]], bool]]:
    """Parse basic SVG path commands (M/L/H/V/Q/C/A/Z) into ``(points, closed)`` subpaths.

    Raises ValueError on an unsupported command or malformed data, so the caller does not render
    a shape that differs from the picture (arcs are approximated by their end point).
    """
    tokens = _PATH_TOKEN_RE.findall(d)
    subpaths: list[tuple[list[tuple[float, float]], bool]] = []
    current: list[tuple[float, float]] = []
    cx = cy = sx = sy = 0.0
    idx = 0
    cmd = ""
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.isalpha():
            if tok not in _SUPPORTED_PATH_COMMANDS:
                raise ValueError(f"unsupported SVG path command {tok!r}")
            cmd = tok
            idx += 1
            if cmd in ("Z", "z"):
                if current:
                    subpaths.append((current, True))
                    current = []
                cx, cy = sx, sy
            continue
        if not cmd:
            raise ValueError("SVG path data must start with a command")
        try:
            if cmd in ("M", "m"):
                nx, ny = float(tokens[idx]), float(tokens[idx + 1])
                idx += 2
                if cmd == "m":
                    nx, ny = cx + nx, cy + ny
                if current:
                    subpaths.append((current, False))
                cx, cy = sx, sy = nx, ny
                current = [(cx, cy)]
                cmd = "L" if cmd == "M" else "l"
            elif cmd in ("L", "l"):
                nx, ny = float(tokens[idx]), float(tokens[idx + 1])
                idx += 2
                if cmd == "l":
                    nx, ny = cx + nx, cy + ny
                cx, cy = nx, ny
                current.append((cx, cy))
            elif cmd in ("H", "h"):
                nx = float(tokens[idx])
                idx += 1
                cx = cx + nx if cmd == "h" else nx
                current.append((cx, cy))
            elif cmd in ("V", "v"):
                ny = float(tokens[idx])
                idx += 1
                cy = cy + ny if cmd == "v" else ny
                current.append((cx, cy))
            elif cmd in ("Q", "q"):
                qx, qy = float(tokens[idx]), float(tokens[idx + 1])
                nx, ny = float(tokens[idx + 2]), float(tokens[idx + 3])
                idx += 4
                if cmd == "q":
                    qx, qy, nx, ny = cx + qx, cy + qy, cx + nx, cy + ny
                for step in range(1, 7):
                    t = step / 6.0
                    u = 1.0 - t
                    current.append(
                        (
                            u * u * cx + 2 * u * t * qx + t * t * nx,
                            u * u * cy + 2 * u * t * qy + t * t * ny,
                        )
                    )
                cx, cy = nx, ny
            elif cmd in ("C", "c"):
                x1, y1 = float(tokens[idx]), float(tokens[idx + 1])
                x2, y2 = float(tokens[idx + 2]), float(tokens[idx + 3])
                nx, ny = float(tokens[idx + 4]), float(tokens[idx + 5])
                idx += 6
                if cmd == "c":
                    x1, y1 = cx + x1, cy + y1
                    x2, y2 = cx + x2, cy + y2
                    nx, ny = cx + nx, cy + ny
                for step in range(1, 7):
                    t = step / 6.0
                    u = 1.0 - t
                    current.append(
                        (
                            u**3 * cx + 3 * u**2 * t * x1 + 3 * u * t**2 * x2 + t**3 * nx,
                            u**3 * cy + 3 * u**2 * t * y1 + 3 * u * t**2 * y2 + t**3 * ny,
                        )
                    )
                cx, cy = nx, ny
            elif cmd in ("A", "a"):
                # Approximate elliptical arc with its endpoint (sufficient for small fillets).
                nx, ny = float(tokens[idx + 5]), float(tokens[idx + 6])
                idx += 7
                if cmd == "a":
                    nx, ny = cx + nx, cy + ny
                cx, cy = nx, ny
                current.append((cx, cy))
            else:  # numbers after Z with no new command
                raise ValueError(f"SVG path numbers after {cmd!r} need a command first")
        except (IndexError, ValueError) as error:
            raise ValueError(f"malformed SVG path data near token {idx}") from error
    if current:
        subpaths.append((current, False))
    return subpaths


def _rasterize_svg_with_pil(
    svg_bytes: bytes, width: int, height: int, background: str
) -> bytes | None:
    try:
        from PIL import Image, ImageChops, ImageColor, ImageDraw
    except ImportError:
        return None
    try:
        root = ET.fromstring(svg_bytes)
    except ET.ParseError:
        return None
    if _strip_ns(root.tag) != "svg":
        return None
    # Reject <style> stylesheets anywhere in the tree (including inside <defs>), since CSS rules
    # are not evaluated and could change fills or visibility.
    if any(_strip_ns(elem.tag) == "style" for elem in root.iter()):
        return None

    vb_nums = [float(n) for n in _NUM_RE.findall(root.attrib.get("viewBox", ""))]
    if len(vb_nums) == 4 and vb_nums[2] > 0 and vb_nums[3] > 0:
        min_x, min_y, vw, vh = vb_nums
    else:
        min_x, min_y = 0.0, 0.0
        vw = _svg_float(root.attrib.get("width"), 1600.0)
        vh = _svg_float(root.attrib.get("height"), 1000.0)
        if vw <= 0 or vh <= 0:
            return None

    sx, sy = width / vw, height / vh
    scale_stroke = (sx + sy) / 2.0
    gradients = _collect_svg_gradients(root)
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)

    def map_pts(
        pts: list[tuple[float, float]], rotations: list[tuple[float, float, float]]
    ) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for x, y in pts:
            rx, ry = _apply_svg_rotations(x, y, rotations)
            out.append(((rx - min_x) * sx, (ry - min_y) * sy))
        return out

    def draw_poly(
        pts: list[tuple[float, float]],
        rotations: list[tuple[float, float, float]],
        fill: str | None,
        stroke: str | None,
        stroke_w: int,
        *,
        close_stroke: bool = True,
    ) -> None:
        if len(pts) < 3:
            return
        mapped = map_pts(pts, rotations)
        try:
            if fill is not None:
                draw.polygon(mapped, fill=fill)
            if stroke is not None:
                outline = [*mapped, mapped[0]] if close_stroke else mapped
                draw.line(outline, fill=stroke, width=stroke_w)
        except ValueError:
            return

    def fill_even_odd(
        polys: list[list[tuple[float, float]]],
        rotations: list[tuple[float, float, float]],
        fill: str,
    ) -> None:
        """SVG `fill-rule: evenodd`: a pixel is filled when an odd number of subpaths cover it.

        XOR of one mask per subpath gives exactly that parity, so holes stay open (showing what
        is underneath) and disjoint subpaths all stay filled.
        """
        mask = Image.new("1", image.size, 0)
        for pts in polys:
            layer = Image.new("1", image.size, 0)
            ImageDraw.Draw(layer).polygon(map_pts(pts, rotations), fill=1)
            mask = ImageChops.logical_xor(mask, layer)
        image.paste(ImageColor.getrgb(fill), (0, 0, *image.size), mask)

    def walk(
        elem: ET.Element,
        rotations: list[tuple[float, float, float]],
        inherited_fill: str | None,
        inherited_stroke: str | None,
        inherited_sw: float,
        inherited_fill_rule: str,
    ) -> None:
        tag = _strip_ns(elem.tag)
        if tag == "defs":
            return
        cur_rots = rotations + _parse_svg_rotations(elem.attrib.get("transform"))
        props = _svg_presentation(elem)
        fill = _resolve_svg_color(props["fill"], gradients) if "fill" in props else inherited_fill
        stroke = (
            _resolve_svg_color(props["stroke"], gradients)
            if "stroke" in props
            else inherited_stroke
        )
        sw = _svg_float(props.get("stroke-width"), inherited_sw)
        sw_px = max(1, round(sw * scale_stroke))
        raw_rule = props.get("fill-rule", "").strip().lower()
        fill_rule = inherited_fill_rule if raw_rule in ("", "inherit") else raw_rule
        if fill_rule not in ("nonzero", "evenodd"):
            raise ValueError(f"unsupported SVG fill-rule {raw_rule!r}")

        if tag in ("svg", "g"):
            for child in elem:
                walk(child, cur_rots, fill, stroke, sw, fill_rule)
        elif tag == "rect":
            x = _svg_float(elem.attrib.get("x"))
            y = _svg_float(elem.attrib.get("y"))
            w = _svg_float(elem.attrib.get("width"))
            h = _svg_float(elem.attrib.get("height"))
            if w > 0 and h > 0:
                draw_poly(
                    [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
                    cur_rots,
                    fill,
                    stroke,
                    sw_px,
                )
        elif tag == "circle":
            cx = _svg_float(elem.attrib.get("cx"))
            cy = _svg_float(elem.attrib.get("cy"))
            r = _svg_float(elem.attrib.get("r"))
            if r > 0:
                pts = [
                    (
                        cx + r * math.cos(2 * math.pi * k / 48),
                        cy + r * math.sin(2 * math.pi * k / 48),
                    )
                    for k in range(48)
                ]
                draw_poly(pts, cur_rots, fill, stroke, sw_px)
        elif tag == "ellipse":
            cx = _svg_float(elem.attrib.get("cx"))
            cy = _svg_float(elem.attrib.get("cy"))
            rx = _svg_float(elem.attrib.get("rx"))
            ry = _svg_float(elem.attrib.get("ry"))
            if rx > 0 and ry > 0:
                pts = [
                    (
                        cx + rx * math.cos(2 * math.pi * k / 48),
                        cy + ry * math.sin(2 * math.pi * k / 48),
                    )
                    for k in range(48)
                ]
                draw_poly(pts, cur_rots, fill, stroke, sw_px)
        elif tag == "polygon":
            nums = [float(n) for n in _NUM_RE.findall(elem.attrib.get("points", ""))]
            pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
            draw_poly(pts, cur_rots, fill, stroke, sw_px)
        elif tag == "line":
            x1, y1 = _svg_float(elem.attrib.get("x1")), _svg_float(elem.attrib.get("y1"))
            x2, y2 = _svg_float(elem.attrib.get("x2")), _svg_float(elem.attrib.get("y2"))
            if stroke is not None:
                try:
                    draw.line(map_pts([(x1, y1), (x2, y2)], cur_rots), fill=stroke, width=sw_px)
                except ValueError:
                    return
        elif tag == "path":
            subpaths = [
                (pts, closed)
                for pts, closed in _parse_svg_path_subpaths(elem.attrib.get("d", ""))
                if len(pts) > 1
            ]
            areas = [pts for pts, _ in subpaths if len(pts) >= 3]
            if fill is not None and len(areas) > 1:
                if fill_rule != "evenodd":
                    raise ValueError("compound nonzero-filled SVG paths are not supported")
                fill_even_odd(areas, cur_rots, fill)
                fill = None  # filled; only the outlines are left to draw
            for pts, closed in subpaths:
                if len(pts) >= 3 and (fill is not None or stroke is not None):
                    draw_poly(pts, cur_rots, fill, stroke, sw_px, close_stroke=closed)
                elif stroke is not None:
                    mapped = map_pts(pts, cur_rots)
                    outline = [*mapped, mapped[0]] if closed else mapped
                    try:
                        draw.line(outline, fill=stroke, width=sw_px)
                    except ValueError:
                        continue

    walk(root, [], "#000000", None, 1.0, "nonzero")  # SVG defaults: black fill, no stroke
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def rasterize_svg_to_png(
    svg_bytes: bytes,
    width: int = DEFAULT_SVG_WIDTH,
    height: int = DEFAULT_SVG_HEIGHT,
    background: str = DEFAULT_SVG_BACKGROUND,
) -> bytes | None:
    """Rasterize SVG bytes to PNG for GPU VLM backends (requires optional cairosvg or Pillow).

    Returns ``None`` if the input cannot be rasterized or neither backend library is installed,
    allowing callers to fall back gracefully (e.g. ``--backend mock`` accepts raw SVG bytes).
    """
    if (
        not svg_bytes
        or len(svg_bytes) > _MAX_SVG_BYTES
        or not (1 <= width <= _MAX_SVG_RENDER_DIM and 1 <= height <= _MAX_SVG_RENDER_DIM)
    ):
        return None
    try:
        import cairosvg
    except (ImportError, OSError):
        cairosvg = None
    if cairosvg is not None:
        try:
            rendered = cairosvg.svg2png(
                bytestring=svg_bytes,
                output_width=width,
                output_height=height,
                background_color=background,
            )
            if isinstance(rendered, bytes) and rendered:
                return rendered
        except Exception:
            pass
    try:
        return _rasterize_svg_with_pil(svg_bytes, width, height, background)
    except Exception:  # e.g. an overflowing stroke width: keep the raw-SVG passthrough
        return None


def prepare_image_bytes(image_bytes: bytes, mime: str) -> tuple[bytes, str]:
    """Convert SVG payloads to PNG when possible so GPU VLM backends can decode them."""
    if mime.lower().split(";", 1)[0].strip() == "image/svg+xml":
        png = rasterize_svg_to_png(image_bytes)
        if png is not None:
            return png, "image/png"
    return image_bytes, mime


def _to_finite_float(value: Any, axis: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Coordinate {axis} cannot be a boolean: {value!r}")
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        try:
            num = float(value.strip())
        except ValueError:
            raise ValueError(f"Coordinate {axis} is not a number: {value!r}") from None
    else:
        raise ValueError(f"Coordinate {axis} must be numeric, got {type(value).__name__}")
    if not math.isfinite(num):
        raise ValueError(f"Coordinate {axis} must be finite, got {value!r}")
    return num


def _validate_image_size(image_size: tuple[int, int] | None) -> tuple[float, float] | None:
    if image_size is None:
        return None
    if isinstance(image_size, (str, bytes)) or not isinstance(image_size, (tuple, list)):
        raise ValueError(
            f"image_size must be a (width, height) pair of positive finite numbers, "
            f"got {image_size!r}"
        )
    if len(image_size) != 2:
        raise ValueError(
            f"image_size must be a (width, height) pair of positive finite numbers, "
            f"got {image_size!r}"
        )
    w_raw, h_raw = image_size
    if (
        isinstance(w_raw, bool)
        or isinstance(h_raw, bool)
        or not isinstance(w_raw, (int, float))
        or not isinstance(h_raw, (int, float))
    ):
        raise ValueError(
            f"image_size must be a (width, height) pair of positive finite numbers, "
            f"got {image_size!r}"
        )
    w, h = float(w_raw), float(h_raw)
    if not (math.isfinite(w) and math.isfinite(h) and w > 0.0 and h > 0.0):
        raise ValueError(
            f"image_size must be a (width, height) pair of positive finite numbers, "
            f"got {image_size!r}"
        )
    return w, h


def _normalize_coords(
    raw_x: Any,
    raw_y: Any,
    *,
    allow_thousand_scale: bool = True,
    image_size: tuple[int, int] | None = None,
) -> tuple[float, float]:
    dims = _validate_image_size(image_size)
    x = _to_finite_float(raw_x, "x")
    y = _to_finite_float(raw_y, "y")
    if x < 0.0 or y < 0.0:
        raise ValueError(f"Coordinates out of range [0.0, 1.0]: ({x}, {y})")
    if x <= 1.0 and y <= 1.0:
        return x, y
    if allow_thousand_scale:
        if dims is not None:
            w, h = dims
            if x <= w and y <= h:
                return x / w, y / h
            raise ValueError(f"Pixel coordinates out of range [0, {w:g}] x [0, {h:g}]: ({x}, {y})")
        if max(x, y) <= 1000.0 and x.is_integer() and y.is_integer():
            return x / 1000.0, y / 1000.0
    raise ValueError(f"Coordinates out of range [0.0, 1.0]: ({x}, {y})")


def _extract_reasoning(obj: dict[str, Any]) -> str:
    for key in ("reasoning", "reason", "label"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _candidate_from_json(data: Any) -> tuple[Any, Any, str] | None:
    if isinstance(data, dict):
        if "x" in data and "y" in data:
            return data["x"], data["y"], _extract_reasoning(data)
        grab = data.get("grab")
        if isinstance(grab, dict) and "x" in grab and "y" in grab:
            return grab["x"], grab["y"], _extract_reasoning(data)
        for key in ("point", "point_2d", "coordinates", "coords"):
            pair = data.get(key)
            if isinstance(pair, list) and len(pair) == 2:
                return pair[0], pair[1], _extract_reasoning(data)
        return None
    if isinstance(data, list):
        if (
            len(data) == 2
            and not isinstance(data[0], (dict, list))
            and not isinstance(data[1], (dict, list))
        ):
            return data[0], data[1], ""
        if len(data) == 1 and isinstance(data[0], dict):
            return _candidate_from_json(data[0])
    return None


def _iter_json_candidates(snippet: str) -> Iterator[tuple[Any, Any, str]]:
    """Yield every JSON coordinate candidate found in `snippet`, in order."""
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(snippet):
        if ch not in "{[":
            continue
        try:
            obj, _ = decoder.raw_decode(snippet, idx)
        except json.JSONDecodeError:
            continue
        candidate = _candidate_from_json(obj)
        if candidate is not None:
            yield candidate


def parse_grab_point(
    text: str, *, image_size: tuple[int, int] | None = None
) -> tuple[float, float, str]:
    """Parse a normalized (x, y, reasoning) grab point from raw VLM output.

    Supports:
    - JSON objects ``{"x": 0.42, "y": 0.61, "reasoning": "..."}`` (plain or in markdown fences)
    - Pixel coordinates scaled by ``image_size=(width, height)`` when provided (Qwen2.5-VL outputs
      native pixel coordinates for the image it sees rather than 0..1000)
    - 0..1000 integer coordinates when ``image_size`` is omitted (legacy fallback)
    - 2D point arrays ``[x, y]`` or tuples ``(x, y)``

    Skips invalid or out-of-range candidates and raises ``ValueError`` only when no valid
    finite coordinates in ``[0.0, 1.0]`` are found anywhere in the output. Raises ``ValueError``
    immediately if ``image_size`` is invalid.
    """
    _validate_image_size(image_size)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("VLM response is empty")

    # Prefer fenced blocks first, then fall back to the full response.
    snippets = [m.group(1) for m in _FENCE_RE.finditer(text)]
    snippets.append(text)
    last_error: ValueError | None = None

    for snippet in snippets:
        for raw_x, raw_y, reasoning in _iter_json_candidates(snippet):
            try:
                x, y = _normalize_coords(raw_x, raw_y, image_size=image_size)
                return x, y, reasoning
            except ValueError as error:
                last_error = error

    for snippet in snippets:
        for match in _PAIR_RE.finditer(snippet):
            try:
                x, y = _normalize_coords(match.group(1), match.group(2), image_size=image_size)
                return x, y, ""
            except ValueError as error:
                last_error = error

    preview = text.strip().replace("\n", " ")[:160]
    if last_error is not None:
        raise ValueError(
            f"Could not parse valid grab point from VLM output ({last_error}): {preview!r}"
        ) from last_error
    raise ValueError(f"Could not parse grab point from VLM output: {preview!r}")


class VLMGrabClient:
    """HTTP client for `scripts/vlm_server.py` (standard library only)."""

    def __init__(self, url: str | None = None, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.url = _validate_http_url(url) if url is not None else default_vlm_url()
        self.timeout_s = _validate_timeout(timeout_s)

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.url + path, data=data, method=method)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as reply:
                raw = reply.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as error:
            try:
                detail = error.read(_MAX_ERROR_BODY_BYTES)
            finally:
                error.close()
            message = detail.decode("utf-8", errors="replace")
            try:
                parsed_err = json.loads(message)
                if isinstance(parsed_err, dict) and parsed_err.get("error"):
                    message = str(parsed_err["error"])
            except json.JSONDecodeError:
                pass
            raise VLMError(f"{method} {path}: HTTP {error.code}: {message[:400]}") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise VLMError(
                f"Cannot reach VLM server at {self.url} ({error}). "
                "Start `python scripts/vlm_server.py`, verify your SSH tunnel "
                "(`ssh -L 8090:127.0.0.1:8090 ...`), or set VLM_URL in .env."
            ) from error

        if len(raw) > MAX_RESPONSE_BYTES:
            raise VLMError(
                f"{method} {path}: server response exceeds limit of {MAX_RESPONSE_BYTES} bytes"
            )
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise VLMError(f"{method} {path}: server returned invalid JSON ({error})") from error
        if not isinstance(parsed, dict):
            raise VLMError(f"{method} {path}: expected JSON object, got {type(parsed).__name__}")
        return parsed

    def health(self) -> dict[str, Any]:
        """Call ``GET /health`` and return server metadata."""
        return self._call("GET", "/health")

    def predict_image_bytes(
        self,
        image_bytes: bytes,
        object_name: str = "object",
        prompt: str | None = None,
        mime: str = "image/jpeg",
    ) -> GrabPrediction:
        """Send raw image bytes to ``POST /predict`` and return a validated ``GrabPrediction``."""
        if not image_bytes:
            raise ValueError("image_bytes must not be empty")
        payload: dict[str, Any] = {
            "image_b64": base64.b64encode(image_bytes).decode("ascii"),
            "mime": mime,
            "object": object_name,
        }
        if prompt is not None:
            payload["prompt"] = prompt

        reply = self._call("POST", "/predict", payload)
        if not reply.get("ok"):
            raise VLMError(f"VLM prediction failed: {reply.get('error') or reply}")
        try:
            x, y = _normalize_coords(reply.get("x"), reply.get("y"), allow_thousand_scale=False)
            latency_ms = _to_finite_float(reply.get("latency_ms", 0.0), "latency_ms")
        except ValueError as error:
            raise VLMError(f"VLM server returned invalid prediction fields: {error}") from error

        return GrabPrediction(
            x=x,
            y=y,
            label=str(reply.get("label") or object_name),
            reasoning=str(reply.get("reasoning") or ""),
            latency_ms=latency_ms,
            model=str(reply.get("model") or ""),
        )

    def predict_file(
        self,
        image_path: Path | str,
        object_name: str | None = None,
        prompt: str | None = None,
    ) -> GrabPrediction:
        """Read an image file from disk, infer its MIME type, and predict its grab point.

        SVG files are automatically rasterized to PNG when ``cairosvg`` or ``Pillow`` is available
        so GPU VLM backends can decode them directly.
        """
        path = Path(image_path)
        image_bytes, mime = prepare_image_bytes(path.read_bytes(), infer_mime(path))
        label = object_name if object_name is not None else (path.stem or "object")
        return self.predict_image_bytes(
            image_bytes,
            object_name=label,
            prompt=prompt,
            mime=mime,
        )
