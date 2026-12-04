"""HTTP inference server for VLM grab-point prediction (GPU VM + local mock backend).

    python scripts/vlm_server.py                                  # mock backend on 127.0.0.1:8090
    python scripts/vlm_server.py --backend qwen2_vl --model Qwen/Qwen2.5-VL-3B-Instruct
    python scripts/vlm_server.py --backend hf_auto --model Qwen/Qwen2.5-VL-7B-Instruct

Standard library only for `--backend mock` (no FastAPI, uvicorn, torch, or PIL needed). GPU
dependencies (`torch`, `transformers`, `PIL`) are lazily imported only when `--backend qwen2_vl`
or `--backend hf_auto` is selected. See `docs/GPU_VLM.md` for L4 VM setup and SSH tunneling.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import io
import json
import math
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.vlm_grab import (  # noqa: E402
    DEFAULT_VLM_PORT,
    SYSTEM_PROMPT,
    build_grasp_prompt,
    parse_grab_point,
)

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_MAX_NEW_TOKENS = 128
MAX_BODY_BYTES = 10_000_000
MAX_IMAGE_PIXELS = 16_000_000
DEFAULT_MAX_IN_FLIGHT = 4
DEFAULT_REQUEST_TIMEOUT_S = 30.0


class BadInputError(ValueError):
    """Raised when a client sends a malformed request or undecodable image."""


class GrabBackend(Protocol):
    name: str
    model_name: str
    device_name: str
    cuda_available: bool

    def predict(
        self,
        image_bytes: bytes,
        object_name: str,
        prompt: str | None = None,
        mime: str = "image/jpeg",
    ) -> tuple[float, float, str]: ...


class MockBackend:
    """Deterministic zero-GPU backend returning normalized grab points inside [0.2, 0.8]."""

    def __init__(self, model_name: str = "mock") -> None:
        self.name = "mock"
        self.model_name = model_name
        self.device_name = "cpu"
        self.cuda_available = False

    def predict(
        self,
        image_bytes: bytes,
        object_name: str,
        prompt: str | None = None,
        mime: str = "image/jpeg",
    ) -> tuple[float, float, str]:
        del prompt, mime
        label = (object_name or "object").strip() or "object"
        digest = hashlib.sha256(image_bytes + b"\x00" + label.encode("utf-8")).digest()
        u = int.from_bytes(digest[0:4], "big") / 0xFFFFFFFF
        v = int.from_bytes(digest[4:8], "big") / 0xFFFFFFFF
        x = round(0.2 + 0.6 * u, 4)
        y = round(0.2 + 0.6 * v, 4)
        return x, y, f"mock deterministic grab point for {label}"


def _from_pretrained_dtype_key(transformers: Any) -> str:
    """Use `dtype` on transformers >= 4.56 and `torch_dtype` on older releases."""
    version = str(getattr(transformers, "__version__", ""))
    try:
        major, minor = (int(part) for part in version.split(".")[:2])
    except ValueError:
        return "torch_dtype"
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


def _has_chat_template(processor: Any) -> bool:
    """Return True if an HF processor defines a chat template for `apply_chat_template`."""
    if not callable(getattr(processor, "apply_chat_template", None)):
        return False
    if getattr(processor, "chat_template", None):
        return True
    tokenizer = getattr(processor, "tokenizer", None)
    return bool(getattr(tokenizer, "chat_template", None))


class _HFVisionBackend:
    """Shared Hugging Face vision-language inference backend (lazy GPU imports)."""

    backend_name: str = "hf_auto"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> None:
        try:
            import torch
            import transformers
            from PIL import Image
        except ImportError as error:
            raise RuntimeError(
                f"Backend {self.backend_name!r} requires torch, transformers, and pillow "
                f"({error}). Install them with: "
                "pip install torch transformers accelerate pillow qwen-vl-utils"
            ) from error

        self._torch = torch
        self._pil_image = Image
        self._max_new_tokens = max_new_tokens
        self._lock = threading.Lock()
        self.name = self.backend_name
        self.model_name = model_name
        self.cuda_available = bool(torch.cuda.is_available())

        dtype_key = _from_pretrained_dtype_key(transformers)
        model_cls = self._resolve_model_class(transformers)
        load_kwargs: dict[str, Any] = {}
        explicit_move: str | None = None

        if device == "auto":
            if self.cuda_available:
                load_kwargs[dtype_key] = torch.bfloat16
                load_kwargs["device_map"] = "auto"
            else:
                load_kwargs[dtype_key] = torch.float32
                explicit_move = "cpu"
        elif device.startswith("cuda"):
            load_kwargs[dtype_key] = torch.bfloat16
            load_kwargs["device_map"] = {"": device}
        else:
            load_kwargs[dtype_key] = torch.float32
            explicit_move = device

        self._processor = transformers.AutoProcessor.from_pretrained(model_name)
        if not _has_chat_template(self._processor):
            raise RuntimeError(
                f"Model {model_name!r} processor has no chat template (`chat_template` is unset). "
                "Use an instruction-tuned chat VLM (such as "
                f"{DEFAULT_MODEL!r})."
            )
        self._model = model_cls.from_pretrained(model_name, **load_kwargs)
        if explicit_move is not None:
            self._model = self._model.to(explicit_move)
        self._model.eval()
        self.device_name = str(next(self._model.parameters()).device)

    def _resolve_model_class(self, transformers: Any) -> Any:
        raise NotImplementedError

    def _uses_pixel_coords(self) -> bool:
        """Return True if this model emits native pixel coordinates (e.g. Qwen2.5-VL).

        Generic HF VLMs loaded via `hf_auto` (such as Qwen2-VL) may emit 0..1000 normalized
        integer coordinates rather than pixel coordinates, so only opt into pixel scaling when
        running `Qwen2VLBackend` or a Qwen2.5-VL model.
        """
        model_type = str(getattr(getattr(self._model, "config", None), "model_type", "")).lower()
        if model_type == "qwen2_5_vl":
            return True
        lowered = self.model_name.lower()
        return "qwen2.5-vl" in lowered or "qwen2_5_vl" in lowered or "qwen2.5_vl" in lowered

    def _coord_image_size(self, inputs: Any, image: Any) -> tuple[int, int]:
        """Return the pixel `(width, height)` frame matching the model's coordinate outputs.

        Qwen2.5-VL smart-resizes input images to multiples of `patch_size * merge_size` and
        records the resized patch grid in `inputs["image_grid_thw"]` with shape `(1, 3)` =
        `[t, grid_h, grid_w]`. Multiplying `(grid_w, grid_h)` by `patch_size` (14 by default on
        `processor.image_processor.patch_size`) recovers the exact pixel dimensions the model
        attended to. When `image_grid_thw` or `patch_size` is absent (e.g. non-Qwen HF VLMs or
        unit-test mocks), fall back cleanly to `(image.width, image.height)`.
        """
        fallback = (int(image.width), int(image.height))
        grid_thw = inputs.get("image_grid_thw") if hasattr(inputs, "get") else None
        if grid_thw is None:
            return fallback

        patch_size = getattr(getattr(self._processor, "image_processor", None), "patch_size", None)
        if patch_size is None:
            vision_cfg = getattr(getattr(self._model, "config", None), "vision_config", None)
            patch_size = getattr(vision_cfg, "patch_size", None)
        if (
            isinstance(patch_size, bool)
            or not isinstance(patch_size, (int, float))
            or not math.isfinite(patch_size)
            or patch_size <= 0
        ):
            return fallback

        try:
            tensor = grid_thw.detach() if hasattr(grid_thw, "detach") else grid_thw
            if hasattr(tensor, "cpu"):
                tensor = tensor.cpu()
            raw = tensor.tolist() if hasattr(tensor, "tolist") else list(tensor)
        except Exception:
            return fallback

        row = raw[0] if raw and isinstance(raw[0], (list, tuple)) else raw
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            return fallback
        _, grid_h, grid_w = row
        if (
            isinstance(grid_h, bool)
            or isinstance(grid_w, bool)
            or not isinstance(grid_h, (int, float))
            or not isinstance(grid_w, (int, float))
            or not (math.isfinite(grid_h) and math.isfinite(grid_w))
            or grid_h <= 0
            or grid_w <= 0
        ):
            return fallback

        width = round(grid_w * patch_size)
        height = round(grid_h * patch_size)
        if width <= 0 or height <= 0:
            return fallback
        return (int(width), int(height))

    def predict(
        self,
        image_bytes: bytes,
        object_name: str,
        prompt: str | None = None,
        mime: str = "image/jpeg",
    ) -> tuple[float, float, str]:
        del mime
        try:
            opened = self._pil_image.open(io.BytesIO(image_bytes))
        except Exception as error:
            raise BadInputError(
                f"Could not decode image bytes ({error}). "
                "GPU backends require raster images (JPEG, PNG, or WebP)."
            ) from error
        try:
            pixels = int(opened.width) * int(opened.height)
            if pixels <= 0 or pixels > MAX_IMAGE_PIXELS:
                raise BadInputError(
                    f"Image resolution {opened.width}x{opened.height} ({pixels} pixels) exceeds "
                    f"limit of {MAX_IMAGE_PIXELS} pixels"
                )
            image = opened.convert("RGB")
        except BadInputError:
            raise
        except Exception as error:
            raise BadInputError(
                f"Could not decode image bytes ({error}). "
                "GPU backends require raster images (JPEG, PNG, or WebP)."
            ) from error
        finally:
            close = getattr(opened, "close", None)
            if callable(close):
                close()

        user_prompt = build_grasp_prompt(object_name, prompt)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        try:
            chat_text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            fallback_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": f"{SYSTEM_PROMPT}\n\n{user_prompt}"},
                    ],
                }
            ]
            try:
                chat_text = self._processor.apply_chat_template(
                    fallback_messages, tokenize=False, add_generation_prompt=True
                )
            except Exception as error:
                raise RuntimeError(
                    f"Model {self.model_name!r} failed to format chat prompt: {error}"
                ) from error

        with self._lock:
            inputs = self._processor(
                text=[chat_text],
                images=[image],
                padding=True,
                return_tensors="pt",
            )
            coord_size = (
                self._coord_image_size(inputs, image) if self._uses_pixel_coords() else None
            )
            target_device = next(self._model.parameters()).device
            inputs = {
                key: value.to(target_device) if hasattr(value, "to") else value
                for key, value in inputs.items()
            }
            with self._torch.inference_mode():
                generated_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self._max_new_tokens,
                    do_sample=False,
                )
            if getattr(getattr(self._model, "config", None), "is_encoder_decoder", False):
                trimmed = generated_ids
            else:
                prompt_len = inputs["input_ids"].shape[1]
                trimmed = generated_ids[:, prompt_len:]
            output_text = self._processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

        return parse_grab_point(output_text, image_size=coord_size)


class Qwen2VLBackend(_HFVisionBackend):
    """Qwen2.5-VL inference backend (`Qwen2_5_VLForConditionalGeneration`, bf16 on CUDA)."""

    backend_name = "qwen2_vl"

    def _uses_pixel_coords(self) -> bool:
        return True

    def _resolve_model_class(self, transformers: Any) -> Any:
        model_cls = getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None)
        if model_cls is None:
            raise RuntimeError(
                "Installed `transformers` does not provide `Qwen2_5_VLForConditionalGeneration`. "
                "Upgrade with: pip install -U transformers accelerate pillow qwen-vl-utils"
            )
        return model_cls


class HFAutoBackend(_HFVisionBackend):
    """Generic Hugging Face vision-language backend (`AutoModelForImageTextToText`)."""

    backend_name = "hf_auto"

    def _resolve_model_class(self, transformers: Any) -> Any:
        model_cls = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(
            transformers, "AutoModelForVision2Seq", None
        )
        if model_cls is None:
            raise RuntimeError(
                "Installed `transformers` does not provide `AutoModelForImageTextToText`."
            )
        return model_cls


def create_backend(
    backend_name: str,
    model_name: str = DEFAULT_MODEL,
    device: str = "auto",
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> GrabBackend:
    """Instantiate the requested grab-point inference backend."""
    if backend_name == "mock":
        return MockBackend()
    if backend_name == "qwen2_vl":
        return Qwen2VLBackend(model_name=model_name, device=device, max_new_tokens=max_new_tokens)
    if backend_name == "hf_auto":
        return HFAutoBackend(model_name=model_name, device=device, max_new_tokens=max_new_tokens)
    raise ValueError(f"Unknown backend {backend_name!r} (choose mock, qwen2_vl, or hf_auto)")


def _decode_image_b64(raw: Any) -> bytes:
    if not isinstance(raw, str) or not raw.strip():
        raise BadInputError("Field `image_b64` must be a non-empty base64 string")
    encoded = raw.strip()
    if encoded.startswith("data:") and ";base64," in encoded:
        encoded = encoded.split(";base64,", 1)[1]
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise BadInputError(f"Invalid base64 in `image_b64`: {error}") from error
    if not image_bytes:
        raise BadInputError("Decoded `image_b64` is empty")
    return image_bytes


def make_server(
    host: str,
    port: int,
    backend: GrabBackend,
    *,
    quiet: bool = False,
    max_in_flight: int = DEFAULT_MAX_IN_FLIGHT,
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
) -> ThreadingHTTPServer:
    """Build a threaded HTTP server exposing ``GET /health`` and ``POST /predict``."""
    if isinstance(max_in_flight, bool) or max_in_flight < 1:
        raise ValueError(f"max_in_flight must be >= 1, got {max_in_flight!r}")
    if (
        isinstance(request_timeout_s, bool)
        or not math.isfinite(request_timeout_s)
        or request_timeout_s <= 0
    ):
        raise ValueError(
            f"request_timeout_s must be positive and finite, got {request_timeout_s!r}"
        )

    # Bound concurrent /predict requests so stalled callers cannot exhaust RAM or GPU queue.
    in_flight = threading.BoundedSemaphore(max_in_flight)

    class Handler(BaseHTTPRequestHandler):
        # Socket timeout bounds slow/stalled clients while reading bodies or writing responses.
        timeout = float(request_timeout_s)

        def _send_json(self, status: HTTPStatus | int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return

        def do_GET(self) -> None:  # noqa: N802 (http.server naming)
            path = urlsplit(self.path).path
            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "backend": backend.name,
                        "model": backend.model_name,
                        "device": backend.device_name,
                        "cuda_available": backend.cuda_available,
                    },
                )
                return
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {
                    "ok": False,
                    "error": f"Not found: {path} (expected GET /health or POST /predict)",
                },
            )

        def do_POST(self) -> None:  # noqa: N802 (http.server naming)
            path = urlsplit(self.path).path
            if path != "/predict":
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"ok": False, "error": f"Not found: {path} (expected POST /predict)"},
                )
                return

            raw_length = self.headers.get("Content-Length")
            try:
                content_length = int(raw_length) if raw_length is not None else -1
            except ValueError:
                content_length = -1
            if content_length < 0:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Missing or invalid Content-Length header"},
                )
                return
            if content_length > MAX_BODY_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {
                        "ok": False,
                        "error": f"Request body ({content_length} bytes) exceeds limit of "
                        f"{MAX_BODY_BYTES} bytes",
                    },
                )
                return

            if not in_flight.acquire(blocking=False):
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"ok": False, "error": "Server busy: too many concurrent prediction requests"},
                )
                return

            try:
                self._handle_predict(content_length)
            finally:
                in_flight.release()

        def _handle_predict(self, content_length: int) -> None:
            try:
                raw_body = self.rfile.read(content_length)
            except TimeoutError:
                self._send_json(
                    HTTPStatus.REQUEST_TIMEOUT,
                    {"ok": False, "error": "Timed out while reading request body"},
                )
                return
            except (BrokenPipeError, ConnectionResetError):
                return
            if len(raw_body) != content_length:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Incomplete request body"},
                )
                return

            try:
                body = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": f"Invalid JSON request body: {error}"},
                )
                return
            if not isinstance(body, dict):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Request body must be a JSON object"},
                )
                return

            raw_object = body.get("object", "object")
            raw_prompt = body.get("prompt")
            raw_mime = body.get("mime", "image/jpeg")
            if raw_object is not None and not isinstance(raw_object, str):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Field `object` must be a string"},
                )
                return
            if raw_prompt is not None and not isinstance(raw_prompt, str):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": "Field `prompt` must be a string"},
                )
                return
            if raw_mime is not None and not isinstance(raw_mime, str):
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Field `mime` must be a string"}
                )
                return

            label = (raw_object or "object").strip() or "object"
            mime = (raw_mime or "image/jpeg").strip() or "image/jpeg"

            try:
                image_bytes = _decode_image_b64(body.get("image_b64"))
                started = time.perf_counter()
                x, y, reasoning = backend.predict(
                    image_bytes, object_name=label, prompt=raw_prompt, mime=mime
                )
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            except BadInputError as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(error)})
                return
            except ValueError as error:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"ok": False, "error": str(error)})
                return
            except Exception as error:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"{type(error).__name__}: {error}"},
                )
                return

            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "x": x,
                    "y": y,
                    "label": label,
                    "reasoning": reasoning,
                    "latency_ms": latency_ms,
                    "model": backend.model_name,
                },
            )

        def log_message(self, format: str, *args: object) -> None:
            if not quiet:
                super().log_message(format, *args)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def default_port() -> int:
    raw = config.get("VLM_PORT")
    if raw is None:
        return DEFAULT_VLM_PORT
    try:
        port = int(raw)
    except ValueError:
        raise SystemExit(f"VLM_PORT must be an integer, got {raw!r}") from None
    if not (1 <= port <= 65535):
        raise SystemExit(f"VLM_PORT must be between 1 and 65535, got {port}")
    return port


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help=(
            "listen address (default: 127.0.0.1; keep loopback and use SSH port forwarding on VMs)"
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        help=f"listen port (default: VLM_PORT or {DEFAULT_VLM_PORT})",
    )
    parser.add_argument(
        "--backend",
        choices=("mock", "qwen2_vl", "hf_auto"),
        default="mock",
        help="inference backend (default: mock)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face model ID for GPU backends (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="torch device or 'auto' (default: auto)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=f"maximum generated tokens for VLM output (default: {DEFAULT_MAX_NEW_TOKENS})",
    )
    parser.add_argument(
        "--max-in-flight",
        type=int,
        default=DEFAULT_MAX_IN_FLIGHT,
        help=(
            f"maximum concurrent /predict requests before HTTP 503 "
            f"(default: {DEFAULT_MAX_IN_FLIGHT})"
        ),
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT_S,
        help=f"socket I/O timeout per request in seconds (default: {DEFAULT_REQUEST_TIMEOUT_S})",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress per-request HTTP logs")
    args = parser.parse_args(argv)

    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be >= 1")
    if args.max_in_flight < 1:
        raise SystemExit("--max-in-flight must be >= 1")
    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        raise SystemExit("--request-timeout must be a positive finite number")

    port = args.port if args.port is not None else default_port()
    if not (0 <= port <= 65535):
        raise SystemExit(f"--port must be between 0 and 65535, got {port}")
    backend = create_backend(
        args.backend,
        model_name=args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )
    server = make_server(
        args.host,
        port,
        backend,
        quiet=args.quiet,
        max_in_flight=args.max_in_flight,
        request_timeout_s=args.request_timeout,
    )
    actual_port = server.server_address[1]
    print(
        f"VLM grab-point server: http://{args.host}:{actual_port}  "
        f"(backend={backend.name}, model={backend.model_name}, "
        f"device={backend.device_name}, cuda={backend.cuda_available})",
        flush=True,
    )
    print("Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
