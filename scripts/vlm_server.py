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
        self._model = model_cls.from_pretrained(model_name, **load_kwargs)
        if explicit_move is not None:
            self._model = self._model.to(explicit_move)
        self._model.eval()
        self.device_name = str(next(self._model.parameters()).device)

    def _resolve_model_class(self, transformers: Any) -> Any:
        raise NotImplementedError

    def predict(
        self,
        image_bytes: bytes,
        object_name: str,
        prompt: str | None = None,
        mime: str = "image/jpeg",
    ) -> tuple[float, float, str]:
        del mime
        try:
            image = self._pil_image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as error:
            raise BadInputError(
                f"Could not decode image bytes ({error}). "
                "GPU backends require raster images (JPEG, PNG, or WebP)."
            ) from error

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
            chat_text = self._processor.apply_chat_template(
                fallback_messages, tokenize=False, add_generation_prompt=True
            )

        with self._lock:
            inputs = self._processor(
                text=[chat_text],
                images=[image],
                padding=True,
                return_tensors="pt",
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
            prompt_len = inputs["input_ids"].shape[1]
            trimmed = generated_ids[:, prompt_len:]
            output_text = self._processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

        return parse_grab_point(output_text)


class Qwen2VLBackend(_HFVisionBackend):
    """Qwen2.5-VL inference backend (`Qwen2_5_VLForConditionalGeneration`, bf16 on CUDA)."""

    backend_name = "qwen2_vl"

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
) -> ThreadingHTTPServer:
    """Build a threaded HTTP server exposing ``GET /health`` and ``POST /predict``."""

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: HTTPStatus | int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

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

            raw_body = self.rfile.read(content_length)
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
    parser.add_argument("--quiet", action="store_true", help="suppress per-request HTTP logs")
    args = parser.parse_args(argv)

    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be >= 1")

    port = args.port if args.port is not None else default_port()
    backend = create_backend(
        args.backend,
        model_name=args.model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )
    server = make_server(args.host, port, backend, quiet=args.quiet)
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
