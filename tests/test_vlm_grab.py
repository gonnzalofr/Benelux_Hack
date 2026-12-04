import contextlib
import http.client
import importlib.util
import io
import json
import sys
import threading
import types
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from benelux_hack import config
from benelux_hack.vlm_grab import (
    GrabPrediction,
    VLMError,
    VLMGrabClient,
    default_vlm_url,
    infer_mime,
    parse_grab_point,
    prepare_image_bytes,
    rasterize_svg_to_png,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def mock_vlm_server():
    server_mod = load_script("vlm_server")
    backend = server_mod.create_backend("mock")
    server = server_mod.make_server("127.0.0.1", 0, backend, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield base_url, server_mod
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# -- parse_grab_point ------------------------------------------------------------------------


def test_parse_plain_json_with_reasoning():
    x, y, reasoning = parse_grab_point('{"x": 0.42, "y": 0.61, "reasoning": "mug handle center"}')
    assert x == pytest.approx(0.42)
    assert y == pytest.approx(0.61)
    assert reasoning == "mug handle center"


def test_parse_fenced_json_and_prose():
    text = (
        "Looking at the top-down view, the handle is on the right:\n"
        "```json\n"
        '{"x": 0.72, "y": 0.48, "reasoning": "grip the handle"}\n'
        "```\n"
        "Hope that helps!"
    )
    x, y, reasoning = parse_grab_point(text)
    assert x == pytest.approx(0.72)
    assert y == pytest.approx(0.48)
    assert reasoning == "grip the handle"


def test_parse_unfenced_json_in_prose():
    x, y, reasoning = parse_grab_point('Best point: {"x": 0.0, "y": 1.0} on edge.')
    assert (x, y, reasoning) == (0.0, 1.0, "")


@pytest.mark.parametrize(
    ("raw", "expected_x", "expected_y", "expected_reason"),
    [
        ('{"x": 420, "y": 610, "reasoning": "qwen grid"}', 0.42, 0.61, "qwen grid"),
        ("[0, 1000]", 0.0, 1.0, ""),
        ("(500, 250)", 0.5, 0.25, ""),
        ('{"point_2d": [320, 480], "label": "spoon neck"}', 0.32, 0.48, "spoon neck"),
        ('[{"point_2d": [750, 200], "label": "key bow"}]', 0.75, 0.2, "key bow"),
    ],
)
def test_parse_qwen_1000_scale(raw, expected_x, expected_y, expected_reason):
    x, y, reasoning = parse_grab_point(raw)
    assert x == pytest.approx(expected_x)
    assert y == pytest.approx(expected_y)
    assert reasoning == expected_reason


@pytest.mark.parametrize(
    ("raw", "expected_x", "expected_y"),
    [
        ("[0.25, 0.75]", 0.25, 0.75),
        ("(0.35, 0.65)", 0.35, 0.65),
        ("Tap the screw head at (0.5313, 0.5).", 0.5313, 0.5),
        ('{"grab": {"x": 0.625, "y": 0.5}}', 0.625, 0.5),
    ],
)
def test_parse_array_tuple_and_nested_fallbacks(raw, expected_x, expected_y):
    x, y, _ = parse_grab_point(raw)
    assert x == pytest.approx(expected_x)
    assert y == pytest.approx(expected_y)


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "   ",
        "no coordinates in this text",
        "{}",
        "[0.1, 0.2, 0.3]",
        '{"x": -0.1, "y": 0.5}',
        '{"x": -10, "y": 500}',
        '{"x": 1.5, "y": 0.5}',
        '{"x": 1001, "y": 500}',
        "[1.2, 0.4]",
        "(0.5, -0.01)",
        '{"x": NaN, "y": 0.5}',
        '{"x": Infinity, "y": 0.5}',
        '{"x": -Infinity, "y": 0.5}',
        '{"x": "nan", "y": 0.5}',
        '{"x": true, "y": 0.5}',
        "[false, true]",
        '{"x": "oops", "y": 0.5}',
    ],
)
def test_parse_rejects_invalid_and_out_of_range(bad_text):
    with pytest.raises(ValueError):
        parse_grab_point(bad_text)


# -- default_vlm_url & infer_mime ------------------------------------------------------------


def test_default_vlm_url_uses_loopback_ip_and_env_overrides(monkeypatch):
    monkeypatch.setattr(config, "load_env", lambda path=config.ENV_FILE: None)
    monkeypatch.delenv("VLM_URL", raising=False)
    monkeypatch.delenv("VLM_PORT", raising=False)

    url = default_vlm_url()
    assert url == "http://127.0.0.1:8090"
    assert "localhost" not in url

    monkeypatch.setenv("VLM_PORT", "9123")
    assert default_vlm_url() == "http://127.0.0.1:9123"

    monkeypatch.setenv("VLM_URL", "http://127.0.0.1:9999/")
    assert default_vlm_url() == "http://127.0.0.1:9999"


@pytest.mark.parametrize("bad_port", ["abc", "0", "70000"])
def test_default_vlm_url_rejects_bad_port(monkeypatch, bad_port):
    monkeypatch.setattr(config, "load_env", lambda path=config.ENV_FILE: None)
    monkeypatch.delenv("VLM_URL", raising=False)
    monkeypatch.setenv("VLM_PORT", bad_port)
    with pytest.raises(ValueError, match="VLM_PORT"):
        default_vlm_url()


def test_infer_mime_handles_common_image_types():
    assert infer_mime("mug.png") == "image/png"
    assert infer_mime("mug.JPG") == "image/jpeg"
    assert infer_mime("mug.jpeg") == "image/jpeg"
    assert infer_mime("mug.webp") == "image/webp"


# -- end-to-end HTTP server + client ---------------------------------------------------------


def test_server_health_and_predict_image_bytes(mock_vlm_server):
    base_url, _ = mock_vlm_server
    client = VLMGrabClient(url=base_url)

    health = client.health()
    assert health == {
        "ok": True,
        "backend": "mock",
        "model": "mock",
        "device": "cpu",
        "cuda_available": False,
    }

    img = b"\xff\xd8\xff\xe0fake-jpeg-payload"
    pred1 = client.predict_image_bytes(img, object_name="mug", mime="image/jpeg")
    pred2 = client.predict_image_bytes(img, object_name="mug", mime="image/jpeg")
    pred_other_obj = client.predict_image_bytes(img, object_name="spoon", mime="image/jpeg")
    pred_other_img = client.predict_image_bytes(b"different-bytes", object_name="mug")

    assert isinstance(pred1, GrabPrediction)
    assert 0.2 <= pred1.x <= 0.8
    assert 0.2 <= pred1.y <= 0.8
    assert pred1.label == "mug"
    assert "mug" in pred1.reasoning
    assert pred1.latency_ms >= 0.0
    assert pred1.model == "mock"
    assert (pred1.x, pred1.y) == (pred2.x, pred2.y)
    assert (pred1.x, pred1.y) != (pred_other_obj.x, pred_other_obj.y)
    assert (pred1.x, pred1.y) != (pred_other_img.x, pred_other_img.y)

    with pytest.raises(ValueError, match="empty"):
        client.predict_image_bytes(b"")


def test_client_predict_file(mock_vlm_server, tmp_path):
    base_url, _ = mock_vlm_server
    client = VLMGrabClient(url=base_url)

    png_path = tmp_path / "wrench.png"
    png_path.write_bytes(b"\x89PNG\r\n\x1a\nfake-png")
    webp_path = tmp_path / "pen.webp"
    webp_path.write_bytes(b"RIFF\x00\x00\x00\x00WEBPfake")

    pred_png = client.predict_file(png_path)
    assert pred_png.label == "wrench"
    assert 0.2 <= pred_png.x <= 0.8
    assert 0.2 <= pred_png.y <= 0.8

    pred_custom = client.predict_file(webp_path, object_name="blue pen", prompt="grab cap")
    assert pred_custom.label == "blue pen"
    assert 0.2 <= pred_custom.x <= 0.8

    with pytest.raises(FileNotFoundError):
        client.predict_file(tmp_path / "missing.jpg")


def _raw_post(url: str, body: bytes) -> tuple[int, dict]:
    req = urllib.request.Request(
        url, data=body, method="POST", headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def test_server_error_responses(mock_vlm_server):
    base_url, server_mod = mock_vlm_server

    # Bad base64
    code, payload = _raw_post(f"{base_url}/predict", json.dumps({"image_b64": "!!!"}).encode())
    assert code == 400 and payload["ok"] is False

    # Missing image_b64
    code, payload = _raw_post(f"{base_url}/predict", json.dumps({"object": "mug"}).encode())
    assert code == 400 and payload["ok"] is False

    # Invalid JSON
    code, payload = _raw_post(f"{base_url}/predict", b"{not valid json")
    assert code == 400 and payload["ok"] is False

    # Non-object JSON
    code, payload = _raw_post(f"{base_url}/predict", b"[1, 2, 3]")
    assert code == 400 and payload["ok"] is False

    # 404 on unknown POST and GET
    code, payload = _raw_post(f"{base_url}/does-not-exist", b"{}")
    assert code == 404 and payload["ok"] is False
    with pytest.raises(urllib.error.HTTPError) as missing:
        urllib.request.urlopen(f"{base_url}/does-not-exist", timeout=5.0)
    assert missing.value.code == 404

    # Oversized Content-Length -> 413 without needing to stream 10 MB
    parts = urlsplit(base_url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=5.0)
    try:
        conn.putrequest("POST", "/predict")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(server_mod.MAX_BODY_BYTES + 1))
        conn.endheaders()
        response = conn.getresponse()
        body = json.loads(response.read())
        assert response.status == 413
        assert body["ok"] is False
    finally:
        conn.close()


def test_client_unreachable_gives_actionable_hint():
    # Bind and immediately close an ephemeral port so nothing listens there.
    server_mod = load_script("vlm_server")
    temp = server_mod.make_server("127.0.0.1", 0, server_mod.create_backend("mock"), quiet=True)
    closed_port = temp.server_address[1]
    temp.server_close()

    client = VLMGrabClient(url=f"http://127.0.0.1:{closed_port}", timeout_s=2.0)
    with pytest.raises(VLMError, match="VLM_URL"):
        client.health()


def test_vlm_predict_cli(mock_vlm_server, tmp_path, capsys):
    base_url, _ = mock_vlm_server
    predict_mod = load_script("vlm_predict")

    img = tmp_path / "mug.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0test-image")

    code = predict_mod.main(
        ["--image", str(img), "--object", "mug", "--url", base_url, "--append-objects"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "object:    mug" in out
    assert "Dry-run preview for app/objects.json" in out
    assert '"image": "mug.jpg"' in out

    code = predict_mod.main(["--image", str(img), "--url", base_url, "--json", "--append-objects"])
    assert code == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["label"] == "mug"
    assert 0.2 <= parsed["x"] <= 0.8
    assert parsed["objects_entry_preview"]["image"] == "mug.jpg"

    code = predict_mod.main(["--image", str(tmp_path / "nope.jpg"), "--url", base_url])
    assert code == 1
    assert "Error:" in capsys.readouterr().err


def test_server_returns_502_when_backend_output_cannot_be_parsed():
    server_mod = load_script("vlm_server")

    class BadOutputBackend:
        name = "bad"
        model_name = "bad-model"
        device_name = "cpu"
        cuda_available = False

        def predict(self, image_bytes, object_name, prompt=None, mime="image/jpeg"):
            raise ValueError("Could not parse grab point from VLM output")

    server = server_mod.make_server("127.0.0.1", 0, BadOutputBackend(), quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        client = VLMGrabClient(url=base_url)
        with pytest.raises(VLMError, match="HTTP 502"):
            client.predict_image_bytes(b"fake-bytes", object_name="mug")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# -- regression tests for review fixes & hardening -------------------------------------------


def test_parse_continues_after_invalid_candidates():
    # Out-of-range first fenced block followed by a valid second fenced block.
    two_fences = (
        '```json\n{"x": 1.5, "y": 0.5}\n```\n'
        "Adjusted:\n"
        '```json\n{"x": 0.4, "y": 0.6, "reasoning": "mug handle"}\n```'
    )
    x, y, reasoning = parse_grab_point(two_fences)
    assert (x, y, reasoning) == (pytest.approx(0.4), pytest.approx(0.6), "mug handle")

    # Invalid JSON object followed by valid JSON object in the same snippet.
    same_snippet = 'First try {"x": -0.1, "y": 0.5}; corrected {"x": 0.3, "y": 0.7}'
    x, y, reasoning = parse_grab_point(same_snippet)
    assert (x, y, reasoning) == (pytest.approx(0.3), pytest.approx(0.7), "")

    # Pixel dimensions tuple followed by a valid normalized coordinate pair.
    prose_pairs = "Image size is (1920, 1080); grasp at (0.42, 0.61)."
    x, y, reasoning = parse_grab_point(prose_pairs)
    assert (x, y, reasoning) == (pytest.approx(0.42), pytest.approx(0.61), "")

    # Multiple invalid blocks with no valid candidate must still be rejected.
    all_bad = '```json\n{"x": 1.5, "y": 0.5}\n```\n```json\n{"x": -0.2, "y": 0.5}\n```'
    with pytest.raises(ValueError):
        parse_grab_point(all_bad)


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://127.0.0.1:8090",
        "127.0.0.1:8090",
        "http://",
        "http://127.0.0.1:8090?foo=bar",
        "http://127.0.0.1:8090#frag",
    ],
)
def test_client_and_default_url_reject_non_http_urls(monkeypatch, bad_url):
    with pytest.raises(ValueError, match="http"):
        VLMGrabClient(url=bad_url)

    monkeypatch.setattr(config, "load_env", lambda path=config.ENV_FILE: None)
    monkeypatch.setenv("VLM_URL", bad_url)
    with pytest.raises(ValueError, match="http"):
        default_vlm_url()


@pytest.mark.parametrize("bad_timeout", [0, -1.0, float("nan"), float("inf"), True])
def test_client_rejects_invalid_timeout(bad_timeout):
    with pytest.raises(ValueError, match="timeout"):
        VLMGrabClient(url="http://127.0.0.1:8090", timeout_s=bad_timeout)


def test_client_rejects_oversized_response():
    big_payload = b'{"ok": true, "pad": "' + (b"a" * 1_100_000) + b'"}'

    class HugeHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(big_payload)))
            self.end_headers()
            self.wfile.write(big_payload)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), HugeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = VLMGrabClient(url=f"http://127.0.0.1:{server.server_address[1]}", timeout_s=5.0)
        with pytest.raises(VLMError, match="exceeds"):
            client.health()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_vlm_predict_cli_handles_invalid_config_cleanly(monkeypatch, tmp_path, capsys):
    predict_mod = load_script("vlm_predict")
    img = tmp_path / "mug.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0test")

    # Non-HTTP URL is rejected before urlopen touches the filesystem.
    code = predict_mod.main(["--image", str(img), "--url", "file:///etc/passwd"])
    err = capsys.readouterr().err
    assert code == 1
    assert "Error:" in err and "http" in err

    # Invalid VLM_PORT in env produces a clean CLI error instead of a traceback.
    monkeypatch.setattr(config, "load_env", lambda path=config.ENV_FILE: None)
    monkeypatch.delenv("VLM_URL", raising=False)
    monkeypatch.setenv("VLM_PORT", "not-a-port")
    code = predict_mod.main(["--image", str(img)])
    err = capsys.readouterr().err
    assert code == 1
    assert "Error:" in err and "VLM_PORT" in err


def _install_fake_gpu_modules(monkeypatch, *, processor, model_loaded_flag, pil_image_factory):
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.float32 = "fp32"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.inference_mode = contextlib.nullcontext

    class FakeModel:
        def to(self, _device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return iter([types.SimpleNamespace(device="cpu")])

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            model_loaded_flag["called"] = True
            return FakeModel()

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return processor

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.__version__ = "4.56.2"
    fake_transformers.AutoProcessor = FakeAutoProcessor
    fake_transformers.AutoModelForImageTextToText = FakeAutoModel

    fake_pil = types.ModuleType("PIL")
    fake_pil_image = types.ModuleType("PIL.Image")
    fake_pil_image.open = pil_image_factory
    fake_pil.Image = fake_pil_image

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_pil_image)


def test_hf_auto_rejects_processor_without_chat_template(monkeypatch):
    server_mod = load_script("vlm_server")
    model_loaded = {"called": False}

    class NoTemplateProcessor:
        chat_template = None
        tokenizer = types.SimpleNamespace(chat_template=None)

        def apply_chat_template(self, *_args, **_kwargs):
            raise ValueError("Cannot use apply_chat_template because chat_template is not set")

    _install_fake_gpu_modules(
        monkeypatch,
        processor=NoTemplateProcessor(),
        model_loaded_flag=model_loaded,
        pil_image_factory=lambda _bio: None,
    )

    with pytest.raises(RuntimeError, match="chat template"):
        server_mod.HFAutoBackend(model_name="Salesforce/blip2-flan-t5-xl", device="cpu")
    # Fail fast before downloading/loading model weights.
    assert model_loaded["called"] is False


def test_hf_auto_template_error_and_image_pixel_limit(monkeypatch):
    server_mod = load_script("vlm_server")
    model_loaded = {"called": False}
    convert_called = {"called": False}

    class BrokenTemplateProcessor:
        chat_template = "{{ messages }}"

        def apply_chat_template(self, *_args, **_kwargs):
            raise ValueError("broken template")

    class FakeImage:
        def __init__(self, width: int, height: int):
            self.width = width
            self.height = height
            self.closed = False

        def convert(self, _mode):
            convert_called["called"] = True
            return self

        def close(self):
            self.closed = True

    next_size = {"size": (10_000, 10_000)}
    _install_fake_gpu_modules(
        monkeypatch,
        processor=BrokenTemplateProcessor(),
        model_loaded_flag=model_loaded,
        pil_image_factory=lambda _bio: FakeImage(*next_size["size"]),
    )

    backend = server_mod.HFAutoBackend(model_name="org/fake-chat-vlm", device="cpu")
    assert model_loaded["called"] is True

    # 100 MP decompression bomb must be rejected before .convert("RGB") decompresses it.
    with pytest.raises(server_mod.BadInputError, match="pixels"):
        backend.predict(b"fake-bomb", object_name="mug")
    assert convert_called["called"] is False

    # Normal image hits broken chat template -> RuntimeError (HTTP 500), not ValueError (HTTP 502).
    next_size["size"] = (640, 480)
    with pytest.raises(RuntimeError, match="chat prompt"):
        backend.predict(b"fake-small-image", object_name="mug")


def test_server_limits_concurrent_predictions_with_503():
    server_mod = load_script("vlm_server")
    entered = threading.Event()
    release = threading.Event()

    class BlockingBackend:
        name = "blocking"
        model_name = "blocking-model"
        device_name = "cpu"
        cuda_available = False

        def predict(self, image_bytes, object_name, prompt=None, mime="image/jpeg"):
            entered.set()
            release.wait(timeout=5.0)
            return 0.5, 0.5, "ok"

    server = server_mod.make_server("127.0.0.1", 0, BlockingBackend(), quiet=True, max_in_flight=1)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    client = VLMGrabClient(url=base_url, timeout_s=5.0)
    first_result: list[GrabPrediction] = []
    first_error: list[Exception] = []

    def run_first():
        try:
            first_result.append(client.predict_image_bytes(b"img-1", object_name="mug"))
        except Exception as err:  # pragma: no cover - surfaced by assertion below
            first_error.append(err)

    worker = threading.Thread(target=run_first, daemon=True)
    try:
        worker.start()
        assert entered.wait(timeout=2.0)

        # Second concurrent request must be rejected immediately with HTTP 503.
        with pytest.raises(VLMError, match="HTTP 503"):
            client.predict_image_bytes(b"img-2", object_name="mug")

        # Release the first request; it completes and frees the slot for a follow-up request.
        release.set()
        worker.join(timeout=2.0)
        assert not first_error
        assert len(first_result) == 1
        assert (first_result[0].x, first_result[0].y) == (0.5, 0.5)

        follow_up = client.predict_image_bytes(b"img-3", object_name="mug")
        assert (follow_up.x, follow_up.y) == (0.5, 0.5)
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_server_times_out_stalled_request_body():
    server_mod = load_script("vlm_server")
    backend = server_mod.create_backend("mock")
    server = server_mod.make_server("127.0.0.1", 0, backend, quiet=True, request_timeout_s=0.25)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    parts = urlsplit(f"http://127.0.0.1:{server.server_address[1]}")
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=3.0)
    try:
        conn.putrequest("POST", "/predict")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", "200")
        conn.endheaders()
        # Send only a few bytes and stall so the server socket timeout fires.
        conn.send(b'{"image_b64":')
        response = conn.getresponse()
        body = json.loads(response.read())
        assert response.status == 408
        assert body["ok"] is False
    finally:
        conn.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# -- SVG rasterization and preparation -------------------------------------------------------


def test_rasterize_svg_handles_repo_objects_and_invalid_inputs():
    images_dir = Path(__file__).resolve().parents[1] / "app" / "static" / "images"
    svg_paths = sorted(images_dir.glob("*.svg"))
    assert len(svg_paths) >= 5

    # Invalid / oversized / out-of-bounds inputs always return None safely.
    assert rasterize_svg_to_png(b"") is None
    assert rasterize_svg_to_png(b"<not-svg/>") is None
    assert rasterize_svg_to_png(b"<svg><broken") is None
    assert rasterize_svg_to_png(b"<svg/>", width=0) is None
    assert rasterize_svg_to_png(b"<svg/>", width=99999) is None

    # Non-SVG payloads pass through prepare_image_bytes untouched.
    raw_png = b"\x89PNG\r\n\x1a\nfake"
    assert prepare_image_bytes(raw_png, "image/png") == (raw_png, "image/png")

    # When Pillow (or cairosvg) is installed, all repo SVGs rasterize to valid PNGs.
    try:
        from PIL import Image
    except ImportError:
        pytest.skip("Pillow not installed in this environment")

    import io

    for svg_path in svg_paths:
        raw = svg_path.read_bytes()
        png = rasterize_svg_to_png(raw, width=400, height=250)
        assert png is not None and png.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(io.BytesIO(png)) as img:
            assert img.size == (400, 250)
            # Every object SVG must draw visible foreground pixels over the #111111 background.
            extrema = img.getextrema()
            assert any(hi > 17 for _, hi in extrema), f"{svg_path.name} rendered blank"

        prepared, mime = prepare_image_bytes(raw, "image/svg+xml")
        assert mime == "image/png"
        assert prepared.startswith(b"\x89PNG\r\n\x1a\n")


def test_prepare_image_bytes_falls_back_to_svg_when_no_rasterizer(monkeypatch):
    import benelux_hack.vlm_grab as vlm_mod

    svg = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"/>'
    monkeypatch.setattr(vlm_mod, "rasterize_svg_to_png", lambda *_a, **_kw: None)
    data, mime = prepare_image_bytes(svg, "image/svg+xml")
    assert data == svg
    assert mime == "image/svg+xml"


def test_client_predict_file_accepts_repo_svg(mock_vlm_server):
    base_url, _ = mock_vlm_server
    client = VLMGrabClient(url=base_url)
    mug_svg = Path(__file__).resolve().parents[1] / "app" / "static" / "images" / "mug.svg"
    pred = client.predict_file(mug_svg, object_name="mug")
    assert pred.label == "mug"
    assert 0.2 <= pred.x <= 0.8 and 0.2 <= pred.y <= 0.8


def _rendered(svg: bytes):
    from PIL import Image

    png = rasterize_svg_to_png(svg, width=100, height=100)
    return None if png is None else Image.open(io.BytesIO(png)).convert("RGB")


def test_pillow_renderer_follows_svg_defaults_and_refuses_what_it_cannot_draw(monkeypatch):
    pytest.importorskip("PIL")
    import builtins

    real_import = builtins.__import__

    def no_cairosvg(name, *args, **kwargs):  # test the Pillow renderer even if cairosvg exists
        if name == "cairosvg":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_cairosvg)
    head = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'

    # No fill attribute: SVG paints black (the background is #111111, so it is a visible change).
    img = _rendered(head + b'<rect x="0" y="0" width="100" height="100"/></svg>')
    assert img.getpixel((50, 50)) == (0, 0, 0)
    img = _rendered(head + b'<rect x="0" y="0" width="100" height="100" fill="none"/></svg>')
    assert img.getpixel((50, 50)) == (17, 17, 17)

    # Unsupported (S) or malformed path data: no PNG with a different shape, keep the raw SVG.
    for d in (b"M 10 10 L 90 10 S 90 90 10 90 Z", b"M 10 10 L 90", b"M 10 10 Z 5 5"):
        svg = head + b'<path fill="#fff" d="' + d + b'"/></svg>'
        assert rasterize_svg_to_png(svg) is None
        assert prepare_image_bytes(svg, "image/svg+xml") == (svg, "image/svg+xml")

    # Inline styles count like attributes; anything the renderer cannot honour is refused.
    img = _rendered(head + b'<rect width="100" height="100" style="fill:none"/></svg>')
    assert img.getpixel((50, 50)) == (17, 17, 17)
    img = _rendered(head + b'<rect width="100" height="100" fill="#000" style="fill: #fff"/></svg>')
    assert img.getpixel((50, 50)) == (255, 255, 255)
    for svg in (
        head + b'<rect width="100" height="100" style="display:none"/></svg>',
        head + b'<style>rect { fill: none }</style><rect width="100" height="100"/></svg>',
        # Only rotate() is drawn: a translated (or scaled) shape would land elsewhere.
        head + b'<rect width="10" height="10" transform="translate(50 0)"/></svg>',
        head + b'<g transform="rotate(10 50 50) scale(2)"><rect width="10" height="10"/></g></svg>',
    ):
        assert rasterize_svg_to_png(svg) is None
        assert prepare_image_bytes(svg, "image/svg+xml") == (svg, "image/svg+xml")
    rotated = head + b'<rect width="10" height="10" fill="#fff" transform="rotate(90, 50 50)"/>'
    assert _rendered(rotated + b"</svg>").getpixel((95, 5)) == (255, 255, 255)

    # fill-rule evenodd (attribute or inline style): disjoint subpaths both stay filled, a nested
    # one is a hole that shows what is underneath (here a red backdrop), not the background.
    two = (
        b'<path fill="#fff" style="fill-rule:evenodd" '
        b'd="M10 10 H30 V30 H10 Z M70 70 H90 V90 H70 Z"/>'
    )
    img = _rendered(head + two + b"</svg>")
    assert img.getpixel((20, 20)) == img.getpixel((80, 80)) == (255, 255, 255)
    assert img.getpixel((50, 50)) == (17, 17, 17)
    backdrop = b'<rect width="100" height="100" fill="#f00"/>'
    ring = b'<path fill="#fff" fill-rule="evenodd" d="M10 10 H90 V90 H10 Z M30 30 H70 V70 H30 Z"/>'
    img = _rendered(head + backdrop + ring + b"</svg>")
    assert img.getpixel((20, 50)) == (255, 255, 255)
    assert img.getpixel((50, 50)) == (255, 0, 0)

    # A stroke width that overflows once scaled also keeps the passthrough.
    svg = head + b'<rect width="50" height="50" stroke="#fff" stroke-width="1e308"/></svg>'
    assert prepare_image_bytes(svg, "image/svg+xml") == (svg, "image/svg+xml")


def _disable_cairosvg(monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_cairosvg(name, *args, **kwargs):
        if name == "cairosvg":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_cairosvg)


def test_pillow_renderer_keeps_open_path_strokes_open(monkeypatch):
    pytest.importorskip("PIL")
    _disable_cairosvg(monkeypatch)
    head = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'

    # Open path: stroke draws the two segments without adding a closing diagonal (90,90)->(10,10).
    open_svg = head + b'<path fill="none" stroke="#fff" stroke-width="2" d="M10 10 L90 10 L90 90"/>'
    img = _rendered(open_svg + b"</svg>")
    assert img is not None
    assert img.getpixel((50, 10)) == (255, 255, 255)
    assert img.getpixel((90, 50)) == (255, 255, 255)
    assert img.getpixel((50, 50)) == (17, 17, 17)

    # Closed path (Z): the closing diagonal IS stroked.
    closed_svg = (
        head + b'<path fill="none" stroke="#fff" stroke-width="2" d="M10 10 L90 10 L90 90 Z"/>'
    )
    img = _rendered(closed_svg + b"</svg>")
    assert img is not None
    assert img.getpixel((50, 50)) == (255, 255, 255)

    # Open filled+stroked path: polygon fill closes implicitly, but the stroke stays open.
    filled_open = (
        head + b'<path fill="#00f" stroke="#fff" stroke-width="2" d="M10 10 L90 10 L90 90"/>'
    )
    img = _rendered(filled_open + b"</svg>")
    assert img is not None
    assert img.getpixel((70, 30)) == (0, 0, 255)
    assert img.getpixel((50, 10)) == (255, 255, 255)
    assert img.getpixel((50, 50)) != (255, 255, 255)


def test_pillow_renderer_rejects_stylesheet_inside_defs(monkeypatch):
    pytest.importorskip("PIL")
    _disable_cairosvg(monkeypatch)
    defs_style = (
        b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        b"<defs><style>rect { fill: none }</style></defs>"
        b'<rect width="100" height="100"/></svg>'
    )
    assert rasterize_svg_to_png(defs_style) is None
    assert prepare_image_bytes(defs_style, "image/svg+xml") == (defs_style, "image/svg+xml")


def test_pillow_renderer_handles_compound_nonzero_and_inherited_evenodd(monkeypatch):
    pytest.importorskip("PIL")
    _disable_cairosvg(monkeypatch)
    head = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'

    # Compound nonzero-filled path (opposite winding hole): refuse so raw SVG passes through.
    nonzero_hole = head + b'<path fill="#fff" d="M10 10 H90 V90 H10 Z M30 30 V70 H70 V30 Z"/></svg>'
    assert rasterize_svg_to_png(nonzero_hole) is None
    assert prepare_image_bytes(nonzero_hole, "image/svg+xml") == (nonzero_hole, "image/svg+xml")

    # Explicit fill-rule="nonzero" compound fill is also refused.
    explicit_nonzero = (
        head
        + b'<path fill="#fff" fill-rule="nonzero" '
        + b'd="M10 10 H90 V90 H10 Z M30 30 V70 H70 V30 Z"/></svg>'
    )
    assert rasterize_svg_to_png(explicit_nonzero) is None

    # Compound stroke-only path (fill="none") still renders cleanly.
    multi_stroke = (
        head
        + b'<path fill="none" stroke="#fff" stroke-width="2" '
        + b'd="M10 20 H90 M10 80 H90"/></svg>'
    )
    img = _rendered(multi_stroke)
    assert img is not None
    assert img.getpixel((50, 20)) == (255, 255, 255)
    assert img.getpixel((50, 80)) == (255, 255, 255)

    # Inherited fill-rule="evenodd" from parent <g> preserves 3-level bullseye parity.
    bullseye = (
        head
        + b'<g fill-rule="evenodd"><path fill="#fff" '
        + b'd="M5 5 H95 V95 H5 Z M20 20 H80 V80 H20 Z M35 35 H65 V65 H35 Z"/></g></svg>'
    )
    img = _rendered(bullseye)
    assert img is not None
    assert img.getpixel((10, 50)) == (255, 255, 255)
    assert img.getpixel((25, 50)) == (17, 17, 17)
    assert img.getpixel((50, 50)) == (255, 255, 255)

    # Unknown fill-rule value is refused so raw SVG passes through.
    bad_rule = head + b'<path fill="#fff" fill-rule="bogus" d="M10 10 H30 V30 H10 Z"/></svg>'
    assert rasterize_svg_to_png(bad_rule) is None


# -- Qwen2.5-VL pixel coordinate scaling (image_size + image_grid_thw) -----------------------


@pytest.mark.parametrize(
    ("raw", "image_size", "expected_x", "expected_y", "expected_reason"),
    [
        ('{"x": 400, "y": 250, "reasoning": "center"}', (800, 500), 0.5, 0.5, "center"),
        ('{"x": 400.5, "y": 250.0}', (800, 500), 400.5 / 800.0, 0.5, ""),
        ('{"point_2d": [200, 125], "label": "handle"}', (800, 500), 0.25, 0.25, "handle"),
        ("(0, 500)", (800, 500), 0.0, 1.0, ""),
        ("(800, 0)", (800, 500), 1.0, 0.0, ""),
        (
            '{"x": 0.42, "y": 0.61, "reasoning": "already normalized"}',
            (800, 500),
            0.42,
            0.61,
            "already normalized",
        ),
        ('{"x": 0.0, "y": 1.0}', (800, 500), 0.0, 1.0, ""),
        # Backwards compatibility when image_size is omitted: 0..1000 fallback stays intact.
        ('{"x": 420, "y": 610, "reasoning": "legacy 1000"}', None, 0.42, 0.61, "legacy 1000"),
    ],
)
def test_parse_grab_point_scales_pixel_coords_with_image_size(
    raw, image_size, expected_x, expected_y, expected_reason
):
    x, y, reasoning = parse_grab_point(raw, image_size=image_size)
    assert x == pytest.approx(expected_x)
    assert y == pytest.approx(expected_y)
    assert reasoning == expected_reason


@pytest.mark.parametrize(
    "bad_text",
    [
        '{"x": 400, "y": 600}',  # y > 500 (no silent clipping!)
        '{"x": 801, "y": 250}',  # x > 800
        '{"x": -1, "y": 250}',
        '{"x": 400, "y": -0.5}',
        "(900, 600)",
    ],
)
def test_parse_grab_point_rejects_out_of_bounds_pixels_without_clipping(bad_text):
    with pytest.raises(ValueError):
        parse_grab_point(bad_text, image_size=(800, 500))


@pytest.mark.parametrize(
    "bad_size",
    [
        (0, 500),
        (-1, 500),
        (800, 0),
        (800, -10),
        (float("nan"), 500),
        (800, float("inf")),
        (True, 500),
        (800, False),
        (800,),
        "800x500",
    ],
)
def test_parse_grab_point_rejects_invalid_image_size(bad_size):
    # Must raise even when the coordinates themselves are already normalized in [0, 1].
    with pytest.raises(ValueError, match="image_size"):
        parse_grab_point('{"x": 0.42, "y": 0.61}', image_size=bad_size)


def _install_fake_vlm_inference_modules(
    monkeypatch,
    *,
    image_size: tuple[int, int],
    decoded_text: str,
    image_grid_thw=None,
    patch_size=14,
    model_type: str = "",
):
    """Install lightweight fake torch/transformers/PIL modules for end-to-end backend tests."""

    class FakeTensor:
        def __init__(self, rows):
            self._rows = rows
            self.shape = (
                (len(rows), len(rows[0])) if rows and isinstance(rows[0], list) else (len(rows),)
            )

        def to(self, _device):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return self._rows

        def __getitem__(self, key):
            if isinstance(key, tuple) and len(key) == 2:
                row_slice, col_slice = key
                rows = (
                    self._rows[row_slice]
                    if isinstance(row_slice, slice)
                    else [self._rows[row_slice]]
                )
                return FakeTensor([r[col_slice] for r in rows])
            return self._rows[key]

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.float32 = "fp32"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.inference_mode = contextlib.nullcontext

    class FakeModel:
        config = types.SimpleNamespace(is_encoder_decoder=False, model_type=model_type)

        def to(self, _device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return iter([types.SimpleNamespace(device="cpu")])

        def generate(self, **kwargs):
            prompt_len = kwargs["input_ids"].shape[1]
            return FakeTensor([[0] * prompt_len + [1, 2, 3]])

    class FakeProcessor:
        chat_template = "{{ messages }}"

        def __init__(self):
            if patch_size is not None:
                self.image_processor = types.SimpleNamespace(patch_size=patch_size)

        def apply_chat_template(self, *_args, **_kwargs):
            return "<prompt>"

        def __call__(self, *_args, **_kwargs):
            out = {"input_ids": FakeTensor([[10, 11, 12]])}
            if image_grid_thw is not None:
                out["image_grid_thw"] = FakeTensor(image_grid_thw)
            return out

        def batch_decode(self, *_args, **_kwargs):
            return [decoded_text]

    class FakeImage:
        def __init__(self, width: int, height: int):
            self.width = width
            self.height = height

        def convert(self, _mode):
            return self

        def close(self):
            pass

    class FakeModelClass:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return FakeModel()

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            return FakeProcessor()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.__version__ = "4.56.2"
    fake_transformers.AutoProcessor = FakeAutoProcessor
    fake_transformers.AutoModelForImageTextToText = FakeModelClass
    fake_transformers.Qwen2_5_VLForConditionalGeneration = FakeModelClass

    fake_pil = types.ModuleType("PIL")
    fake_pil_image = types.ModuleType("PIL.Image")
    fake_pil_image.open = lambda _bio: FakeImage(*image_size)
    fake_pil.Image = fake_pil_image

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_pil_image)


def test_hf_and_qwen_backends_scale_native_pixel_outputs(monkeypatch):
    server_mod = load_script("vlm_server")

    # 1. HFAutoBackend with Qwen2.5-VL (no image_grid_thw) falls back to (image.width, height).
    _install_fake_vlm_inference_modules(
        monkeypatch,
        image_size=(800, 500),
        decoded_text='{"x": 400, "y": 250, "reasoning": "mug handle"}',
        image_grid_thw=None,
        model_type="qwen2_5_vl",
    )
    hf_qwen25 = server_mod.HFAutoBackend(model_name="Qwen/Qwen2.5-VL-7B-Instruct", device="cpu")
    x, y, reason = hf_qwen25.predict(b"fake-png", object_name="mug")
    assert (x, y, reason) == (pytest.approx(0.5), pytest.approx(0.5), "mug handle")

    # 1b. HFAutoBackend with generic / Qwen2-VL model preserves 0..1000 coordinate convention.
    _install_fake_vlm_inference_modules(
        monkeypatch,
        image_size=(800, 500),
        decoded_text='{"x": 500, "y": 250, "reasoning": "qwen2 1000-grid"}',
        image_grid_thw=[[1, 36, 58]],
        patch_size=14,
        model_type="qwen2_vl",
    )
    hf_qwen2 = server_mod.HFAutoBackend(model_name="Qwen/Qwen2-VL-7B-Instruct", device="cpu")
    x, y, reason = hf_qwen2.predict(b"fake-png", object_name="mug")
    assert (x, y, reason) == (pytest.approx(0.5), pytest.approx(0.25), "qwen2 1000-grid")

    # 2. Qwen2VLBackend uses image_grid_thw * patch_size when present:
    #    800x500 smart-resized to 812x504 -> grid_h=36, grid_w=58, patch_size=14.
    _install_fake_vlm_inference_modules(
        monkeypatch,
        image_size=(800, 500),
        decoded_text='{"x": 406, "y": 252, "reasoning": "smart resized center"}',
        image_grid_thw=[[1, 36, 58]],
        patch_size=14,
    )
    qwen_backend = server_mod.Qwen2VLBackend(model_name="Qwen/Qwen2.5-VL-3B-Instruct", device="cpu")
    x, y, reason = qwen_backend.predict(b"fake-png", object_name="mug")
    assert (x, y, reason) == (pytest.approx(0.5), pytest.approx(0.5), "smart resized center")

    # 3. Point near the smart-resized 812x504 edge (810, 502) succeeds cleanly instead of failing
    #    800x500 bounds.
    _install_fake_vlm_inference_modules(
        monkeypatch,
        image_size=(800, 500),
        decoded_text='{"x": 810, "y": 502}',
        image_grid_thw=[[1, 36, 58]],
        patch_size=14,
    )
    qwen_edge = server_mod.Qwen2VLBackend(model_name="Qwen/Qwen2.5-VL-3B-Instruct", device="cpu")
    x, y, _ = qwen_edge.predict(b"fake-png", object_name="mug")
    assert (x, y) == (pytest.approx(810.0 / 812.0), pytest.approx(502.0 / 504.0))

    # 4. Already-normalized [0, 1] output is preserved unchanged on Qwen2VLBackend.
    _install_fake_vlm_inference_modules(
        monkeypatch,
        image_size=(800, 500),
        decoded_text='{"x": 0.42, "y": 0.61, "reasoning": "normalized"}',
        image_grid_thw=[[1, 36, 58]],
        patch_size=14,
    )
    qwen_norm = server_mod.Qwen2VLBackend(model_name="Qwen/Qwen2.5-VL-3B-Instruct", device="cpu")
    x, y, reason = qwen_norm.predict(b"fake-png", object_name="mug")
    assert (x, y, reason) == (pytest.approx(0.42), pytest.approx(0.61), "normalized")

    # 5. Missing patch_size falls back cleanly to (image.width, image.height).
    _install_fake_vlm_inference_modules(
        monkeypatch,
        image_size=(800, 500),
        decoded_text='{"x": 400, "y": 250}',
        image_grid_thw=[[1, 36, 58]],
        patch_size=None,
    )
    qwen_fallback = server_mod.Qwen2VLBackend(
        model_name="Qwen/Qwen2.5-VL-3B-Instruct", device="cpu"
    )
    x, y, _ = qwen_fallback.predict(b"fake-png", object_name="mug")
    assert (x, y) == (pytest.approx(0.5), pytest.approx(0.5))

    # 6. Out-of-bounds pixel coordinate raises ValueError (maps to HTTP 502 in make_server).
    _install_fake_vlm_inference_modules(
        monkeypatch,
        image_size=(800, 500),
        decoded_text='{"x": 400, "y": 600}',
        image_grid_thw=None,
    )
    qwen_oob = server_mod.Qwen2VLBackend(model_name="Qwen/Qwen2.5-VL-3B-Instruct", device="cpu")
    with pytest.raises(ValueError, match="out of range"):
        qwen_oob.predict(b"fake-png", object_name="mug")


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://user:secret@127.0.0.1:8090",
        "http://user@127.0.0.1:8090",
        "http://127.0.0.1:0",
        "http://127.0.0.1:70000",
    ],
)
def test_client_rejects_embedded_credentials_and_invalid_ports(bad_url):
    with pytest.raises(ValueError):
        VLMGrabClient(url=bad_url)


def test_client_bypasses_ambient_proxy_for_loopback_tunnel(mock_vlm_server, monkeypatch):
    base_url, _ = mock_vlm_server
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:1")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)

    client = VLMGrabClient(url=base_url, timeout_s=3.0)
    health = client.health()
    assert health["ok"] is True
