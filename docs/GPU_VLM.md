# GPU VLM Grab-Point Service

Predicts a normalized 2D grasp/tap point `(x, y)` on any top-down object photo or rectified camera
frame using a Vision-Language Model (such as `Qwen/Qwen2.5-VL-3B-Instruct` or `7B-Instruct`)
running on the GCP NVIDIA L4 VM (`sim-l4`, 24 GB VRAM, Ubuntu 22.04, CUDA 12.9).

- **Server:** `scripts/vlm_server.py` — standard-library `ThreadingHTTPServer` (no FastAPI/uvicorn).
  Lazy-imports `torch`, `transformers`, and `PIL` only for GPU backends (`qwen2_vl`, `hf_auto`).
- **Client:** `src/benelux_hack/vlm_grab.py` — pure Python standard library, works on the laptop
  and in CI without GPU packages.
- **CLI test tool:** `scripts/vlm_predict.py` — one-command prediction and dry-run preview for
  `app/objects.json`.

## Coordinate Convention

All coordinates match [`app/API.md`](../app/API.md) and `app/objects.json`:

- `x` and `y` are normalized floats in `[0.0, 1.0]`.
- Origin `(0.0, 0.0)` is the **top-left** corner; `x` increases right, `y` increases down.
- `parse_grab_point()` also auto-converts Qwen2.5-VL's `0..1000` integer coordinates to `[0.0, 1.0]`
  and rejects non-finite or out-of-range values.

## 1. Setup on the GCP NVIDIA L4 VM (`sim-l4`)

SSH into `sim-l4` (Ubuntu 22.04, CUDA 12.9) and verify the GPU:

```bash
nvidia-smi
```

Create a **Python 3.12+** environment (required by `pyproject.toml`; on Ubuntu 22.04 install
`python3.12` or use `conda create -y -n vlm python=3.12`), install this package, and install the GPU
inference dependencies:

```bash
python3.12 -m venv .venv-vlm
source .venv-vlm/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install torch transformers accelerate pillow qwen-vl-utils
```

Start the server bound to loopback (`127.0.0.1:8090` by default — no firewall rules needed):

```bash
# Fast default (~7 GB VRAM in bf16):
python scripts/vlm_server.py --backend qwen2_vl --model Qwen/Qwen2.5-VL-3B-Instruct

# Higher accuracy (~16 GB VRAM in bf16, fits comfortably on the 24 GB L4):
python scripts/vlm_server.py --backend qwen2_vl --model Qwen/Qwen2.5-VL-7B-Instruct
```

To try another instruction-tuned Hugging Face vision-language model (the processor must define a
`chat_template`; template-free models such as BLIP-2 are rejected at startup):

```bash
python scripts/vlm_server.py --backend hf_auto --model <org/model-name>
```

> **Note:** GPU backends decode images with Pillow and require raster formats (`.jpg`, `.png`,
> `.webp`). The client (`VLMGrabClient.predict_file`, `run_tap_bench.py --vlm`) rasterises `.svg`
> pictures such as `app/static/images/*.svg` to an 800 x 500 PNG first, with `cairosvg` if it is
> installed, else a small built-in Pillow renderer (basic shapes and paths). Neither comes with
> the editable install, so on the **laptop** run `python -m pip install pillow` before sending SVGs
> to a GPU backend. Without either (or for an SVG the renderer cannot draw faithfully) the raw SVG
> is sent, which only `--backend mock` accepts; raster pictures need nothing extra.

## 2. Secure SSH Tunnel from the Laptop

Forward local port `8090` to the VM's loopback port `8090` so the inference endpoint never needs a
public firewall port:

```bash
# Via gcloud:
gcloud compute ssh sim-l4 --zone <ZONE> --project <PROJECT_ID> -- -N -L 8090:127.0.0.1:8090

# Or via plain OpenSSH:
ssh -N -L 8090:127.0.0.1:8090 <USER>@<VM_HOST>
```

Verify the tunnel from your laptop:

```bash
curl http://127.0.0.1:8090/health
```

Then run a live prediction in one command:

```bash
python scripts/vlm_predict.py --image path/to/mug.jpg --object mug --append-objects
```

`--append-objects` prints a dry-run preview formatted for `app/objects.json` without modifying any
files. Pass `--json` to emit raw JSON for scripting.

## 3. Local Testing Without a GPU (`--backend mock`)

Run the deterministic zero-GPU mock backend locally (pure standard library):

```bash
# Terminal 1:
python scripts/vlm_server.py --backend mock

# Terminal 2:
python scripts/vlm_predict.py --image app/static/images/mug.svg --object mug --append-objects
```

The mock backend hashes the image bytes and object name to produce a deterministic point inside
`[0.2, 0.8]` for CI, local integration tests, and offline demos.

## 4. Live in the Tap Bench (`run_tap_bench.py --vlm`)

With the tunnel (or a local mock server) up, the bench aims every trial at the VLM's grab point:

```bash
python scripts/run_tap_bench.py --tapper sim --vlm --trials 12 --bump-at 6
python scripts/run_tap_bench.py --tapper dobot --vlm --vlm-timeout 5 --tap-retries 1 --yes
```

Each object is queried once and cached (`--vlm-no-cache` queries every trial); the point is turned
by the trial's angle like the app's own target. A timeout or any other VLM error falls back to the
`app/objects.json` target for that trial, so a dropped tunnel never stops a demo. Flags and details:
[docs/TAP_BENCH.md](TAP_BENCH.md), "Run against the tablet app".

## Configuration

Settings come from environment variables or your local gitignored `.env` file (read via
`benelux_hack.config`):

- `VLM_URL` — full base URL for `VLMGrabClient` and `scripts/vlm_predict.py` (overrides `VLM_PORT`).
- `VLM_PORT` — port used when `VLM_URL` is unset and as the default for `scripts/vlm_server.py`
  (default: `8090`).

Both client and server default to `127.0.0.1` instead of `localhost` to avoid Windows IPv6 loopback
lookup delays (~2 s per request).

## HTTP API & Python Client

- `GET /health` → `{"ok": true, "backend": "...", "model": "...", "device": "...", "cuda_available": true}`
- `POST /predict` (max body 10 MB, max 16 MP decoded image on GPU backends, bounded concurrent
  requests via `--max-in-flight` returning HTTP 503 when saturated, per-request socket timeout via
  `--request-timeout`) → request `{"image_b64": "...", "mime": "image/jpeg", "object": "mug", "prompt": null}` →
  response `{"ok": true, "x": 0.42, "y": 0.61, "label": "mug", "reasoning": "...", "latency_ms": 185.4, "model": "..."}`

From Python (in a Python 3.12+ environment after installing this repo with `python -m pip install -e .`
from the repo root):

```python
from benelux_hack.vlm_grab import VLMGrabClient

client = VLMGrabClient()  # uses VLM_URL or http://127.0.0.1:8090
pred = client.predict_file("mug.jpg", object_name="mug")
print(pred.x, pred.y, pred.reasoning)
```
