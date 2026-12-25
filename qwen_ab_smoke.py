"""Zero-shot A/B smoke test: Qwen-Image-2.1 vs Qwen-Image-Edit vs Qwen-Image-Edit-2511 on the isometric omni-infill task.

Run (from D:/github/qwen_lora_ab):
    python -m modal run qwen_ab_smoke.py --seed 42

Each model runs on its own H100 container, using the official recommended sampling settings,
on the same two omni_v04 inputs (000_a = right half masked, 000_d = bottom half masked), same prompt, seed 42.
Writes results/<model>/<example>.png, results/summary.json and results/ab_grid.png.
"""

import io
import json
import time
from pathlib import Path

import modal

APP_NAME = "qwen-isometric-ab"
GPU = "H100"
HF_HOME = "/cache/huggingface"
PROMPT = (
    "Fill in the outlined section with the missing pixels corresponding to the "
    "<isometric nyc pixel art> style, removing the border and exactly following "
    "the shape/style/structure of the surrounding image (if present)."
)
EXAMPLES = ["000_a", "000_d"]
TARGET_NAME = "000"

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch>=2.4.0",
        "torchvision",
        "transformers>=5.17",
        "git+https://github.com/huggingface/diffusers",
        "accelerate",
        "pillow",
        "huggingface_hub",
    )
    .env(
        {
            "HF_HOME": HF_HOME,
            "HF_HUB_CACHE": f"{HF_HOME}/hub",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)

hf_cache = modal.Volume.from_name("qwen-image-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME)


def _from_pretrained(cls, repo, torch):
    try:
        return cls.from_pretrained(repo, dtype=torch.bfloat16)
    except TypeError:
        return cls.from_pretrained(repo, torch_dtype=torch.bfloat16)


def _to_png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


@app.cls(image=gpu_image, gpu=GPU, volumes={HF_HOME: hf_cache}, timeout=2400, scaledown_window=120)
class Model21:
    @modal.enter()
    def load(self):
        import torch
        from diffusers import QwenImage21Pipeline

        t0 = time.time()
        print("[ab] loading Qwen/Qwen-Image-2.1 ...")
        self.pipe = _from_pretrained(QwenImage21Pipeline, "Qwen/Qwen-Image-2.1", torch)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.to("cuda")
        self.torch = torch
        self.load_s = time.time() - t0
        print(f"[ab] Qwen-Image-2.1 loaded in {self.load_s:.1f}s")
        try:
            hf_cache.commit()
        except Exception as exc:  # noqa: BLE001
            print("[ab] volume commit skipped:", exc)

    @modal.method()
    def run(self, image_png: bytes, prompt: str, seed: int = 42) -> dict:
        from PIL import Image

        torch = self.torch
        image = Image.open(io.BytesIO(image_png)).convert("RGB")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        output = self.pipe(
            prompt=prompt,
            image=image,
            generator=torch.Generator("cuda").manual_seed(seed),
            num_inference_steps=40,
        )
        infer_s = time.time() - t0
        result = output.images[0]
        return {
            "png": _to_png(result),
            "load_s": self.load_s,
            "infer_s": infer_s,
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
            "size": list(result.size),
        }


@app.cls(image=gpu_image, gpu=GPU, volumes={HF_HOME: hf_cache}, timeout=2400, scaledown_window=120)
class ModelEdit:
    @modal.enter()
    def load(self):
        import torch
        from diffusers import QwenImageEditPipeline

        t0 = time.time()
        print("[ab] loading Qwen/Qwen-Image-Edit ...")
        self.pipe = _from_pretrained(QwenImageEditPipeline, "Qwen/Qwen-Image-Edit", torch)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.to("cuda")
        self.torch = torch
        self.load_s = time.time() - t0
        print(f"[ab] Qwen-Image-Edit loaded in {self.load_s:.1f}s")
        try:
            hf_cache.commit()
        except Exception as exc:  # noqa: BLE001
            print("[ab] volume commit skipped:", exc)

    @modal.method()
    def run(self, image_png: bytes, prompt: str, seed: int = 42) -> dict:
        from PIL import Image

        torch = self.torch
        image = Image.open(io.BytesIO(image_png)).convert("RGB")
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        output = self.pipe(
            image=image,
            prompt=prompt,
            negative_prompt=" ",
            true_cfg_scale=4.0,
            num_inference_steps=50,
        )
        infer_s = time.time() - t0
        result = output.images[0]
        return {
            "png": _to_png(result),
            "load_s": self.load_s,
            "infer_s": infer_s,
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
            "size": list(result.size),
        }


@app.cls(image=gpu_image, gpu=GPU, volumes={HF_HOME: hf_cache}, timeout=2400, scaledown_window=120)
class ModelEdit2511:
    @modal.enter()
    def load(self):
        import torch
        from diffusers import QwenImageEditPlusPipeline

        t0 = time.time()
        print("[ab] loading Qwen/Qwen-Image-Edit-2511 ...")
        self.pipe = _from_pretrained(QwenImageEditPlusPipeline, "Qwen/Qwen-Image-Edit-2511", torch)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.to("cuda")
        self.torch = torch
        self.load_s = time.time() - t0
        print(f"[ab] Qwen-Image-Edit-2511 loaded in {self.load_s:.1f}s")
        try:
            hf_cache.commit()
        except Exception as exc:  # noqa: BLE001
            print("[ab] volume commit skipped:", exc)

    @modal.method()
    def run(self, image_png: bytes, prompt: str, seed: int = 42) -> dict:
        from PIL import Image

        torch = self.torch
        image = Image.open(io.BytesIO(image_png)).convert("RGB")
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        output = self.pipe(
            image=[image],
            prompt=prompt,
            negative_prompt=" ",
            true_cfg_scale=4.0,
            guidance_scale=1.0,
            num_inference_steps=40,
        )
        infer_s = time.time() - t0
        result = output.images[0]
        return {
            "png": _to_png(result),
            "load_s": self.load_s,
            "infer_s": infer_s,
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
            "size": list(result.size),
        }


MODELS = [
    ("qwen-image-2.1", Model21),
    ("qwen-image-edit", ModelEdit),
    ("qwen-image-edit-2511", ModelEdit2511),
]


def _red_fraction(arr) -> float:
    """Fraction of pixels that look like the pure-red outline."""
    import numpy as np

    return float(((arr[..., 0] > 170) & (arr[..., 1] < 90) & (arr[..., 2] < 90)).mean())


@app.local_entrypoint()
def main(seed: int = 42, only: str = ""):
    import numpy as np
    from PIL import Image, ImageDraw

    here = Path(__file__).resolve().parent
    data = here / "data"
    results_dir = here / "results"
    results_dir.mkdir(exist_ok=True)

    target_img = Image.open(data / "generations_v04" / f"{TARGET_NAME}.png").convert("RGB")
    target_arr = np.asarray(target_img, dtype=np.float32)

    summary = {}
    grid = {ex: [] for ex in EXAMPLES}

    for ex in EXAMPLES:
        in_png = (data / "omni_v04" / f"{ex}.png").read_bytes()
        in_img = Image.open(io.BytesIO(in_png)).convert("RGB")
        grid[ex] = [in_img, target_img]

    for name, cls in MODELS:
        if only and only not in name:
            continue
        service = cls()
        summary[name] = {}
        for ex in EXAMPLES:
            in_png = (data / "omni_v04" / f"{ex}.png").read_bytes()
            print(f"[ab] {name} <- {ex} ...")
            try:
                res = service.run.remote(in_png, PROMPT, seed)
            except Exception as exc:  # noqa: BLE001
                print(f"[ab] {name}/{ex} FAILED: {type(exc).__name__}: {exc}")
                summary[name][ex] = {"error": f"{type(exc).__name__}: {exc}"[:500]}
                grid[ex].append(None)
                continue
            out_img = Image.open(io.BytesIO(res["png"])).convert("RGB")
            out_path = results_dir / name / f"{ex}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(res["png"])
            out_arr = np.asarray(out_img, dtype=np.float32)
            in_arr = np.asarray(Image.open(io.BytesIO(in_png)).convert("RGB"), dtype=np.float32)
            metrics = {
                "load_s": round(res["load_s"], 1),
                "infer_s": round(res["infer_s"], 1),
                "peak_gb": round(res["peak_gb"], 1),
                "size": res["size"],
                "mae_to_target": round(float(np.abs(out_arr - target_arr).mean()), 2),
                "red_frac_out": round(_red_fraction(out_arr), 5),
                "red_frac_in": round(_red_fraction(in_arr), 5),
            }
            summary[name][ex] = metrics
            grid[ex].append(out_img)
            print(f"[ab] {name}/{ex}: {metrics}")

    # comparison grid: rows = examples, cols = input | target | model...
    tile, label_h = 512, 26
    cols = 2 + len([m for m in MODELS if not only or only in m[0]])
    rows = len(EXAMPLES)
    sheet = Image.new("RGB", (tile * cols, (tile + label_h) * rows), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    col_names = ["input (omni)", "target", *[name for name, _ in MODELS if not only or only in name]]
    for r, ex in enumerate(EXAMPLES):
        y = r * (tile + label_h)
        for c, label in enumerate(col_names):
            x = c * tile
            draw.text((x + 6, y + 6), f"{ex} | {label}", fill=(240, 240, 240))
            img = grid[ex][c] if c < len(grid[ex]) else None
            if img is not None:
                sheet.paste(img.resize((tile, tile), Image.LANCZOS), (x, y + label_h))
            else:
                draw.text((x + 6, y + label_h + 6), "FAILED", fill=(255, 80, 80))
    grid_path = results_dir / ("ab_grid.png" if not only else f"ab_grid_{only}.png")
    sheet.save(grid_path)
    (results_dir / ("summary.json" if not only else f"summary_{only}.json")).write_text(json.dumps(summary, indent=2))
    print(f"[ab] wrote {grid_path}")
    print(json.dumps(summary, indent=2))
