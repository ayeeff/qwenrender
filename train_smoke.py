"""1-step LoRA training smoke test for the 3 Qwen image models on the isometric omni_v04 pairs.

Qwen-Image-2.1          -> diffusers train_dreambooth_lora_qwenimage21_img2img.py (official img2img/edit LoRA trainer)
Qwen-Image-Edit        -> DiffSynth-Studio train.py (official Qwen-Image-Edit LoRA config)
Qwen-Image-Edit-2511   -> DiffSynth-Studio train.py + --zero_cond_t

Each job: trains a rank-16 LoRA for a couple of optimizer steps at 512px on 2 pairs (000_a, 000_d -> 000),
saves it to the Modal volume "qwen-lora-out", then A/B tests base vs base+LoRA on omni 000_a (same prompt, seed 42)
and reports pixel MAE between the two outputs.

Run from D:/github/qwen_lora_ab:
    python -m modal run train_smoke.py --steps 2 --resolution 512
"""

import csv
import io
import json
import sys
import time
from pathlib import Path

import modal

APP_NAME = "qwen-isometric-train-smoke"
GPU = "H100"
CACHE = "/cache"
HF_HOME = f"{CACHE}/huggingface"
DIFFSYNTH_MODELS = f"{CACHE}/diffsynth_models"
PROMPT = (
    "Fill in the outlined section with the missing pixels corresponding to the "
    "<isometric nyc pixel art> style, removing the border and exactly following "
    "the shape/style/structure of the surrounding image (if present)."
)

HERE = Path(__file__).parent
DATA = HERE / "data"
VENDOR = HERE / "vendor"

cache_vol = modal.Volume.from_name("qwen-image-hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("qwen-lora-out", create_if_missing=True)

app = modal.App(APP_NAME)

_BASE_ENV = {
    "HF_HOME": HF_HOME,
    "HF_HUB_CACHE": f"{HF_HOME}/hub",
    "HF_XET_HIGH_PERFORMANCE": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

hf_image = (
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
    .env(_BASE_ENV)
)

image_21 = (
    hf_image.uv_pip_install("datasets", "peft", "tensorboard", "sentencepiece")
    .add_local_file(str(VENDOR / "train_dreambooth_lora_qwenimage21_img2img.py"), "/root/train_21.py")
    .add_local_dir(str(DATA), "/data")
)

image_ds = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch>=2.4.0",
        "torchvision",
        "transformers>=5.17",
        "git+https://github.com/modelscope/DiffSynth-Studio.git",
        "git+https://github.com/huggingface/diffusers",
        "accelerate",
        "pillow",
        "huggingface_hub",
        "tensorboard",
    )
    .env({**_BASE_ENV, "DIFFSYNTH_DOWNLOAD_SOURCE": "HuggingFace", "DIFFSYNTH_MODEL_BASE_PATH": DIFFSYNTH_MODELS})
    .add_local_file(str(VENDOR / "diffsynth_train.py"), "/root/train_ds.py")
    .add_local_dir(str(DATA), "/data")
)


def _png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _pixel_mae(a, b):
    import numpy as np

    return round(float(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).mean()), 3)


# --------------------------------------------------------------------------
# Qwen-Image-2.1: diffusers img2img LoRA trainer
# --------------------------------------------------------------------------
@app.function(image=image_21, gpu=GPU, volumes={CACHE: cache_vol, "/out": out_vol}, timeout=3000, scaledown_window=60)
def smoke_train_21(steps: int = 2, resolution: int = 512, rank: int = 16) -> dict:
    import subprocess

    import torch
    from PIL import Image

    t_start = time.time()
    out_dir = Path("/out/qwen-image-2.1-smoke")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) dataset parquet: image = target, cond_image = omni input (to edit), prompt
    from datasets import Dataset, Features
    from datasets import Image as HFImage
    from datasets import Value

    ds_dir = Path("/tmp/ds21")
    ds_dir.mkdir(parents=True, exist_ok=True)
    target = Image.open("/data/generations_v04/000.png").convert("RGB")
    conds = [Image.open(f"/data/omni_v04/{ex}.png").convert("RGB") for ex in ("000_a", "000_d")]
    features = Features({"image": HFImage(), "cond_image": HFImage(), "prompt": Value("string")})
    dataset = Dataset.from_dict(
        {"image": [target, target], "cond_image": conds, "prompt": [PROMPT, PROMPT]}, features=features
    )
    dataset.to_parquet(str(ds_dir / "train.parquet"))
    print("[train21] dataset rows:", len(dataset), flush=True)

    cmd = [
        sys.executable, "/root/train_21.py",
        "--pretrained_model_name_or_path", "Qwen/Qwen-Image-2.1",
        "--dataset_name", str(ds_dir),
        "--image_column", "image", "--cond_image_column", "cond_image", "--caption_column", "prompt",
        "--instance_prompt", PROMPT,
        "--output_dir", str(out_dir),
        "--resolution", str(resolution),
        "--rank", str(rank), "--lora_alpha", str(rank),
        "--max_train_steps", str(steps),
        "--train_batch_size", "1",
        "--gradient_accumulation_steps", "1",
        "--gradient_checkpointing",
        "--offload",
        "--optimizer", "AdamW",
        "--learning_rate", "1e-4",
        "--lr_scheduler", "constant", "--lr_warmup_steps", "0",
        "--mixed_precision", "bf16",
        "--seed", "42",
        "--repeats", "1",
        "--allow_tf32",
        "--dataloader_num_workers", "0",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd="/root", capture_output=True, text=True)
    train_s = time.time() - t0
    log = (proc.stdout or "") + "\n[stderr]\n" + (proc.stderr or "")
    result = {
        "returncode": proc.returncode,
        "train_s": round(train_s, 1),
        "steps": steps, "resolution": resolution, "rank": rank,
        "log_tail": log[-2500:],
    }
    if proc.returncode != 0:
        result["stage"] = "train_failed"
        return result

    result["output_files"] = sorted(
        f"{p.relative_to(out_dir)} ({p.stat().st_size // 1024} KiB)" for p in out_dir.rglob("*") if p.is_file()
    )
    try:
        out_vol.commit()
    except Exception as exc:  # noqa: BLE001
        result["out_commit_error"] = str(exc)[:200]

    # 2) A/B: base vs base + LoRA on omni 000_a
    from diffusers import QwenImage21Pipeline

    t0 = time.time()
    pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    pipe.to("cuda")
    result["pipe_load_s"] = round(time.time() - t0, 1)

    src = Image.open("/data/omni_v04/000_a.png").convert("RGB")
    torch.cuda.reset_peak_memory_stats()

    def gen():
        out = pipe(
            prompt=PROMPT, image=src, num_inference_steps=40,
            generator=torch.Generator("cuda").manual_seed(42),
        )
        return out.images[0]

    t0 = time.time()
    base_img = gen()
    result["base_s"] = round(time.time() - t0, 1)

    try:
        pipe.load_lora_weights(str(out_dir), adapter_name="isometric")
        pipe.set_adapters(["isometric"], adapter_weights=[1.0])
        result["load_lora_error"] = None
    except Exception as exc:  # noqa: BLE001
        result["load_lora_error"] = f"{type(exc).__name__}: {exc}"[:600]

    result["active_adapters"] = [str(a) for a in (pipe.get_active_adapters() or [])]
    result["base_png"] = _png(base_img)
    if result["load_lora_error"] is None:
        t0 = time.time()
        lora_img = gen()
        result["lora_s"] = round(time.time() - t0, 1)
        result["mae_base_vs_lora"] = _pixel_mae(base_img, lora_img)
        result["lora_png"] = _png(lora_img)

    result["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    result["total_s"] = round(time.time() - t_start, 1)
    result["stage"] = "done"
    return result


# --------------------------------------------------------------------------
# Qwen-Image-Edit / Edit-2511: DiffSynth-Studio LoRA trainer
# --------------------------------------------------------------------------
DS_SPECS = {
    "qwen-image-edit": {
        "model_id": "Qwen/Qwen-Image-Edit",
        "paths": (
            "Qwen/Qwen-Image-Edit:transformer/diffusion_pytorch_model*.safetensors,"
            "Qwen/Qwen-Image:text_encoder/model*.safetensors,"
            "Qwen/Qwen-Image:vae/diffusion_pytorch_model.safetensors"
        ),
        "zero_cond_t": False,
    },
    "qwen-image-edit-2511": {
        "model_id": "Qwen/Qwen-Image-Edit-2511",
        "paths": (
            "Qwen/Qwen-Image-Edit-2511:transformer/diffusion_pytorch_model*.safetensors,"
            "Qwen/Qwen-Image:text_encoder/model*.safetensors,"
            "Qwen/Qwen-Image:vae/diffusion_pytorch_model.safetensors"
        ),
        "zero_cond_t": True,
    },
}


def _convert_diffsynth_sd(sd):
    """DiffSynth DiT-LoRA keys -> diffusers PEFT-style keys for QwenImageTransformer2DModel."""
    out = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("pipe."):
            nk = nk[len("pipe."):]
        if nk.startswith("dit."):
            nk = nk[len("dit."):]
        nk = nk.replace(".default.weight", ".weight").replace(".default.", ".")
        if nk.startswith("blocks."):
            nk = "transformer_blocks." + nk[len("blocks."):]
        out["transformer." + nk] = v
    return out


@app.function(image=image_ds, gpu=GPU, volumes={CACHE: cache_vol, "/out": out_vol}, timeout=3600, scaledown_window=60)
def smoke_train_diffsynth(model_key: str = "qwen-image-edit", rank: int = 16) -> dict:
    import subprocess

    import torch
    from PIL import Image

    spec = DS_SPECS[model_key]
    t_start = time.time()
    out_dir = Path("/out") / f"{model_key}-smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path("/tmp/ds_work")
    work.mkdir(parents=True, exist_ok=True)

    # metadata: image = target (ground truth), edit_image = omni input (the image to edit), prompt
    if spec["zero_cond_t"]:
        meta = [
            {"image": "generations_v04/000.png", "edit_image": [f"omni_v04/{ex}.png"], "prompt": PROMPT}
            for ex in ("000_a", "000_d")
        ]
        meta_path = work / "metadata.json"
        meta_path.write_text(json.dumps(meta))
    else:
        meta_path = work / "metadata.csv"
        with meta_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["image", "edit_image", "prompt"])
            for ex in ("000_a", "000_d"):
                writer.writerow(["generations_v04/000.png", f"omni_v04/{ex}.png", PROMPT])

    lora_targets = (
        "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj,to_out.0,to_add_out,"
        "img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1"
    )
    cmd = [
        sys.executable, "/root/train_ds.py",
        "--dataset_base_path", "/data",
        "--dataset_metadata_path", str(meta_path),
        "--data_file_keys", "image,edit_image",
        "--extra_inputs", "edit_image",
        "--max_pixels", "262144",
        "--dataset_repeat", "1",
        "--model_id_with_origin_paths", spec["paths"],
        "--learning_rate", "1e-4",
        "--num_epochs", "1",
        "--remove_prefix_in_ckpt", "pipe.dit.",
        "--output_path", str(out_dir),
        "--lora_base_model", "dit",
        "--lora_target_modules", lora_targets,
        "--lora_rank", str(rank),
        "--use_gradient_checkpointing",
        "--dataset_num_workers", "0",
        "--find_unused_parameters",
    ]
    if spec["zero_cond_t"]:
        cmd.append("--zero_cond_t")

    print("[train-ds] " + model_key + " cmd: " + " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(work), capture_output=True, text=True)
    train_s = time.time() - t0
    log = (proc.stdout or "") + "\n[stderr]\n" + (proc.stderr or "")
    result = {
        "returncode": proc.returncode,
        "train_s": round(train_s, 1),
        "rank": rank,
        "log_tail": log[-3000:],
    }
    if proc.returncode != 0:
        result["stage"] = "train_failed"
        return result

    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    result["output_files"] = [f"{p.relative_to(out_dir)} ({p.stat().st_size // 1024} KiB)" for p in files]

    # inspect checkpoint keys
    ckpt = next((p for p in files if p.suffix == ".safetensors"), None)
    if ckpt is None:
        result["stage"] = "no_checkpoint"
        return result
    from safetensors.torch import load_file

    sd = load_file(str(ckpt))
    result["ckpt"] = str(ckpt)
    result["n_keys"] = len(sd)
    result["sample_keys"] = list(sd.keys())[:8]
    converted = _convert_diffsynth_sd(sd)
    result["sample_converted_keys"] = list(converted.keys())[:8]
    for vol, label in ((out_vol, "out"), (cache_vol, "cache")):
        try:
            vol.commit()
        except Exception as exc:  # noqa: BLE001
            result[f"{label}_commit_error"] = str(exc)[:200]

    # A/B: base vs base + LoRA with the diffusers pipeline
    try:
        src = Image.open("/data/omni_v04/000_a.png").convert("RGB")
        if spec["zero_cond_t"]:
            from diffusers import QwenImageEditPlusPipeline as PipeCls
        else:
            from diffusers import QwenImageEditPipeline as PipeCls

        t0 = time.time()
        pipe = PipeCls.from_pretrained(spec["model_id"], torch_dtype=torch.bfloat16)
        pipe.set_progress_bar_config(disable=True)
        pipe.to("cuda")
        result["pipe_load_s"] = round(time.time() - t0, 1)
        torch.cuda.reset_peak_memory_stats()

        def gen():
            torch.manual_seed(42)
            if spec["zero_cond_t"]:
                out = pipe(image=[src], prompt=PROMPT, negative_prompt=" ", true_cfg_scale=4.0,
                           guidance_scale=1.0, num_inference_steps=40)
            else:
                out = pipe(image=src, prompt=PROMPT, negative_prompt=" ", true_cfg_scale=4.0, num_inference_steps=50)
            return out.images[0]

        t0 = time.time()
        base_img = gen()
        result["base_s"] = round(time.time() - t0, 1)
        result["base_png"] = _png(base_img)

        try:
            pipe.load_lora_weights(converted, adapter_name="isometric")
            pipe.set_adapters(["isometric"], adapter_weights=[1.0])
            result["load_lora_error"] = None
        except Exception as exc:  # noqa: BLE001
            result["load_lora_error"] = f"{type(exc).__name__}: {exc}"[:600]

        result["active_adapters"] = [str(a) for a in (pipe.get_active_adapters() or [])]
        if result["load_lora_error"] is None:
            t0 = time.time()
            lora_img = gen()
            result["lora_s"] = round(time.time() - t0, 1)
            result["mae_base_vs_lora"] = _pixel_mae(base_img, lora_img)
            result["lora_png"] = _png(lora_img)

        result["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    except Exception as exc:  # noqa: BLE001
        import traceback

        result["eval_error"] = f"{type(exc).__name__}: {exc}"[:600]
        result["eval_trace"] = traceback.format_exc()[-1200:]
    result["total_s"] = round(time.time() - t_start, 1)
    result["stage"] = "done"
    return result


@app.local_entrypoint()
def main(steps: int = 2, resolution: int = 512, rank: int = 16, only: str = ""):
    here = Path(__file__).resolve().parent
    results_dir = here / "train_smoke_results"
    results_dir.mkdir(exist_ok=True)
    summary = {}

    jobs = [
        ("qwen-image-2.1", lambda: smoke_train_21.remote(steps=steps, resolution=resolution, rank=rank)),
        ("qwen-image-edit", lambda: smoke_train_diffsynth.remote(model_key="qwen-image-edit", rank=rank)),
        ("qwen-image-edit-2511", lambda: smoke_train_diffsynth.remote(model_key="qwen-image-edit-2511", rank=rank)),
    ]
    for name, call in jobs:
        if only and only != name:
            continue
        print(f"[train-smoke] ==== {name} ====", flush=True)
        try:
            res = call()
        except Exception as exc:  # noqa: BLE001
            res = {"error": f"{type(exc).__name__}: {exc}"[:900]}
        for key in ("base_png", "lora_png"):
            if key in res:
                (results_dir / f"{name}__{key.replace('_png', '')}.png").write_bytes(res.pop(key))
        summary[name] = res
        brief = {k: v for k, v in res.items() if k not in ("log_tail",)}
        print(f"[train-smoke] {name}: " + json.dumps(brief)[:1200], flush=True)

    out = results_dir / ("summary.json" if not only else f"summary_{only}.json")
    out.write_text(json.dumps(summary, indent=2))
    print(f"[train-smoke] wrote {out}", flush=True)
