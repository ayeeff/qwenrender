"""Full Qwen-Image-2.1 LoRA fine-tune on the isometric omni_v04 infill dataset (290 pairs).

Data: fetched once from the public GitHub mirror https://github.com/ayeeff/modal (sparse clone of omni_v04/ 290 PNGs,
generations_v04/ 59 targets and omni_v04.csv) into the Modal volume "qwen-lora-out" at /out/datasets/isometric-nyc.
Trainer: official diffusers train_dreambooth_lora_qwenimage21_img2img.py (vendored, mounted at /root/train_21.py).
Outputs: LoRA + checkpoints + eval PNGs on volume "qwen-lora-out" at /out/<run_name>/, results pulled locally
to D:/github/qwen_lora_ab/full_train_results/.

Examples:
    python -m modal run train_full.py                                   # full run, defaults below
    python -m modal run train_full.py --steps 4 --skip-eval             # timing pilot
    python -m modal run train_full.py --train false                     # re-evaluate existing checkpoints only
"""

import csv
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "qwen-isometric-train-full"
GPU = "H100"
CACHE = "/cache"
HF_HOME = "/cache/huggingface"
OUT = "/out"
RAW_DATA_DIR = f"{OUT}/datasets/isometric-nyc"
REPO_URL = "https://github.com/ayeeff/modal.git"
MODEL = "Qwen/Qwen-Image-2.1"
PROMPT = (
    "Fill in the outlined section with the missing pixels corresponding to the "
    "<isometric nyc pixel art> style, removing the border and exactly following "
    "the shape/style/structure of the surrounding image (if present)."
)
DATASET_NAME = "omni_v04"
DATASET_DIR = f"{OUT}/datasets/{DATASET_NAME}"  # cached parquet on the out volume
EVAL_INDICES_N = 6  # evenly spaced CSV rows for the eval grid

HERE = Path(__file__).parent
VENDOR = HERE / "vendor"

cache_vol = modal.Volume.from_name("qwen-image-hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("qwen-lora-out", create_if_missing=True)

app = modal.App(APP_NAME)

image = (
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
        "datasets",
        "peft",
        "tensorboard",
        "sentencepiece",
    )
    .env(
        {
            "HF_HOME": HF_HOME,
            "HF_HUB_CACHE": f"{HF_HOME}/hub",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_file(str(VENDOR / "train_dreambooth_lora_qwenimage21_img2img.py"), "/root/train_21.py")
)


def _ensure_raw_data() -> Path:
    """Fetch omni_v04 + generations_v04 + omni_v04.csv from the public GitHub mirror into the out volume."""
    root = Path(RAW_DATA_DIR)

    def _ok() -> bool:
        return (
            (root / "omni_v04.csv").is_file()
            and sum(1 for _ in (root / "omni_v04").glob("*.png")) >= 290
            and sum(1 for _ in (root / "generations_v04").glob("*.png")) >= 59
        )

    if _ok():
        n_o = sum(1 for _ in (root / "omni_v04").glob("*.png"))
        n_g = sum(1 for _ in (root / "generations_v04").glob("*.png"))
        print(f"[full] raw data cached: omni={n_o} targets={n_g}", flush=True)
        return root

    t0 = time.time()
    root.parent.mkdir(parents=True, exist_ok=True)
    ok = False
    for attempt, args in enumerate(
        (
            ["--depth", "1", "--filter=blob:none", "--sparse"],
            ["--depth", "1"],
        ),
        1,
    ):
        if root.exists():
            shutil.rmtree(root)
        print(f"[full] cloning {REPO_URL} (attempt {attempt}) ...", flush=True)
        p = subprocess.run(["git", "clone", *args, REPO_URL, str(root)], capture_output=True, text=True)
        if p.returncode != 0:
            print(f"[full] clone attempt {attempt} failed: {p.stderr[-400:]}", flush=True)
            continue
        if "--sparse" in args:
            sp = subprocess.run(
                ["git", "-C", str(root), "sparse-checkout", "set", "omni_v04", "generations_v04", "omni_v04.csv"],
                capture_output=True, text=True,
            )
            if sp.returncode != 0:
                print(f"[full] sparse-checkout failed: {sp.stderr[-400:]}", flush=True)
                continue
        shutil.rmtree(root / ".git", ignore_errors=True)
        if _ok():
            ok = True
            break
        print("[full] clone incomplete, files:", [x.name for x in root.iterdir()][:10], flush=True)
    if not ok:
        raise RuntimeError("could not fetch isometric dataset from GitHub mirror")
    out_vol.commit()
    print(f"[full] raw data ready in {time.time() - t0:.1f}s at {root}", flush=True)
    return root


def _load_rows(data_root: Path) -> list[dict]:
    with open(data_root / "omni_v04.csv", newline="", encoding="utf-8") as fh:
        rows = []
        for r in csv.DictReader(fh):
            clean = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
            rows.append(clean)
    missing = [r["omni"] for r in rows if not (data_root / r["omni"]).is_file()]
    missing += [r["generation"] for r in rows if not (data_root / r["generation"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} dataset files missing on volume, e.g. {missing[:5]}")
    return rows


def _build_parquet(data_root: Path) -> tuple[str, dict]:
    """Build (or reuse) the trainer parquet on the out volume. image=target, cond_image=omni input."""
    from datasets import Dataset, Features
    from datasets import Image as HFImage
    from datasets import Value
    from PIL import Image

    t0 = time.time()
    rows = _load_rows(data_root)
    ds_dir = Path(DATASET_DIR)
    ds_dir.mkdir(parents=True, exist_ok=True)
    pq = ds_dir / "train.parquet"
    if pq.is_file() and pq.stat().st_size > 0:
        return str(ds_dir), {"rows": len(rows), "parquet_mb": round(pq.stat().st_size / 1e6, 1), "reused": True}

    img_cache = {}

    def _open(rel):
        if rel not in img_cache:
            if len(img_cache) >= 24:
                img_cache.clear()
            img_cache[rel] = Image.open(data_root / rel).convert("RGB")
        return img_cache[rel]

    targets, conds, prompts = [], [], []
    for r in rows:
        targets.append(_open(r["generation"]))
        conds.append(_open(r["omni"]))
        prompts.append(r["prompt"].strip() or PROMPT)
    features = Features({"image": HFImage(), "cond_image": HFImage(), "prompt": Value("string")})
    dataset = Dataset.from_dict({"image": targets, "cond_image": conds, "prompt": prompts}, features=features)
    dataset.to_parquet(str(pq))
    info = {
        "rows": len(rows),
        "unique_targets": len({r["generation"] for r in rows}),
        "parquet_mb": round(pq.stat().st_size / 1e6, 1),
        "reused": False,
        "build_s": round(time.time() - t0, 1),
    }
    try:
        out_vol.commit()
    except Exception as exc:  # noqa: BLE001
        info["commit_error"] = str(exc)[:200]
    return str(ds_dir), info


def _red_fraction(arr) -> float:
    import numpy as np

    return float(((arr[..., 0] > 170) & (arr[..., 1] < 90) & (arr[..., 2] < 90)).mean())


def _png_bytes(image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


@app.function(
    image=image,
    gpu=GPU,
    volumes={CACHE: cache_vol, OUT: out_vol},
    timeout=21600,
    scaledown_window=120,
)
def train_full(
    run_name: str = "qwen-image-2.1-omni-v04-r32-1024",
    steps: int = 580,
    resolution: int = 1024,
    rank: int = 32,
    lr: float = 1e-4,
    grad_accum: int = 1,
    batch: int = 1,
    checkpointing_steps: int = 145,
    seed: int = 42,
    lora_layers: str = "",
    resume: str = "",
    train: bool = True,
    eval_examples: int = EVAL_INDICES_N,
    skip_eval: bool = False,
) -> dict:
    import numpy as np
    import torch
    from PIL import Image

    t_start = time.time()
    out_dir = Path(OUT) / run_name
    result: dict = {"run_name": run_name}
    data_root = _ensure_raw_data()
    result["data_root"] = str(data_root)

    # ------------------------------------------------------------------ train
    if train:
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = [p.name for p in out_dir.iterdir() if p.name != "eval"]
        if existing and not resume:
            raise RuntimeError(
                f"output dir {out_dir} is not empty ({existing[:5]}); pass a new run_name or resume='latest'"
            )
        ds_path, ds_info = _build_parquet(data_root)
        result["dataset"] = ds_info
        print("[full] dataset:", json.dumps(ds_info), flush=True)

        cmd = [
            sys.executable, "/root/train_21.py",
            "--pretrained_model_name_or_path", MODEL,
            "--dataset_name", ds_path,
            "--image_column", "image", "--cond_image_column", "cond_image", "--caption_column", "prompt",
            "--instance_prompt", PROMPT,
            "--output_dir", str(out_dir),
            "--resolution", str(resolution),
            "--rank", str(rank), "--lora_alpha", str(rank),
            "--max_train_steps", str(steps),
            "--train_batch_size", str(batch),
            "--gradient_accumulation_steps", str(grad_accum),
            "--gradient_checkpointing",
            "--offload",
            "--optimizer", "AdamW",
            "--learning_rate", str(lr),
            "--lr_scheduler", "constant", "--lr_warmup_steps", "0",
            "--mixed_precision", "bf16",
            "--seed", str(seed),
            "--repeats", "1",
            "--allow_tf32",
            "--dataloader_num_workers", "0",
            "--checkpointing_steps", str(checkpointing_steps),
            "--report_to", "tensorboard",
        ]
        if lora_layers:
            cmd += ["--lora_layers", lora_layers]
        if resume:
            cmd += ["--resume_from_checkpoint", resume]

        result["cmd"] = " ".join(cmd)
        print("[full] train cmd:", " ".join(cmd), flush=True)
        log_path = out_dir / "train.log"
        seen_ckpts: set[str] = set()
        tail: list[str] = []
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                cmd, cwd="/root", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                log_fh.write(line)
                log_fh.flush()
                tail.append(line.rstrip())
                if len(tail) > 80:
                    tail.pop(0)
                print("[train] " + line.rstrip()[:500], flush=True)
                for ck in out_dir.glob("checkpoint-*"):
                    if ck.name not in seen_ckpts:
                        seen_ckpts.add(ck.name)
                        try:
                            out_vol.commit()
                            print(f"[full] committed volume at {ck.name}", flush=True)
                        except Exception as exc:  # noqa: BLE001
                            print(f"[full] commit at {ck.name} skipped: {exc}", flush=True)
            rc = proc.wait()
        result["train_returncode"] = rc
        result["train_s"] = round(time.time() - t0, 1)
        result["log_tail"] = "\n".join(tail[-40:])[-3000:]
        if rc != 0:
            result["stage"] = "train_failed"
            return result

    if not out_dir.is_dir():
        raise FileNotFoundError(f"{out_dir} does not exist")

    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    result["output_files"] = [
        f"{p.relative_to(out_dir)} ({p.stat().st_size / 1e6:.1f} MB)" for p in files if p.name != "train.log"
    ][:40]

    for vol, label in ((out_vol, "out"), (cache_vol, "cache")):
        try:
            vol.commit()
        except Exception as exc:  # noqa: BLE001
            result[f"{label}_commit_error"] = str(exc)[:200]

    if skip_eval:
        result["stage"] = "trained"
        result["total_s"] = round(time.time() - t_start, 1)
        return result

    # ------------------------------------------------------------------- eval
    try:
        from diffusers import QwenImage21Pipeline

        rows = _load_rows(data_root)
        n = len(rows)
        k = max(2, min(eval_examples, n))
        idxs = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
        eval_rows = [rows[i] for i in idxs]

        # adapters: final LoRA + any intermediate checkpoints that carry a lora safetensors file
        adapters: list[tuple[str, str]] = [("final", str(out_dir))]
        for ck in sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
            sf = sorted(ck.rglob("*.safetensors"))
            if sf:
                pick = next((p for p in sf if "lora" in p.name.lower()), sf[0])
                adapters.append((f"ckpt{ck.name.split('-')[1]}", str(pick)))
        result["adapters"] = [a[0] for a in adapters]

        t0 = time.time()
        pipe = QwenImage21Pipeline.from_pretrained(MODEL, dtype=torch.bfloat16)
        pipe.set_progress_bar_config(disable=True)
        pipe.to("cuda")
        result["pipe_load_s"] = round(time.time() - t0, 1)
        torch.cuda.reset_peak_memory_stats()

        eval_dir = out_dir / "eval"
        eval_dir.mkdir(exist_ok=True)
        eval_meta = []
        for i, r in enumerate(eval_rows):
            ex = Path(r["omni"]).stem
            src_img = Image.open(data_root / r["omni"]).convert("RGB")
            tgt_img = Image.open(data_root / r["generation"]).convert("RGB")
            src_img.save(eval_dir / f"{ex}__input.png")
            tgt_img.save(eval_dir / f"{ex}__target.png")
            eval_meta.append(
                {
                    "ex": ex, "idx": idxs[i], "condition": r["omni"], "target": r["generation"],
                    "prompt": r["prompt"].strip() or PROMPT, "src": src_img, "tgt": tgt_img,
                }
            )

        def generate(src_img):
            out = pipe(
                prompt=PROMPT, image=src_img, num_inference_steps=40,
                generator=torch.Generator("cuda").manual_seed(seed),
            ).images[0]
            return out.convert("RGB") if out.mode != "RGB" else out

        samples: dict[str, list[dict]] = {"base": []}
        t0 = time.time()
        for m in eval_meta:
            out = generate(m["src"])
            out.save(eval_dir / f"{m['ex']}__base.png")
            tgt_arr = np.asarray(m["tgt"], dtype=np.float32)
            out_arr = np.asarray(out, dtype=np.float32)
            samples["base"].append(
                {
                    "ex": m["ex"], "target": m["target"],
                    "mae_to_target": round(float(np.abs(out_arr - tgt_arr).mean()), 2),
                    "red_frac_out": round(_red_fraction(out_arr), 5),
                    "img": out,
                }
            )
        result["base_s"] = round(time.time() - t0, 1)
        base_imgs = {s["ex"]: s["img"] for s in samples["base"]}

        for name, path in adapters:
            samples[name] = []
            try:
                pipe.load_lora_weights(path, adapter_name=name)
                pipe.set_adapters([name], adapter_weights=[1.0])
            except Exception as exc:  # noqa: BLE001
                result[f"load_error_{name}"] = f"{type(exc).__name__}: {exc}"[:600]
                continue
            t0 = time.time()
            for m in eval_meta:
                out = generate(m["src"])
                out.save(eval_dir / f"{m['ex']}__{name}.png")
                tgt_arr = np.asarray(m["tgt"], dtype=np.float32)
                out_arr = np.asarray(out, dtype=np.float32)
                base_arr = np.asarray(base_imgs[m["ex"]], dtype=np.float32)
                samples[name].append(
                    {
                        "ex": m["ex"], "target": m["target"],
                        "mae_to_target": round(float(np.abs(out_arr - tgt_arr).mean()), 2),
                        "mae_vs_base": round(float(np.abs(out_arr - base_arr).mean()), 2),
                        "red_frac_out": round(_red_fraction(out_arr), 5),
                        "img": out,
                    }
                )
            result[f"{name}_s"] = round(time.time() - t0, 1)
            try:
                pipe.delete_adapters([name])
            except Exception as exc:  # noqa: BLE001
                result[f"delete_error_{name}"] = str(exc)[:200]

        # summary metrics (drop images) + grid
        summary = {}
        for a_name, lst in samples.items():
            summary[a_name] = [{k: v for k, v in s.items() if k != "img"} for s in lst]
        result["samples"] = summary
        result["red_frac_in"] = [
            round(_red_fraction(np.asarray(m["src"], dtype=np.float32)), 5) for m in eval_meta
        ]
        result["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)

        from PIL import ImageDraw

        tile, lab = 420, 26
        cols = ["input", "target", "base"] + [a[0] for a in adapters if a[0] in samples and samples[a[0]]]
        sheet = Image.new("RGB", (tile * len(cols), (tile + lab) * len(eval_meta)), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for r_i, m in enumerate(eval_meta):
            y = r_i * (tile + lab)
            row_imgs = {"input": m["src"], "target": m["tgt"], "base": base_imgs[m["ex"]]}
            for c_i, cname in enumerate(cols):
                x = c_i * tile
                draw.text((x + 6, y + 6), f"{m['ex']} | {cname}", fill=(240, 240, 240))
                if cname in row_imgs:
                    im = row_imgs[cname]
                else:
                    hit = next((s for s in samples.get(cname, []) if s["ex"] == m["ex"]), None)
                    im = hit["img"] if hit else None
                if im is not None:
                    sheet.paste(im.resize((tile, tile), Image.LANCZOS), (x, y + lab))
        buf = io.BytesIO()
        sheet.save(buf, format="PNG")
        result["grid_png"] = buf.getvalue()
        result["eval_cols"] = cols
        result["stage"] = "done"
    except Exception as exc:  # noqa: BLE001
        import traceback

        result["eval_error"] = f"{type(exc).__name__}: {exc}"[:600]
        result["eval_trace"] = traceback.format_exc()[-1500:]
        result["stage"] = "trained_eval_failed"

    result["total_s"] = round(time.time() - t_start, 1)
    return result


@app.local_entrypoint()
def main(
    steps: int = 580,
    resolution: int = 1024,
    rank: int = 32,
    lr: float = 1e-4,
    grad_accum: int = 1,
    checkpointing_steps: int = 0,
    seed: int = 42,
    run_name: str = "",
    lora_layers: str = "",
    resume: str = "",
    train: bool = True,
    skip_eval: bool = False,
    eval_examples: int = EVAL_INDICES_N,
):
    here = Path(__file__).resolve().parent
    results_dir = here / "full_train_results"
    results_dir.mkdir(exist_ok=True)
    if not run_name:
        run_name = f"qwen-image-2.1-omni-v04-r{rank}-{resolution}"
    if checkpointing_steps <= 0:
        checkpointing_steps = max(1, steps // 4)
    print(f"[full] launching {run_name}: steps={steps} resolution={resolution} rank={rank} lr={lr}", flush=True)
    try:
        res = train_full.remote(
            run_name=run_name, steps=steps, resolution=resolution, rank=rank, lr=lr,
            grad_accum=grad_accum, checkpointing_steps=checkpointing_steps, seed=seed,
            lora_layers=lora_layers, resume=resume, train=train, eval_examples=eval_examples, skip_eval=skip_eval,
        )
    except Exception as exc:  # noqa: BLE001
        res = {"error": f"{type(exc).__name__}: {exc}"[:1500], "run_name": run_name}
    grid = res.pop("grid_png", None)
    if grid:
        gp = results_dir / f"grid_{run_name}.png"
        gp.write_bytes(grid)
        print(f"[full] wrote {gp}", flush=True)
    out = results_dir / f"summary_{run_name}.json"
    out.write_text(json.dumps(res, indent=2))
    brief = {k: v for k, v in res.items() if k not in ("log_tail", "samples", "cmd")}
    print("[full] summary:", json.dumps(brief)[:3000], flush=True)
    print(f"[full] wrote {out}", flush=True)
