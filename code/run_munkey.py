"""Portable rerun of the MUNKEY CIFAR-10 / 10% random-forgetting experiment on Modal.

    modal run run_munkey.py::bench                       # 2-epoch smoke + timing (seed 42)
    modal run run_munkey.py::main --seeds 42,53,11       # full: MUNKEY + Retrain(M), 100 epochs, 3 seeds
    modal run run_munkey.py::main --seeds 42 --epochs 100 --mias-only false

Everything runs on preemptible Modal Functions (A10, 6 CPU cores, 24 GiB). Upstream code is pinned to commit
548af8fa5f02feda6dbed97657d4f697d01f2b3e and cloned inside the image. Results land in ./results/<run>/.
Speed patch: main_fast.py enables fast_attn.py (SDPA attention, same function, see DEVIATIONS.md);
set MUNKEY_FAST=0 to run upstream main.py unchanged.
Cost guard: pass --budget-usd; the entrypoint refuses to start if the estimate exceeds it.
"""
import json, os, subprocess, sys, time
from pathlib import Path
import modal

COMMIT = "548af8fa5f02feda6dbed97657d4f697d01f2b3e"
REPO = "https://github.com/sonialagunac/MUNKEY"
A10_USD_PER_S, CPU_USD_PER_CORE_S, MEM_USD_PER_GIB_S = 0.000275, 0.0000131, 0.00000222
CPU, MEM_GIB = 6, 24
SEEDS_DEFAULT = "42,53,11"
FAST = os.environ.get("MUNKEY_FAST", "1") == "1"   # SDPA attention patch (speed only); MUNKEY_FAST=0 runs upstream code as is

REQS = ["torch==2.8.0", "torchvision==0.23.0", "transformers==4.52.4", "lightning==2.6.0", "torchmetrics==1.8.2",
        "hydra-core==1.3.2", "omegaconf==2.3.0", "numpy==2.0.2", "scikit-learn==1.6.1", "medmnist==3.0.2",
        "Pillow==11.3.0", "wandb==0.24.0"]
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .pip_install(*REQS)
         .run_commands(f"git clone -q {REPO} /repo && cd /repo && git checkout -q {COMMIT}")
         .env({"PYTHONHASHSEED": "0", "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_file(str(Path(__file__).with_name("audit_deletion.py")), "/repo/audit_deletion.py")
         .add_local_file(str(Path(__file__).with_name("fast_attn.py")), "/repo/fast_attn.py")
         .add_local_file(str(Path(__file__).with_name("main_fast.py")), "/repo/main_fast.py"))
vol = modal.Volume.from_name("munkey-repro-cache", create_if_missing=True)
app = modal.App("munkey-repro-2603-15033", image=image)

BASE = ["--config-name=cifar10", "dataset.data_path=/vol/datasets", "dataset.cache_dir=/vol/cache"]


def sh(cmd, log, cwd="/repo"):
    print("+", " ".join(cmd), flush=True)
    with open(log, "a") as f:
        p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            for seg in line.split("\r"):                      # tqdm redraws with \r: keep only finished bars
                if "%|" in seg and "100%|" not in seg:
                    continue
                if seg.strip():
                    f.write(seg.rstrip("\n") + "\n"); sys.stdout.write(seg.rstrip("\n") + "\n")
            sys.stdout.flush()
        p.wait()
    if p.returncode:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}")


@app.function(gpu="A10", cpu=CPU, memory=MEM_GIB * 1024, timeout=3600, volumes={"/vol": vol}, max_containers=1)
def prep():
    """Download CIFAR-10 and the frozen ViT-B key encoder; cache keys for every training image."""
    t = time.time(); log = "/tmp/prep.log"
    # 1-epoch no-op run just to populate datasets + key cache: evaluation-only needs a ckpt, so call the module directly
    code = ("import sys; sys.path.insert(0,'/repo'); from hydra import compose, initialize_config_dir; "
            "from configs.config import register_conf; from experiments.mul import MUL; register_conf(); "
            "initialize_config_dir(config_dir='/repo/configs', version_base=None).__enter__(); "
            f"cfg=compose(config_name='cifar10', overrides={BASE[1:]!r}); m=MUL(cfg).cuda(); m._ensure_keys_ready(); print('keys', tuple(m.keys.shape))")
    sh(["python", "-c", code], log)
    vol.commit()
    return {"seconds": time.time() - t, "log": open(log).read()[-3000:]}


@app.function(gpu="A10", cpu=CPU, memory=MEM_GIB * 1024, timeout=2 * 3600, volumes={"/vol": vol}, max_containers=2)
def run_seed(seed: int, modes: list, epochs: int, eval_every: int):
    """Train + evaluate one (seed, mode) job. max_containers=2: the workspace shares a 10-GPU cap across several papers."""
    out = {}
    vol.reload()
    for mode in modes:
        t0 = time.time(); name = f"cifar10_{mode}_s{seed}"; root = f"/tmp/run/{name}"; log = f"/tmp/{name}.log"
        ov = BASE[1:] + [f"mode={mode}", f"seed={seed}", f"training.epochs={epochs}",
                         f"training.eval_every_n_epochs={eval_every}", f"logging.logdir={root}",
                         "training.num_workers=6"]
        if mode in ("token", "scratchV"):
            ov += ["mode.image_dropout_prob=0.1", "mode.token_dropout_prob=0.3"]   # same as configs/cifar10.yaml
        sh(["python", "main_fast.py" if FAST else "main.py", BASE[0]] + ov, log)
        train_seconds = time.time() - t0
        res = {"name": name, "train_eval_seconds": train_seconds}
        ckpt = next(Path(root, "ckpts").glob("*/last.ckpt"))
        if mode == "token":
            sh(["python", "audit_deletion.py", "--ckpt", str(ckpt), "--out", f"/tmp/{name}_audit.json", "--"] + ov, log)
            res["audit"] = json.loads(Path(f"/tmp/{name}_audit.json").read_text())
        csvs = list(Path(root, "metrics").glob("version_*/metrics.csv"))
        res["metrics_csv"] = csvs[0].read_text()
        res["config_yaml"] = Path(csvs[0].parent / "config.yaml").read_text()
        res["log_tail"] = open(log).read()[-400000:]
        res["wall_seconds"] = time.time() - t0
        out[mode] = res
        d = Path("/vol/results") / name; d.mkdir(parents=True, exist_ok=True)   # also keep a copy on the volume
        (d / "metrics.csv").write_text(res["metrics_csv"]); (d / "config.yaml").write_text(res["config_yaml"])
        (d / "run.log").write_text(res["log_tail"]); (d / "timing.json").write_text(json.dumps({k: v for k, v in res.items() if k not in ("audit", "metrics_csv", "config_yaml", "log_tail")}, indent=1))
        if "audit" in res:
            (d / "audit.json").write_text(json.dumps(res["audit"], indent=1))
        vol.commit()
        print(f"== finished {name} in {res['wall_seconds']/60:.1f} min", flush=True)
    return out


def est_usd(seconds):
    return seconds * (A10_USD_PER_S + CPU * CPU_USD_PER_CORE_S + MEM_GIB * MEM_USD_PER_GIB_S)


def save(outdir, seed_res):
    for mode, r in seed_res.items():
        d = Path(outdir) / r["name"]; d.mkdir(parents=True, exist_ok=True)
        (d / "metrics.csv").write_text(r.pop("metrics_csv")); (d / "config.yaml").write_text(r.pop("config_yaml"))
        (d / "run.log").write_text(r.pop("log_tail"))
        if "audit" in r:
            (d / "audit.json").write_text(json.dumps(r["audit"], indent=1))
        (d / "timing.json").write_text(json.dumps({k: v for k, v in r.items() if k != "audit"}, indent=1))


@app.local_entrypoint()
def bench(seed: int = 42):
    p = prep.remote(); print("prep seconds", p["seconds"], "est $", round(est_usd(p["seconds"]), 3))
    r = run_seed.remote(seed, ["token"], 2, 2)
    save("results_bench", r)
    s = r["token"]["wall_seconds"]; print("bench wall", s, "est $", round(est_usd(s), 3))


@app.local_entrypoint()
def main(seeds: str = SEEDS_DEFAULT, epochs: int = 100, eval_every: int = 25, budget_usd: float = 12.0,
         est_run_minutes: float = 65.0, skip_prep: bool = False):
    seeds_l = [int(s) for s in seeds.split(",")]
    est = est_usd(est_run_minutes * 60) * 2 * len(seeds_l)  # 6 jobs
    print(f"estimated spend ${est:.2f} for {len(seeds_l)} seeds x 2 modes (budget ${budget_usd})")
    if est > budget_usd:
        sys.exit("estimate exceeds budget; refusing to start")
    if not skip_prep:
        p = prep.remote(); print("prep seconds", p["seconds"])
    # job order: MUNKEY for every seed first, then the Retrain(M) jobs (two containers at a time)
    jobs = [(s, "token") for s in seeds_l] + [(s, "scratchV") for s in seeds_l]
    handles = [run_seed.spawn(s, [m], epochs, eval_every) for s, m in jobs]
    total = 0.0
    for h in handles:
        r = h.get()
        save("results", r)
        for m in r.values():
            total += m["wall_seconds"]
    print(f"done; container seconds {total:.0f}; est actual ${est_usd(total):.2f}")



# ---- equivalence + speed check of the SDPA patch (dev) ----
@app.function(gpu="A10", cpu=CPU, memory=MEM_GIB*1024, timeout=900)
def check_fast():
    import os, time, torch
    sys.path.insert(0, "/repo"); os.chdir("/repo")
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from configs.models import VitTinyConfig
    from transformers import ViTConfig
    from models.models import VIT
    import fast_attn
    torch.manual_seed(0)
    cfg = ViTConfig(hidden_size=192, num_attention_heads=12, intermediate_size=768, num_hidden_layers=12, image_size=224, patch_size=16)
    m = VIT(cfg).cuda()
    x = torch.randn(96, 3, 224, 224, device="cuda"); tok = torch.randn(96, 1, 192, device="cuda")
    out = {}
    for mode in ("eval", "train"):
        getattr(m, mode)()
        res = {}
        for name, fn in (("eager", fast_attn.disable), ("sdpa", fast_attn.enable)):
            fn(); torch.manual_seed(1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = m(x, token_embed=tok)
            res[name] = y.float().detach()
            torch.cuda.synchronize(); t = time.time()
            for _ in range(10):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    l = m(x, token_embed=tok).float().sum()
                l.backward()
            torch.cuda.synchronize(); out[f"{mode}_{name}_img_s_fwdbwd"] = round(960 / (time.time() - t))
        out[f"{mode}_max_abs_diff"] = float((res["eager"] - res["sdpa"]).abs().max())
        out[f"{mode}_ref_scale"] = float(res["eager"].abs().mean())
    m.eval(); r32 = {}
    for name, fn in (("eager", fast_attn.disable), ("sdpa", fast_attn.enable)):
        fn()
        with torch.no_grad():
            r32[name] = m(x[:32].float(), token_embed=tok[:32]).float()
    out["fp32_max_abs_diff"] = float((r32["eager"] - r32["sdpa"]).abs().max())
    fast_attn.enable()
    return out

@app.local_entrypoint()
def go_check():
    print(check_fast.remote())
