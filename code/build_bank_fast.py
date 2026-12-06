"""RMIA reference bank for MUNKEY CIFAR-10, built once and shared by every (mode, seed) target.

Why shared: in upstream build_rmia_reference.py a reference model is trained from `seed_everything(bank_seed + ref_idx)`
on a half of the 50,000 training images chosen by `bank_seed`; neither the target's mode nor its split seed enters the
training of a reference (they only change which of the 10,000 test images are validation vs. test). So we train each
reference once, score all 50,000 training images and the 10,000 CIFAR-10 test images, and assemble the per-(mode, seed)
tables from those scores (see assemble_bank in run_munkey.py).

Changes vs upstream (all listed in DEVIATIONS.md): complementary pairs (reference 2k trains on a random half, 2k+1 on
the other half, so every example is in exactly half of the references for ANY even reference count and the bank can be
stopped after any pair); bf16 autocast and SDPA attention (as for the targets); signals saved per reference.
Run from /repo:  python build_bank_fast.py --ref 0 --epochs 100 --out /vol/bank
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path.cwd()))
import fast_attn
fast_attn.enable()
from hydra import compose, initialize_config_dir
from lightning.pytorch import seed_everything
from torchvision.datasets import CIFAR10
from configs.config import register_conf
from experiments.mul import MUL
from data.data import get_transform, IMAGENET_MEAN, IMAGENET_STD
from data.utils import Meta
from utils.rmia import logits_to_rmia_signal

BANK_SEED = 42


def pair_split(n, pair, bank_seed=BANK_SEED):
    perm = np.random.default_rng(bank_seed * 1000 + pair).permutation(n)
    a = np.zeros(n, dtype=bool); a[perm[: n // 2]] = True
    return a, ~a


@torch.no_grad()
def signals(model, loader, n, device):
    out = np.zeros(n, dtype=np.float32); model.eval()
    for b in loader:
        x, y, ids = (b[k].to(device) for k in ("x", "y", "id"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model.reference_forward(x, ids)
        out[ids.cpu().numpy()] = logits_to_rmia_signal(lg.float(), y).cpu().numpy()
    return out


def main(argv=None, on_ckpt=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=int, required=True); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", required=True); ap.add_argument("--max_batches", type=int, default=0)
    ap.add_argument("--ckpt_every", type=int, default=5); ap.add_argument("--die_at", type=int, default=0)
    a = ap.parse_args(argv)
    register_conf()
    with initialize_config_dir(config_dir=str(Path.cwd() / "configs"), version_base=None):
        cfg = compose(config_name="cifar10", overrides=["dataset.data_path=/vol/datasets", "dataset.cache_dir=/vol/cache",
                      "mode=token", "mode.image_dropout_prob=0.1", "mode.token_dropout_prob=0.3", "training.num_workers=6"])
    dev = torch.device("cuda"); Path(a.out).mkdir(parents=True, exist_ok=True)
    tmpl = MUL(cfg); n_train = len(tmpl.train_eval_dataset)
    test_tf = get_transform(cfg.dataset, IMAGENET_MEAN, IMAGENET_STD, eval=True)
    canon_test = Meta(CIFAR10(root=cfg.dataset.data_path, train=False, transform=test_tf, download=False), id_offset=0)
    mk = lambda ds, sh=False, bs=None: DataLoader(ds, batch_size=bs or (cfg.dataset.batch_size if sh else 256), shuffle=sh,
                                                  num_workers=cfg.training.num_workers, pin_memory=True)
    ld_train, ld_test = mk(tmpl.train_eval_dataset), mk(canon_test)
    full_train = tmpl.full_train_dataset; del tmpl
    masks = pair_split(n_train, a.ref // 2)
    for inc in [masks[a.ref % 2]]:
        ref = a.ref; t0 = time.time()
        seed_everything(BANK_SEED + ref, workers=True)
        model = MUL(cfg).to(dev); ids = np.flatnonzero(inc)
        model.configure_rmia_reference_bank(torch.from_numpy(ids))
        loader = mk(Subset(full_train, ids.tolist()), sh=True)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg.training.rmia_ref_learning_rate,
                                weight_decay=cfg.model.optimizer.weight_decay, betas=(0.9, 0.999))
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        ck = Path(a.out) / f"ckpt_ref_{ref:03d}.pt"; start = 0
        if ck.exists():   # resume after a preemption/cancel: restore trainable weights, optimizer, schedule, epoch
            st = torch.load(ck, map_location=dev)
            model.load_state_dict(st["model"], strict=False); opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"]); start = st["epoch"]
            seed_everything(BANK_SEED + ref + 1000 * start, workers=True)   # data order after a resume differs from an uninterrupted run
            print(f"ref {ref} RESUMED from epoch {start}", flush=True)
        trainable = {n for n, p_ in model.named_parameters() if p_.requires_grad}
        for ep in range(start, a.epochs):
            model.train()
            for bi, batch in enumerate(loader):
                x, y, bid = (batch[k].to(dev) for k in ("x", "y", "id"))
                opt.zero_grad()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model.reference_forward(x, bid, bi).float(), y)
                loss.backward(); opt.step()
                if a.max_batches and bi + 1 >= a.max_batches: break
            sch.step()
            if (ep + 1) % a.ckpt_every == 0 and ep + 1 < a.epochs:
                sd = {k: v for k, v in model.state_dict().items() if k in trainable or (not k.startswith("key_encoder.") and v.numel() < 1_000_000)}
                torch.save({"model": sd, "opt": opt.state_dict(), "sch": sch.state_dict(), "epoch": ep + 1}, str(ck) + ".tmp"); Path(str(ck) + ".tmp").replace(ck)
                if on_ckpt: on_ckpt()
                if a.die_at and ep + 1 == a.die_at: raise SystemExit('test: simulated preemption')
            print(f"ref {ref} epoch {ep + 1}/{a.epochs} loss={loss.item():.4f} t={time.time() - t0:.0f}s", flush=True)
        ts = time.time()
        s_train, s_test = signals(model, ld_train, n_train, dev), signals(model, ld_test, 10000, dev)
        np.savez(Path(a.out) / f"ref_{ref:03d}.npz", train=s_train, test=s_test, included=inc)
        print(json.dumps({"ref": ref, "train_seconds": ts - t0, "score_seconds": time.time() - ts, "final_loss": loss.item()}), flush=True)
        if ck.exists(): ck.unlink()
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
