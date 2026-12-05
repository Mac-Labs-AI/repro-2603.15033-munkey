"""Independent deletion audit for a trained MUNKEY checkpoint (CIFAR-10, forget fraction 10%).

Run from the upstream repo root with the SAME overrides as the training run, plus --ckpt:
    python audit_deletion.py --ckpt <last.ckpt> --out audit.json -- <hydra overrides...>

Checks (all read-only; no optimizer step is ever taken):
  A. state hash: sha256 over every parameter/buffer, before and after the audit.
  B. exclusion: re-implement top-k retrieval from the cached keys, mask the forget ids, and verify that
     (i) no forget id is ever retrieved, (ii) the repo's own knn_mix_token returns exactly the tokens
     that this independent retrieval gathers.
  C. physical deletion: build a memory with the forget rows physically removed (keys and token rows),
     retrieve again, and verify the retrieved sets and token vectors match the masked version.
  D. what deletion removes: before deletion, how often a forget image retrieves its own key as top-1.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import torch, torch.nn.functional as F


def state_hash(m):
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    from hydra import compose, initialize_config_dir
    from configs.config import register_conf
    from experiments.mul import MUL
    register_conf()
    with initialize_config_dir(config_dir=str(Path.cwd() / "configs"), version_base=None):
        cfg = compose(config_name="cifar10", overrides=a.overrides)
    m = MUL(cfg)
    saved = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m.on_load_checkpoint(saved); m.load_state_dict(saved["state_dict"], strict=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m.to(dev).eval(); m._ensure_keys_ready()
    h0 = state_hash(m)
    keys = m.keys.to(dev)                               # [N, D] normalized
    table = m.token_memory.table.weight.detach()        # [N, d_t]
    forget = m.mask_forget_ids.long().to(dev)
    N = keys.shape[0]
    is_forget = torch.zeros(N, dtype=torch.bool, device=dev); is_forget[forget] = True
    retain_idx = (~is_forget).nonzero().squeeze(1)
    keys_del, table_del = keys[retain_idx], table[retain_idx]   # physical deletion
    old2new = torch.full((N,), -1, dtype=torch.long, device=dev); old2new[retain_idx] = torch.arange(len(retain_idx), device=dev)
    K = int(cfg.mode.eval_topk or 4)
    res = {"n_train": N, "n_forget": int(len(forget)), "topk": K, "state_hash_before": h0,
           "key_dim": int(keys.shape[1]), "token_dim": int(table.shape[1])}

    def queries(ds, idxs):
        xs = torch.stack([ds[i]["x"] for i in idxs]).to(dev)
        return F.normalize(m._extract_key_features(xs), dim=-1)

    bs = 250
    stats = {"forget": dict(n=0, leaked=0, tok_mismatch_repo=0, tok_mismatch_phys=0, self_top1_before=0),
             "test": dict(n=0, leaked=0, tok_mismatch_repo=0, tok_mismatch_phys=0, self_top1_before=0)}
    with torch.no_grad():
        for name, ds, ids in (("forget", m.forget_dataset, list(range(len(m.forget_dataset)))),
                              ("test", m.test_dataset, list(range(min(a.n_test, len(m.test_dataset)))))):
            for s in range(0, len(ids), bs):
                q = queries(ds, ids[s:s + bs])
                sims = q @ keys.T
                if name == "forget":   # global id of each query image (position in the forget subset)
                    gid = forget[torch.tensor(ids[s:s + bs], device=dev)]
                    stats[name]["self_top1_before"] += int((sims.argmax(1) == gid).sum())
                masked = sims.clone(); masked[:, forget] = float("-inf")
                topv, topi = masked.topk(K, dim=-1)
                stats[name]["leaked"] += int(is_forget[topi].sum())
                # (ii) repo implementation vs independent gather (token ensemble returns [B,K,d_t])
                m.test_unlearn = True
                repo_tok, _ = m.knn_mix_token(q, topk=K, mask_forget_ids=m.mask_forget_ids)
                mine = table[topi]
                stats[name]["tok_mismatch_repo"] += int((~torch.isclose(repo_tok, mine, atol=0, rtol=0).all(-1).all(-1)).sum())
                # (iii) physical deletion: rebuild memory without forget rows; compare retrieved sets (tolerates float tie-breaks)
                topv2, topi2 = (q @ keys_del.T).topk(K, dim=-1)
                same = (old2new[topi].sort(1).values == topi2.sort(1).values).all(1)   # same retrieved set in the deleted memory
                tok_ok = torch.isclose(table_del[topi2].sort(1).values.sum(1), mine.sort(1).values.sum(1), atol=1e-6, rtol=0).all(-1)
                stats[name]["tok_mismatch_phys"] += int((~(same & tok_ok)).sum())
                stats[name]["n"] += q.shape[0]
    res["queries"] = stats
    res["state_hash_after"] = state_hash(m)
    res["weights_unchanged"] = res["state_hash_before"] == res["state_hash_after"]
    res["forget_rows_still_in_table_after_masking"] = True  # masking leaves the rows in memory; physical removal verified in check C
    ok = (all(v["leaked"] == 0 and v["tok_mismatch_repo"] == 0 and v["tok_mismatch_phys"] == 0 for v in stats.values())
          and res["weights_unchanged"])
    res["all_checks_pass"] = bool(ok)
    Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
