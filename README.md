# Reproduction: Models Designed to Forget: Machine Unlearning via Key Deletion

**Author:** Mackenzie Arevalo, Mac Labs AI

Paper: [arXiv:2603.15033](https://arxiv.org/abs/2603.15033) (Laguna, da Silva Gonçalves, Vandenhirtz, Ryser, Cannistraci, Vogt).
Author code: [sonialagunac/MUNKEY](https://github.com/sonialagunac/MUNKEY) at `548af8fa5f02feda6dbed97657d4f697d01f2b3e`.

## Links

- Hugging Face Space (private until review): [mackenzietechdocs/repro-2603.15033-munkey](https://huggingface.co/spaces/mackenzietechdocs/repro-2603.15033-munkey)
- Traces dataset (private): [mackenzietechdocs/repro-2603.15033-munkey-traces](https://huggingface.co/datasets/mackenzietechdocs/repro-2603.15033-munkey-traces)
- Explainer (private): [mackenzietechdocs/explainer-2603.15033-munkey](https://huggingface.co/spaces/mackenzietechdocs/explainer-2603.15033-munkey)
- Hub index (private): [Mac-Labs-AI/neurips-2026-reproductions](https://github.com/Mac-Labs-AI/neurips-2026-reproductions)

## Claim and verdict

Hackathon claim (Table 1, CIFAR-10, 10% random forgetting): MUNKEY's utility and membership-attack behavior stay close to retraining its own memory architecture (Retrain (M)) after deleting the requested keys, with no weight updates after the request.

**Verdict: partially verified** (utility half). After key deletion, MUNKEY's test, retain and forget accuracies land on Retrain (M). An independent audit on all three MUNKEY seeds confirms that no deleted key is retrieved and that weights do not change. The paper's privacy column (RMIA with 64 reference models) was not run, so we make no statement about it.

## Reported vs. measured

Numbers are percent, mean ± sample SD over seeds 42, 53 and 11.

| Metric (%) | MUNKEY paper | MUNKEY ours, before deletion | MUNKEY ours, keys deleted | Retrain (M) paper | Retrain (M) ours |
|---|---|---|---|---|---|
| Test accuracy (TA) | 92.63 ± 0.20 | 92.67 ± 0.23 | **92.52 ± 0.23** | 92.38 ± 0.06 | 92.48 ± 0.11 |
| Retain accuracy (RA) | 99.94 ± 0.01 | 99.95 ± 0.03 | **99.95 ± 0.03** | 99.93 ± 0.03 | 99.95 ± 0.01 |
| Forget accuracy (FA) | 92.53 ± 0.52 | 99.92 ± 0.07 | **92.55 ± 0.20** | 92.05 ± 0.23 | 92.21 ± 0.42 |
| MIA | 51.40 ± 0.44 (RMIA, 64 refs) | not run | not run | 49.90 ± 0.34 (RMIA) | not run |
| Avg. Gap to Retrain (M) | 0.56 ± 0.21 (4 metrics) | — | **0.13** (3 metrics; per-seed paired 0.16 ± 0.11) | | |

Deletion audit: all checks passed on 3 seeds. 15,000 of 15,000 forget queries retrieved their own key before deletion; 0 forget keys were retrieved after deletion; weights unchanged.

The paper's MIA is RMIA with 64 reference models and was not rerun. Cheap attack AUCs from the official repo (forget vs. test) are in `results/tables_measured.json` and are not comparable to that column.

## How to rerun

```bash
pip install modal && modal token set ...
cd code
modal run run_munkey.py::bench          # 2-epoch smoke test and timing
modal run run_munkey.py::main           # 3 seeds × (MUNKEY, Retrain (M)), 100 epochs, ≤2 A10s
python3 aggregate.py ../results         # CPU: rebuild results/*.json
```

Set `MUNKEY_FAST=0` to run the upstream `main.py` without the SDPA attention patch (about 3.5× slower). See `DEVIATIONS.md`.

## Files

| Path | Contents |
|---|---|
| `code/` | portable Modal script, deletion audit, attention patch, aggregator, environment lock |
| `results/` | measured tables and per-run CSVs, configs, audits, timings. Full logs and checkpoints are on the traces dataset, not in git |
| `DEVIATIONS.md` | every difference from the paper's protocol |

The hackathon submission form's takeaway is not in this repository; it is for the human author.
