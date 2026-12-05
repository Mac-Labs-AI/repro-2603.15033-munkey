# Deviations from the paper's protocol

Reproduction of arXiv 2603.15033 (MUNKEY), Table 1, CIFAR-10 with 10% random forgetting. Mackenzie Arevalo, Mac Labs AI.

1. **No RMIA (scope).** The paper's MIA column is RMIA with a bank of 64 reference models, each trained for 100 epochs. Building that bank would add an estimated $22 to $44 of GPU time, so it was not run. We report only the cheap attacks the upstream code computes on every run: AUC of loss, entropy, confidence and logit-margin scores, and a logistic-regression attack on all four, each separating forget images from held-out test images. These AUCs are **not** comparable to the paper's MIA column and are not used for the verdict.

2. **Attention kernel (speed only).** `scripts/fast_attn.py` swaps the eager attention in `models/custom_attention.py` for PyTorch's `scaled_dot_product_attention`. The upstream forward divides each softmax row by its own sum (+1e-8); a softmax row already sums to one, and attention dropout is 0 in every config used, so both compute the same function. We checked this on an A10 with a 12-layer ViT-Tiny with a memory token: maximum absolute output difference 3.5e-6 in fp32, 0.033 in bf16 autocast (mean output magnitude 0.80), where the bf16 difference is rounding order. Training throughput rose from about 430 to about 1,500 images/s per forward-backward pass. `MUNKEY_FAST=0` runs `main.py` unchanged.

3. **Hardware.** NVIDIA A10 (24 GB) on Modal preemptible Functions instead of the authors' RTX 3080. Mixed precision follows the upstream default (`training.fp16=true`, which selects bf16 on an A10).

4. **Validation cadence.** `training.eval_every_n_epochs=25` instead of the upstream default 10. Validation only feeds logging and checkpoint selection of the last checkpoint (`save_top_k=1`, no monitor), and the final test is on the last checkpoint, so this changes run time, not the model. It does change how many times the global RNG is advanced by validation loaders, so runs are not bit-identical to the default cadence.

5. **Data loader workers.** `training.num_workers=6` (upstream default 4), to match the 6 CPU cores requested.

6. **Seeds.** 42, 53 and 11, as in the upstream README. The paper does not list its seeds; we assume these are they.

7. **Independent deletion audit (added).** `scripts/audit_deletion.py` runs after each MUNKEY job on the saved checkpoint. It hashes every parameter and buffer before and after, recomputes top-k retrieval from the cached keys with the forget ids masked, checks that the repo's own `knn_mix_token` returns the same token vectors, rebuilds the memory with the forget rows physically removed and checks that the same neighbors are retrieved, and counts how often a forget image retrieved its own key before deletion. It never takes an optimizer step.

8. **Avg. Gap.** The paper's Avg. Gap averages four metrics including RMIA. Without RMIA we report a three-metric gap (TA, RA, FA) and label it as such.
