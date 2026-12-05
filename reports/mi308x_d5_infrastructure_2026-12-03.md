# D5 MI308X execution evidence, 2026-12-03

## Native attention compatibility

The ROCm 7.2 / PyTorch 2.10 / Transformers 5.2 runtime supports native efficient SDPA with heterogeneous padded batches. Native FLASH rejected non-null attention masks, so the initial six 32B teacher jobs failed before producing semantic examples. Those jobs are infrastructure failures, not failed corrections.

The first real 32B efficient batch used prefixes of 15,086 and 12,000 tokens, generated 1,025 tokens in 233.97 seconds, and allocated 79,862,675,456 bytes at peak. Subsequent real heterogeneous performance probes measured batch 4 at 3.29 tokens/s and batch 8 at 3.45 tokens/s. Batch 8 reserved 135,129,989,120 bytes; the 4,096-token KV projection was 143,451,488,256 bytes. Projection is not a full-length measured peak.

A distinct unpadded single-row path failed because Transformers enabled native GQA, passing 64 query heads and 8 KV heads to ROCm efficient SDPA. `rocm_sdpa.enable_explicit_kv_repeat()` disables only the HF native-GQA shortcut inside explicitly efficient teacher/cache processes. HF retains its own KV expansion, attention mask and causal handling. The 8B student evaluation math backend is unchanged.

The fixed 32B cache smoke passed on a real accepted failure sample: 10.26 seconds, peak allocated 67,003,394,048 bytes, reserved 67,582,820,352 bytes. Generated prefix IDs were reproduced exactly, complete thinking/action/EOS targets were cached, safetensors were read back and tensors compared, and downloaded artifact SHA-256 matched the index.

## Success anchors and caching

All 250 distinct success-anchor prefixes were regenerated with bare Qwen3-8B; input construction included only the student system, actual prefix and tool schemas. No hindsight, rules, observed future actions or following tool results were included. Thirty initial elastic shards produced 144 outputs with efficient SDPA. Twelve failed shards were recovered with verified math SDPA, batch 1, producing the other 106. The explicit efficient single-row retry failed before generation; it did not enter the sample count. Both backend identities are retained per output.

The longest accepted-anchor cache smoke used 11,839 prefix tokens plus 447 target tokens: math batch 1, 15.91 seconds, peak 61,900,947,968 bytes. Full accepted-anchor caching preserves the 186-example frozen set; it reuses that one verified cache and processes only the remaining 185. The 16,911-token longest sequence is assigned batch 1, shorter shards batch 2. Batch-2 caching has passed real multi-example shards.

## Recovery and artifacts

Teacher generation and cache workers upload completed-batch snapshots to their exact authorized OSS result object. They contain output artifacts only, not model weights or credentials. Status updates contain phase, sample IDs and token counts, not generated text or signed URLs. Long-lived OSS and Bailian credentials remain local.

The first six full 32B generation jobs inherited a 2,400-second child-process timeout and ended at that limit. Their completed 52 new outputs were recovered together with the original 20. Only the missing 100 capability examples were repartitioned into 12 resident batch-2 workers (six guaranteed and six elastic), with a 28,800-second timeout. Recovery keys are capability `probe_id`, not prefix `id`, because the same prefix can have different capability targets.

The two KV-prefix tests passed on an actual MI308X GPU (5.957 seconds), covering checkpointed gradients and frozen backbone, incremental decoding equivalence, and concatenation of two prefixes. This is runtime compatibility evidence, not training effectiveness. Three carrier training smoke jobs and four corrected recency diagnostic jobs were subsequently submitted; their final outcomes are not claimed in this report.

Private execution receipts and outputs remain under `runs/diag-d5/`; signed transfer bundles remain outside Git. Independent-test content was not read.

## Subsequent completed engineering checks

All 186 accepted anchors now have verified full-target caches; all 24 full-cache jobs exited successfully. The accepted-72 teacher snapshot contributes 21 verified failure caches, including the original single-row smoke. A portable dataset index assembles 207 entries (21 failures, 186 anchors) with file hashes and identity metadata checked.

Soft prompt, per-layer KV prefix and LoRA each passed two real GPU optimization steps with an intervening process restart and checkpoint resume. All three jobs exited zero and produced adapter/state artifacts. Nonzero finite gradients and step accounting were verified. These two-example, two-step jobs establish implementation and resume viability only; they are not formal effectiveness comparisons.

The four recency diagnostic jobs also passed execution after the explicit KV-repeat fix. Their generated outputs and later semantic decisions are kept separately from the original teacher run; a change in prompt placement is not silently mixed into the old sample distribution. Completion of the remaining original 16 prefixes was submitted separately, preserving the original 20-example membership.
