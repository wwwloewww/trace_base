# Qwen3-32B teacher upgrade asset preflight

The initial checks below were metadata-only. The subsequent authorized upgrade and completed single-card validation are recorded at the end.

## Verified asset state

- Local project model directory contains Qwen3-8B only.
- A delimiter-only listing of the authorized `oss://trace-example-bucket/visual-intelligence/example-namespace/trace-base/models/` prefix returned only `Qwen3-8B/`. No Qwen3-32B reusable asset was found within that checked prefix. No bucket-wide search was performed.
- Official source: [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B), frozen revision `9216db5781bf21249d130ec9da846c4624c16137`.
- Official metadata lists 17 safetensors shards totaling **65,524,328,560 bytes** (~61.02 GiB). Every shard has an official LFS SHA-256 and size, retained in `runs/diag-d5/qwen3-32b-asset-preflight.json`.
- Only tokenizer/config/index metadata were downloaded to `work/teacher/Qwen3-32B-metadata/9216db5781bf21249d130ec9da846c4624c16137/`.

## Full tokenizer alignment

Byte-for-byte equality with the frozen Qwen3-8B was verified for `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, and `generation_config.json`. This covers the full token mapping, added/special tokens, merges, tokenizer processing and chat template—not just matching vocabulary size. Both model output vocabularies have size 151936, so Top-64 IDs and the full-vocabulary tail mass can be aligned directly. The 32B model config and weight index correctly differ.

## ROCm compatibility and remaining validation

The existing working MI308X image has Torch 2.10 / ROCm 7.2 and Transformers 5.2. The official 32B architecture is `Qwen3ForCausalLM` (`model_type=qwen3`), supported by this Transformers version. This is compatibility evidence, **not a completed 32B GPU load test**.

The 32B config has hidden size 5120, 64 layers, 64 query heads, 8 KV heads and head dimension 128. The 8B SDPA-math longest-prefix measurement already used ~80.8 GiB at batch 1; 32B has more weights and twice as many query heads. Therefore 32B with the same full-prefix SDPA-math implementation cannot be assumed to fit comfortably in 192 GiB. Its actual BF16 load, prefill peak, complete thinking generation and cache path need a new single-card test. Start at batch 1; do not reuse the 8B batch-2 claim. Native ROCm SDPA kernel choice or chunked prefill may require validation if math prefill does not fit. No CUDA-specific extension or Torch wheel replacement is proposed.

## Download and deployment plan after the final gate

1. Freeze the official revision above and its 17 shard hashes; fetch only those exact revision URLs, with bounded concurrent downloads and resumable partial files. Direct local Hugging Face TLS failed during this preflight; the existing proxy route successfully retrieved official metadata.
2. Verify each complete shard against official SHA-256 and size, then upload verified assets into the project's authorized `models/Qwen3-32B/<revision>/` OSS prefix. Preserve a separate 32B asset manifest; do not overwrite the 8B student manifest.
3. Reuse exact-object short-lived signed URLs for GPU downloads and OSS report uploads, with API credentials remaining in the local coordinator. The teacher loader must read its own 32B hashes/config and must not hard-code the 8B embedding dimension or student weight identity.
4. Run a new MI308X single-card BF16/SDPA batch-1 full-generation smoke and measure peak memory before selecting batch size. Then rerun the unchanged 20 diagnostic prefixes; count malformed or truncated teacher outputs in the denominator instead of replacing them.

The next expensive action remains gated on the final 20-example teacher acceptance result. Independent test data were not used.

## Authorized upgrade and completed GPU smoke

After the 8B teacher obtained 6/20 valid corrections (30%), the authorized <60% upgrade gate fired. All 17 pinned shards and seven metadata files are now available under the OSS prefix above. The manifest `manifests/teacher_qwen3_32b_assets_oss.json` contains all 24 files with official SHA-256, size and verified OSS CRC64. The remote worker verified every source SHA before upload, and local HEAD checks reconfirmed each object's size, SHA metadata and CRC. This is not mislabeled as a full local readback of all weight objects.

To avoid the slow local connection, one authorized MI308X task staged assets remotely. Its two-stream 32 MiB bandwidth probe measured 125,543,369 B/s; the first 3.96 GB shard took about 62 seconds to download/check and 44 seconds to upload/check. Existing verified metadata came from OSS. No long-lived credential was sent to the GPU. The model directory was excluded from output archives. Own local partial cache (~3.94 GB) was removed only after all assets were verified on OSS.

The 32B BF16 single-card smoke completed on the longest real 15,086-token prefix. Native math SDPA ran out of memory at 201,048,894,976 allocated bytes; the explicitly authorized PyTorch native ROCm flash backend succeeded, generating a complete 662-token answer in 75.35 seconds. Peak allocated memory was 72,504,428,544 bytes (~67.53 GiB); reserved memory was 73,607,938,048 bytes (~68.55 GiB). The output parsed normally and had no forbidden meta-word hits; semantic teacher acceptance is not implied by this compatibility smoke.

32B formal generation and future teacher logit caching must use the verified native flash backend consistently. The 8B student evaluation remains on its frozen MI308X math-SDPA baseline. A separate flash batch sizing job is underway; the 8B batch-2 result is not reused for 32B.

Evidence: `runs/diag-d5/qwen3-32b-staging/remote-smoke/retrieved/output/smoke/report.json`; task `01a23a9ca79d84649ea970084e4ba900`.


## Completed deployment update (2026-12-03)

All 17 weight shards and 7 metadata files are now verified against the pinned source and OSS CRC64, retained in `manifests/teacher_qwen3_32b_assets_oss.json`. Remote staging avoided the local bandwidth bottleneck; no long-lived credentials were uploaded.

Single-card MI308X BF16 compatibility passed. Math SDPA exhausted memory (187.24 GiB peak allocated); native ROCm Flash SDPA completed the unchanged longest 15,086-token prefix with 662 generated tokens, normal stop and parsed action. Peak allocated memory was 67.53 GiB. This is compatibility evidence, not inclusion in the formal 20-case correction gate.

Flash SDPA 128-token sizing measured batch 1/2/4/8/16 at 3.98/6.26/7.46/7.99/8.34 tokens/s. Batch 8 was the largest measured candidate within the reserved headroom criterion: 112.50 GiB measured peak and 120.24 GiB projected including growth to 4096 output tokens. Batch 16 reached about 180 GiB reserved already at 128 tokens; its longer-output stability is not established. Batch 32 was not run after batch 16 exceeded the projection threshold.

The 20-case formal correction probe was submitted as six resident shards (2/4/4/4/4/2 real examples per batch), all using the same native Flash backend. This small-probe allocation minimizes completion time within the six-card cap; it is not a claim that batch 8 has completed a full 4096-token workload. Inputs remain byte-identical to the 8B v2 probe. The 8B student evaluation backend remains math SDPA to match its frozen MI308X baseline.

Evidence: `runs/diag-d5/qwen3-32b-staging/remote-smoke/retrieved/output/smoke/report.json`, `runs/diag-d5/teacher-probe-32b-v1/batch-sizing/retrieved/output/batch/batch_report.json`, and per-shard receipts under `runs/diag-d5/teacher-probe-32b-v1/`. Formal semantic correction results remain pending.


## Variable-length batch failure and recovery

The six initial formal Flash shards all failed before producing semantic outputs. The sizing probe repeated a same-length prefix and therefore missed the non-null padding mask used by real unequal-length batches. The native ROCm Flash kernel rejected that mask. These are infrastructure failures, excluded from the correction denominator; the original 20 inputs are unchanged.

A subsequent weight-free MI308X Qwen3 test (64 query heads, 8 KV heads, head dimension 128) verified native Efficient SDPA on unequal-length left-padded inputs and eight cached decode steps, with output tokens matching the Math reference. Efficient SDPA is now undergoing real 32B/full-generation validation before expansion. The earlier Flash batch profile must not be treated as acceptance of real variable-length workloads. A padding-aware custom native-SDPA adapter is only a tested fallback candidate, not the selected production route.
