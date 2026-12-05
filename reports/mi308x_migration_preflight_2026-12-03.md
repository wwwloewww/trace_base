# D5 MI308X migration preflight

Read-only checks at 2026-12-03 12:10–12:12 Asia/Shanghai:

- nebula-cli 0.1.7; project `example_research_queue` is accessible.
- Queue `example_research_queue_308x`: `AMD-Instinct-MI308X-OAM`, quota 12, used 0, API available 12, backlog 0. These are quota/interface counts, not a guarantee of physical scheduling.
- Official queue configuration maps `pytorch2100`, `pytorch280`, `pytorch260`, `pytorch251` to `flighting_release_amd`. Prefer `pytorch2100`; actual compatibility passed the single-card smoke below.
- Allocated cluster `asi_zjk_hhpai_na175_05`, confirmed in the task record.
- CLI `queue get` fails with `projects.some is not a function`; `queue list`, `queue show_quota`, `project get` work. Read-only documented `/queue_config/list` supplies the image mapping.

Prepared `scripts/nebula/mi308x_smoke.py` and `scripts/nebula/run_mi308x_smoke.sh`. They install nothing, require HIP and exactly one visible MI308X, verify existing Qwen3-8B asset hashes, load BF16 through native SDPA math, perform one full-thinking synthetic FrozenSoftPrompt forward/backward/update while checking frozen backbone, and generate one bounded sampled full thinking response. Exact generated token IDs/text are retained. The synthetic gradient smoke is not a distillation training example or evidence of task gains.

API probe checks HTTPS `/models`, records status without response body or credentials. A 401/403 proves transport reachability only; authenticated permission remains unverified unless a securely injected key is available and returns 200. No key is placed in the code bundle. GPU work may retain the current local API coordinator architecture instead of exposing the API key to workers.

## Single-card smoke result

Completed at 2026-12-03 12:19:58 Asia/Shanghai, application exit code 0. Task `trace-d5-mi308x-smoke-20261203a`, task ID `01a23a1c88ff999a6588351d4216a633`, application `xdl-6b10ecae82f1`.

- Official resolved image: `hub.docker.example.invalid/mdl/mdl0.6:user_curocm720_gcc10_py3.10.13_torch2100_20260312193459_eic_aiter0111rc0_vllm0170patch8_miopen351patch0_update_hadoop_acclpatch2`.
- Runtime: Torch `2.10.0+rocm7.2.0.gitb6ee5fde`, HIP `7.2.26015`, Transformers `5.2.0`.
- Actual device: AMD Instinct MI308X, 206141652992 bytes (~192 GiB), BF16 supported.
- All frozen model/tokenizer assets passed SHA-256 verification after download from existing OSS. Transfer used short-lived, exact-object signed URLs; no long-lived OSS/API key was uploaded.
- Native `sdpa_math` forward/backward succeeded. Soft-prompt gradient norm 21.07394; prompt updated; backbone remained frozen; full-thinking synthetic target retained.
- Sampled thinking generation: 135 tokens, normal stop, complete thinking block, valid answer. Peak allocated GPU memory 19,404,800,512 bytes (~18.07 GiB). Model checks and smoke took about 44 seconds after downloads.
- Bailian returned HTTP 401 with no credential supplied: transport reachable, authenticated model access not asserted. Keep API calls in the local coordinator.
- Status and result archive returned through signed PUT to existing OSS; results downloaded with OSS CLI. Local evidence: `runs/diag-d5/mi308x/smoke-20261203a/output/smoke/report.json`, `thinking_generation.json`, and `worker.log`.

No new platform information is necessary for the working download/upload route. Shared persistent storage may improve future reuse but is not a prerequisite. The mounted-storage manual could not yet be read by the main thread.

Next: rerun 60-episode Bare-thinking baseline on MI308X, paired with future D5 MI308X results; never use historical A100 43.33% as the paired control. Independent test assets were not read.

## MI308X baseline launch

On 2026-12-03, prepared 12 independent resident workers, each assigned five disjoint episodes from the frozen D2-4 design (20 validation tasks × seeds 101/102/103). Bare Qwen3-8B thinking uses 4096 maximum new tokens, temperature 0.6, top_p 0.95, top_k 20; original frozen user openings and local API coordinator are retained. Outputs are isolated under `runs/diag-d5/mi308x/baseline-results`.

First attempt of worker 01 failed before readiness because the official image uses Python 3.10 and the shared config loader imports `tomllib`. The MI308X-only entry point now maps preinstalled `tomli==2.4.0` as `tomllib` under Python <3.11. No Torch wheel replacement. Worker 01 retry reached readiness with an exact frozen-identity match and returned a real RPC response (sequence 0, 1323 thinking tokens, normal stop, one parsed tool call), then the remaining eleven workers were submitted immediately.

Task names: `trace-d5-mi308x-base-20261203-w01-r2`, and `trace-d5-mi308x-base-20261203-w02` through `trace-d5-mi308x-base-20261203-w12`. Complete receipts and platform snapshots are in `runs/diag-d5/mi308x/baseline/all-receipts.json` and `platform-status.json`. At the first post-submission snapshot, one worker was running and eleven were queueing. These are scheduling states, not completed evaluation results.

Latest launch acceptance: all 12 workers published RPC readiness with exact frozen identity match. Three episodes completed at that check (two successes, one failure); this is partial progress, not an aggregate result. See `launch-summary.json` for timestamp.
