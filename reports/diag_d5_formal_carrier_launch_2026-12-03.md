# D5 formal Skill A carrier study: first-segment launch

Nine independent MI308X guaranteed-pool (`instant`) jobs were submitted for `soft_prompt`, `kv_prefix`, and `lora`, each at anchor weights 0.5, 1, and 2. These are formal first-segment jobs; their legacy bundle names contain `smoke-formalA` because the shared preparation utility requires that prefix. Submission does not establish successful execution or effectiveness.

The frozen cache index contains 262 entries: 76 individually accepted original teacher corrections (46 Skill A, 30 Skill B) and 186 accepted bare-student anchors. Skill A training selects only its 46 failure entries plus the 186 anchors. Recency diagnostic outputs are excluded. Every cache file was verified by SHA-256 against its index, and the failure membership was checked against the final acceptance manifest.

- Cache index: `runs/diag-d5/cache-datasets/final-original-v1/index.json`
- Index SHA-256: `cee10c9cd020ce7c5ac0e8d2738511167e272a4882ce940062df4d1613289f6b`
- Final failure-input SHA-256: `e62a7a6e70a84c1fefc6624e107a1feae8224477b89bd729bc2e947f32c3d654`
- Exact budgets: `configs/diag-d5-carrier-study-v1.json`
- Receipts: `runs/diag-d5/carrier-study-v1/segment1/all-receipts.json`

Each job performs only the first 10 of at most 30 optimization steps, then stops for complete 60-case development evaluation. It preserves a step-10 adapter and optimizer state for later authorized continuation. AdamW learning rates are 0.003 for soft/KV prefixes and 0.0001 for LoRA, weight decay 0.01, seed 17, native math SDPA, and gradient checkpointing. Each step draws eight failure and eight anchor samples. **Microbatch 1 is not effective batch 1:** gradient accumulation preserves those eight samples per population.

Capacity probes used the longest real sequences in the final data: 15,844 tokens for a failure and 16,911 for an anchor. All three carriers passed microbatch 1 forward/backward; reserved memory exceeded the 85% expansion guard, so larger batches were not attempted. Peak allocated/reserved bytes were:

| Carrier | Allocated | Reserved |
|---|---:|---:|
| Soft prompt | 174,249,043,968 | 187,760,115,712 |
| KV prefix | 169,972,469,248 | 200,865,218,560 |
| LoRA | 169,860,067,840 | 201,815,228,416 |

The capacity probe performs no optimizer update and does not measure training gains. The first-segment jobs use the content-based checkpoint identity fix, so subsequent jobs can resume from relocated model/cache/output paths without changing the data or training parameters. Independent-test data was not opened.

## User-directed four-GPU replacement

The user subsequently requested immediate formal four-GPU execution and waived further engineering-equivalence gating. The original nine active single-GPU attempts had no recoverable OSS state archive. They were explicitly stopped after the user was informed that restarting would discard unarchived progress. Replacement plans record `restart_step=0`, `replaces_task`, and `discarded_unarchived_progress=true`; this is not represented as checkpoint continuation. The prior LoRA 0.5 platform failure and its replacement remain in the history.

All cancelled two-/four-GPU engineering jobs were confirmed terminal before reallocating their cards. The current allowance is 12 guaranteed plus 30 elastic cards, counting submitted but not yet scheduled work. With the 12-card Text A+B development run retained, the first batch submitted seven four-GPU formal jobs: three `instant` configurations at lambda 1 and four `queuing` configurations. This requests 40 cards in total, including the retained evaluation. The remaining two formal configurations are prepared but must wait for sufficient evaluation workers to exit. Basic, shared and elastic API fields are saved separately before each pool's submissions; physical availability is not equated with requested or running card counts.

All four ranks retain microbatch 1. The trainer partitions the same globally sampled eight failure and eight anchor examples across ranks, normalizes by the global population batch, sums gradients, and only rank zero saves artifacts. It still stops at step 10 for the existing development checkpoint protocol; no independent-test data or recency targets are introduced.

### 四卡首段完成与 IPC 恢复

- soft prompt λ0.5/1/2、KV prefix λ1、LoRA λ0.5/1 的四卡首段 OSS 退出码均为 0；归档回读确认后用于第10步开发验证，不自动继续第20步。
- KV prefix λ0.5 的首个四卡任务 `01a23ba88c337d3c090c73644f4ab0af` 在初始参数 broadcast 报 `hipIpcGetMemHandle failed: invalid argument`，平台终态 failed，未完成优化步骤。仅恢复此失败组，设置 `NCCL_P2P_DISABLE=1`，保留 NCCL/RCCL 集体通信及全局8+8训练预算；该设置是绕开 P2P IPC 的运行恢复尝试，并非已确认成功。
- 恢复任务 `01a23bb7d1b5c64490c861184e719bec`；新补 KV λ2 `01a23bb7dd0f5329e7142e9141359931` 同样设置该通信环境。其余已运行6组未重启。
- 最后 LoRA λ2 `01a23bb9ba435fa8a79aab474245a0b5` 已实际提交，至此9配置均已四卡提交。每个提交批次保存 guarantee/shared/elastic 原始实时快照；shared 可见资源不等于用户授权的弹性30卡上限。
- 首批开发验证使用 soft λ1 / KV λ1 第10步真实适配器，冻结60个开发 task-seed、原首句与MI308X基线。按独立保障12卡与弹性30卡额度分批提交；未使用独立测试集。
