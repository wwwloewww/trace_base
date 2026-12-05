# TRACE capability teaching pilot · historical notes

> 历史快照。当前主线与进度见 [README](README.md) 和 [接手文档](docs/HANDOFF.md)。

Implementation follows [the execution guide](Codex执行指导_TRACE能力诊断与软提示蒸馏.md).
Independent private repository: https://code.example.invalid/example-namespace/trace_base

## Research scope

This project implements the research scheme in guide §1: diagnose missing
student capabilities, let teacher A design and revise knowledge packages, let
executor B collect demonstrations in the real task environment, and distill
those demonstrations into a frozen student's continuous soft prompt. Validate
learning gains and regressions before admitting a module. It reuses TRACE-style
capability diagnosis; it is not a full TRACE reproduction, and does not implement
TRACE synthetic training environments or GRPO. Internal-mechanism localization
from other Agent-RSI projects is not part of this guide's first-stage scope.

Soft-prompt training is an explicit method choice in guide §1, not merely an
infrastructure test or a substitute introduced during implementation. The current
GPU capacity check is a prerequisite for that method, not evidence of its research
effectiveness. No real diagnosis, demonstration-distillation comparison or
feedback-revision experiment has completed.

## Current runnable milestone

Use Python 3.12 and uv (the pinned tau2-bench release requires Python >=3.12). From the repository root:

Every project must have its own uv environment. This project's interpreter is
`trace_base/.venv/bin/python`, with system site packages disabled; never activate
or use another project's environment. Keep `pyproject.toml` and `uv.lock` in this
repository. Remote training must likewise create its own project environment,
and verify compatibility with the platform runtime before submission.

The official torch 2.6/CUDA 12.4 Rocky 9 image documents Python 3.10.
`bash scripts/prepare_aispace_environment.sh` prepares a separate Python 3.12.16
project environment using reviewed uv 0.13.7 (`TRACE_UV_BIN` if not on PATH).
It snapshots platform package metadata before/after installation and rejects
system-site-package inheritance. It never installs into the platform interpreter.
CPU environment preparation passed in task 5137392: the independent project
Python 3.12.16 environment was installed and platform package metadata remained
unchanged. The first GPU probe loaded the frozen model on L20 with CUDA 12.4,
but failed while saving the prompt. After fixes, task 5137851 passed the full
8192-position training-capacity and exact reload checks on L20. See
`manifests/capacity_probe_result_c.json`; this does not establish research gains.
The standard-library entry `scripts/aispace_environment_probe.py` performs this
CPU-only preparation check with a 900-second bootstrap deadline and a scoped OSS
return URL. Its Linux uv wheel is pinned in `manifests/uv_linux.json`. Controller
operations that sign OSS URLs additionally need `uv sync --frozen --extra
benchmark --extra training --extra infrastructure` in this project's environment.

```sh
uv sync --frozen --extra benchmark --extra training
uv run --frozen --extra benchmark --extra training python scripts/prepare_student_tokenizer.py
uv run --frozen --extra benchmark --extra training trace-base validate
uv run --frozen --extra benchmark --extra training trace-base mock --run-dir runs/offline-smoke
uv run --frozen --extra benchmark --extra training python -m unittest discover -s tests -v
```

The mock command creates a fixture diagnosis, a teaching package, a tool exchange
with a local environment, assistant-only training examples, and an explicit mock
report. Repeating it resumes the same immutable checkpoints; changing config
requires a new run directory. It makes no paid requests and does not train a model.
Results under `runs/` are intentionally excluded from Git.

The remote orchestration entry `scripts/aispace_capacity_probe.py` wraps independent
uv preparation, verified OSS model downloads and the CUDA capacity worker in a
3,600-second process-group deadline. It returns logs/results through a scoped OSS
PUT. It requires reviewed asset manifests and ephemeral read capabilities; use it
only through an audited, budget-reserved submission. Its orchestration tests pass,
but no real GPU execution is implied.

The CUDA training-capacity entry point is
`python scripts/smoke_student_training.py --output runs/cuda-capacity-001`,
using this project's environment after verified model assets are present.
Run it only in a budgeted job with an external timeout. It checks a synthetic
single microbatch at the frozen 8192-position limit, prompt gradients/update,
unchanged backbone, exact prompt/logit reload, throughput and 15% GPU-memory
headroom. It does not establish four-trajectory overfit, online inference
capacity or benchmark performance. Each invocation requires a new output path.

After `scripts/prepare_student_weights.py` has produced its complete verification
manifest, `scripts/stage_student_assets.py` rechecks the official shards, index,
tokenizer/configuration and frozen model identity, uploads missing files under
this project's revision-specific OSS prefix, and reads every remote byte back.
Existing objects are reused only after full hash verification; corruption is
rejected without overwriting the object. The final `manifests/student_assets_oss.json`
is written only when every asset passes. This controller entry needs the project's
`infrastructure` extra and existing local OSS credentials, and does not load a GPU
model or establish that remote training works.

Use the external POSIX watchdog for a potentially blocked CUDA worker, for example
from the project root (after reserving the platform job's budget):

```sh
.venv/bin/python scripts/bounded_worker.py --timeout-seconds 1800 \
  --output runs/watchdog-capacity-001 -- \
  .venv/bin/python scripts/smoke_student_training.py --output runs/cuda-capacity-001
```

The wrapper writes `worker.log` and `watchdog.json`, kills the worker process
group at timeout and on wrapper termination, and retains nonzero worker status.
Workers must not daemonize or leave their process group. The timeout does not
release platform resources: the scheduler must reconcile the actual job terminal
state and allocated GPU time, including setup and shutdown. A killed watchdog or
an uninterruptible kernel requires platform-side termination/reconciliation.

`scripts/train_student_prompt.py` connects the admitted demonstration ledger to
the trainer. It accepts an existing real ledger, persisted package/behavior stage
names, a JSON list of episode IDs, one frozen seed (17/29/43), and an output path.
It rebuilds the dataset from original episodes and the native tokenizer before
loading GPU weights; it does not trust an external dataset's readiness flag.
Step checkpoints support identity-checked resume. A completed prompt and training
report remain candidate artifacts until online validation and registration pass.
Run this entry point through the watchdog in a separately budgeted platform job.

After the worker has stopped, `scripts/archive_outputs.py --source RUN_DIR
--archive ARCHIVE.tgz` packages the explicit output files with an internal SHA-256
manifest. Run `--archive READBACK.tgz --verify` after OSS download, and separately
compare the entire archive SHA against its upload receipt. The utility uses only
the standard library and works with site packages disabled. It rejects unknown
files and links, and lists skipped `.pending`/`.lock` files. Never archive a live
writer's directory. The mock Mac-to-OSS roundtrip is recorded in
`manifests/oss_archive_roundtrip.json`. Environment probe B also uploaded its
failure report and worker log from the container; the archive was downloaded and
its internal hashes verified locally.

Execution logs default to OSS transport: platform entries upload this project's
`worker.log` and reports under the authorized `trace-base/` OSS prefix; retrieve
them with OSS CLI and verify archive hashes before reading. Task state and resource
queries continue through the platform CLI/API. Do not depend on the platform log
API's Cookie for routine log retrieval. The current environment-probe entry uploads
after exit/failure, not continuously; absence of an archive during execution does
not prove an empty log or failed task. Do not upload raw platform environment logs
or credentials. A failure before the upload handler is reached still requires
separate recovery and must not be represented as successful log archival.

`trace-base validate --real` currently fails closed: price locks and live episode
verification remain incomplete. Synthetic remote CUDA training capacity has passed. Full student weights are
locally hash-verified and all 12 OSS assets passed full readback verification. Source revisions and the
Retail split manifest are frozen.
Mock output is never an experimental score. The real TRACE formula aggregator
has unit checks, but no real diagnosis labels have been collected.

## Safety-critical implementation

- `contracts.py`: task-pool isolation, visible-field allowlist, package task IDs,
  tool-call pairing, chronological assistant-turn examples and label masking primitive.
- `storage.py`: SQLite transactions, config identity, immutable hashed stages,
  persistent per-phase and total budget reservations. Unknown usage remains reserved.
- `diagnosis.py`: coverage, applicable-only contrastive gap, 8-of-10 consistency.
  Undefined denominators are marked insufficient instead of imputed as zero.
- `records.py` and `schemas/`: strict versioned capability, package, trajectory and module contracts.
- `providers.py`: direct transport, finite retries, persistent unknown-usage reservations,
  request identity checks and successful response reuse. Requires a verified price lock.
- `retail.py`: pinned native environment/tool execution, split gating and private-context separation.
- `native_bridge.py`: official simulator prompts and full native scoring with injected,
  budgeted models and strict assertion-result validation.
- `episodes.py`: training-only dialogues, immutable journals and durable pre-evaluation
  trajectories. Repeating a completed dialogue resumes only unfinished scoring, with at
  most three evaluation attempts. Mid-dialogue interruption still requires reconciliation.
- `call_limits.py`: shared executor/simulator HTTP-attempt caps and POSIX main-thread
  request deadlines. Run concurrent episodes in separate worker processes, not threads.
- `soft_prompt.py`: frozen causal backbone, seeded non-special embedding initialization,
  input-space prompt insertion, explicit labels/masks/positions and identity-checked
  safetensors module save/load. Tiny random Qwen3 tests are engineering fixtures;
  The pinned 8B weights are now locally hash-verified; real generation and GPU
  validation remain pending.
- `tokenization.py`: hash-verified offline Qwen tokenizer loading and per-assistant
  token masks using the original chat template. Fixed Retail greeting is context only;
  every model-generated target is checked against the exact generation prefix.
- `generation.py`: greedy single-sequence decoding, one soft-prompt insertion per
  turn, incremental KV cache, optional prompt bypass, native stop tokens and strict
  tool-block parsing. Full context plus output reserve must fit before decoding.
- `training.py`: single-worker token-normalized gradient accumulation, warmup/cosine
  schedule and atomic optimizer/prompt checkpoints. Whole-batch training preserves
  global batch size; shuffled epoch tails are dropped and counted. The single-GPU
  capacity probe has a remote entry and submission controller. Its first remote
  run failed at prompt serialization; the third run passed after the byte-write
  and capacity-only dependency fixes.
  Distributed training and remote full-experiment orchestration remain incomplete.
- `student_assets.py`: rechecks official shard hashes and exact tensor-index coverage,
  matches tokenizer/model revisions to the pilot, and loads locally only into a BF16
  CUDA worker. Metadata-only manifests cannot authorize model loading.
- `demo_data.py`: admits scored training demonstrations from the immutable ledger,
  requires behavior rules stored before collection, deduplicates transcripts and
  builds student-only token samples with rejection reasons and minimum-data gates.
- `teaching.py`: teacher-A structured package generation and bounded revisions,
  selected-capability inputs, training-only task matching, explicit development
  feedback, immutable parents and unchanged revision task/behavior criteria.
- `analyst.py`: D-role capability proposals and isolated labeling rounds over
  scored training-student trajectories, evidence-index checks and TRACE aggregation.
  Missing labels never become NA; uninformative outcome pools stop before API use.
- `student_actor.py` and student episode entry: local greedy generation in native
  train_diagnose/validation episodes, with weight/template/prompt identity tracking
  and conversion to strict diagnostic trajectory records. Final-test access stays gated.
- `evaluation.py`: complete-grid paired validation, task-level bootstrap intervals,
  three-seed mean and deployment-seed regression checks. Statistical thresholds
  are distinct from final module acceptance and artifact/budget gates.
- `data_split.py`: 54/20 development split by connected scenario/entity groups;
  unchanged official 40-task test. See `reports/retail_split_audit.md` for official test overlap.
- `scripts/probe_bailian.py`: separately runnable real API connectivity probe;
  this diagnostic currently has its own receipts and is not the production budgeted provider.

Native adapter tests require the inspected official checkout at `work/upstream/tau2-bench`
at commit `768f3d8fe8528b4f32a5096f9ed008ae50f48ead`; its four Retail data files are
verified against the manifest before execution. This checkout is separate from the
locked tau2 package installed in this project's `.venv`. For a fresh checkout:

```sh
git clone https://github.com/sierra-research/tau2-bench.git work/upstream/tau2-bench
git -C work/upstream/tau2-bench checkout --detach 768f3d8fe8528b4f32a5096f9ed008ae50f48ead
uv run --frozen --extra benchmark python -m trace_base.data_split
```

Next milestones: workspace price verification, live Retail episode verification,
mid-dialogue recovery, student embedding injection/gradient checks, then the phased GPU experiment.
No notebook or old project environment is used. Public list-price estimates are recorded
separately from account-specific billing in `manifests/api_public_prices.json`.

Pinned full student weights can be prepared with
`uv run --frozen --extra training python scripts/prepare_student_weights.py`.
This downloads about 16.4 GB into ignored `work/student/Qwen3-8B`, verifies every
shard against official LFS SHA-256 metadata, and checks the tensor index exactly.
`student_weights_expected.json` is metadata only; only successful full verification
creates `student_weights.json`. Do not launch a duplicate preparation while one is running.

A single real B/simulator/judge integration episode can be run with
`scripts/run_retail_smoke.py` after supplying a verified workspace price lock.
The lock JSON must contain `status: workspace_prices_verified`, the exact
`base_url`, `checked_at`, `evidence`, and a `models` mapping keyed by configured
model names. Each tariff has integer conservative `input_micros_per_token` and
`output_micros_per_token`, a checked `source`, and `verified: true`. These fields
must represent actual verification; the public estimate file cannot substitute.
Use a training task ID, unique episode ID/report path and the shared pilot ledger.
Invoke through the external watchdog. Completed dialogue scoring can resume with
the same episode ID; unresolved mid-dialogue interruption still fails closed.
This command does not establish student performance or learning gains.

Frozen Retail source files are also archived in OSS; exact objects and full
readback hashes are in `manifests/retail_assets_oss.json`.
`scripts/download_retail_assets.py --urls PRIVATE_URL_FILE --checkout CHECKOUT`
restores the original adapter directory layout from scoped GET URLs, checking the
frozen source/split identities and every file hash. Keep URL files outside output
archives. The local restore and native-adapter initialization were verified in
`manifests/retail_worker_restore.json`; task-pool and hidden-context guards still
apply, and this check produced no benchmark score.

Demand identity/status can be checked without the web form:

```sh
.venv/bin/python scripts/query_aispace_demand.py --output work/demand-cli-verified.json
```

This read-only command uses the existing manually imported tasks authentication.
It verifies internal ID 11021 against demand 89232530 and does not query or change
GPU quota. Fission quota API access remains separately unverified.

L20 synthetic cached inference also passed for both baseline and prompt paths at
7,168 input positions plus 1,024 generated tokens. Peak reserved memory was
20,851,982,336 bytes; see `manifests/inference_probe_result_a.json`. This does not
validate native online task execution or capacity on other GPU types.

API pricing policy (2026-11-27 user override): workspace tariff verification and
monetary caps no longer block execution. Pass `--prices
manifests/api_unpriced_authorization.json` to real entry points. API/token usage
is still recorded with finite operational limits; monetary totals are null
(unknown), never a claim of free use. Earlier verified-price instructions describe
the optional priced mode. GPU budgets remain unchanged.

The bare-student online integration entry is `scripts/run_student_smoke.py`.
It accepts only training-diagnosis tasks, loads verified frozen CUDA weights,
disables the soft prompt, and uses the native greedy student actor with the real
simulator/judge. Run only within a separately budgeted, watchdog-bounded GPU job.
The API credential must already be supplied through the configured environment
variable; it is never a CLI argument or artifact. Reports include a strict
student trajectory with episode-scoped API usage and nullable unknown cost.
This entry has not yet been validated in a remote native online episode.

Student mailbox transport is implemented in `student_rpc.py` and
`student_mailbox.py`: exact-object signed OSS URLs, request/response identity
checks, bounded polling and no automatic replay after an uncertain request.
A real OSS roundtrip with an explicitly fake actor passed; evidence is
`manifests/student_rpc_transport.json`. No API credential was transferred.
Protocol 2 adds an explicit stop acknowledgement and distinguishes invalid student
actions from infrastructure failures. `scripts/run_student_rpc_worker.py` loads
the bare student and serves at most 40 generations plus one stop request, with a
20-minute serving deadline and a 3-minute idle timeout. Scoped URL files must stay
outside archived output. Use an external watchdog for model load and CUDA stalls.
`run_student_smoke.py --remote-run-id ... --mailbox ... --student-identity ...`
keeps simulator/judge calls and the API credential on the Mac and closes the
remote student on exit. `--ready-url-file` waits for model loading and verifies
the complete expected identity before starting the episode deadline.
The transport, episode, budget and archive tests pass (23 total).
`manifests/student_rpc_transport_v2.json` records a real OSS roundtrip for ready,
generate and stop, using an explicitly fake actor; this is not GPU evidence.

`submit_capacity_probe.py --mode student --controller-dir work/PRIVATE_SESSION`
prepares or submits `aispace_student_rpc.py` using the same verified environment,
model assets and 3600-second process watchdog. The controller directory contains
0600 scoped mailbox/readiness URLs and the expected student identity; never
archive it. Pass its `mailbox.json`, `ready-url.txt` and `student-identity.json`
to the coordinator's corresponding options. Student tasks use the diagnosis
budget because they collect bare-student training-diagnosis trajectories;
earlier capacity checks retain their conservative smoke-budget reservations.
One GPU serves the first end-to-end session; independent episodes can be
parallelized after this entry is verified. Task logs/results go to the existing
`capacity-probes/` OSS archive prefix and must be read back through OSS CLI.
The new CUDA entry is not submitted yet: the latest live-resource query returned
an authentication redirect, and the manual resources refresh is pending.

The complete bare-student diagnosis schedule is frozen in
`manifests/diagnosis_bare_schedule_v1.json`: 54 training tasks × seeds
101/102/103 = 162 episodes. It is a plan, not collected trajectory evidence.
`scripts/prepare_diagnosis.py` checks the frozen split/config identities and
generates this schedule; `run_student_smoke.py --seed` supports each scheduled
seed and accounts simulator/judge calls to diagnosis. D discovery uses 0.7 and
independent labeling uses the guide's fixed 0.2; the former shared-temperature
implementation was corrected before collecting any real diagnosis labels.

After the first real 3090 batch, the Mac coordinator uses OSS CLI for mailbox
requests and readiness reads; GPU workers retain exact-object signed URLs.
`manifests/student_rpc_cli_transport.json` records a successful real OSS
ready/generate/stop exchange with a fake actor. This repairs the transport path
but does not establish a completed native diagnosis episode. The first real
student reached six successful turns before its next input plus output reserve
exceeded 8192; the seven other started workers published matching identities but
processed no generation requests. Their original controller failures were
masked by cleanup failures, so the exact initial exception is not recoverable.

After capability selection and A's package generation, use
`run_retail_smoke.py --package-stage teaching:PACKAGE_ID:v1:package --seed 101
--phase diagnosis --config configs/pilot_16k.toml --ledger runs/pilot16k/state.sqlite`
with the required task, episode, price-policy and output arguments. B reads the
persisted real package and executes in the same native Retail environment.
Its output is still an unadmitted episode: success and frozen behavior checks
must pass before building training data. No real teaching package has yet been
generated from the unfinished diagnosis schedule.

`scripts/run_teaching_package.py` connects selected capabilities to A. It builds
task cards from each training task's observed initial user request (seed 101)
and native tool names, without passing hidden task scenarios or expected answers.
These cards describe the observed initial request, not the complete hidden task.
The entry accepts an existing parent stage and bounded feedback for revisions;
its 64K conservative input admission accommodates the 54-task card set. It has
not yet been run against A because capability selection is still pending.
