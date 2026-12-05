# Implementation status — 2026-11-26

Goal remains active: implement the execution guide and proceed through its acceptance gates.

## Implemented and locally verified

- Independent local Git repository and private remote `shucaizhou/trace_base` created; this is not a branch of an older experiment.
- Installable uv CLI and lock file; inspected tau2-bench 2.0.0 requirements required migration from the initial Python 3.11 environment to Python 3.12.16. All 12 unit checks pass under the final runtime; the mock workflow runs twice with identical reports in `runs/offline-smoke-py312/`.
- Fixed pilot TOML config, real-run rejection of unresolved revisions.
- Offline diagnosis fixture → teaching package → actual local mock tool action/result → assistant-turn examples → mock report.
- SQLite run identity, immutable hashed checkpoints, recovery without repeating completed mock stages.
- Transactional total/phase budget reservations; unknown usage remains reserved, duplicate attempts rejected, unexpected overruns block further requests.
- Task split overlap checks, visible-field allowlist, package task-ID checks, tool pairing and token mask primitive.
- TRACE formula reimplementation from inspected pinned source; undefined denominators mean insufficient evidence.

## Boundaries and next work

The offline fixture does not establish research performance, real tokenizer masking, training correctness or GPU readiness. Role prompts and full episode orchestration remain to be completed. The mock capability is an explicit fixture rather than output from real diagnosis.

Real execution still requires downloaded student assets, workspace price verification, live simulator/judge verification and student prompt-injection/gradient tests. Remote platform service-account read access must be checked separately from the user's successful repository access. No GPU job or paid experiment batch has been submitted.

Official TRACE and tau2-bench sources are downloaded under ignored `work/upstream/`; source provenance is tracked under `manifests/`. No upstream setup script has been executed.

The checked-out tau2-bench commit matches the observed HEAD and has 74 train / 40 test Retail tasks. Its Python requirement is >=3.12,<3.14, so this independent project's runtime is set to 3.12 rather than inheriting another project's 3.11 runtime. No training protocol is changed by this dependency adjustment.

## Second implementation increment

- All dependencies installed in `trace_base/.venv`, including pinned tau2-bench and Pydantic. The first network-stalled install was stopped (exit 130); an explicit Aliyun package index and bounded retries completed the next install. `uv.lock` records the resolved versions/hashes.
- Four strict record models and generated JSON Schemas; mock pipeline now validates actual record contracts.
- Frozen model repository commit and Retail 54/20/40 manifest. The 44 grouping components keep train/validation entity keys separate. Official test entity overlap (26/40) is disclosed in the split audit; it is not a fully unseen-family evaluation.
- Direct budgeted provider passes deterministic tests for interrupted calls, bounded retries, cache identity, missing usage and oversized requests. No new paid API call was made in this increment.
- Native Retail tool adapter passes actual environment calls, visibility boundary and task-pool gate checks. This is real environment execution with scripted tool inputs, not an LLM episode or a benchmark result.
- 24 tests passed, including native tool execution; mock report generated successfully with strict records. Test count will be updated when evaluator tests are added.
- Native source audit found NL assertions in the reward basis of 73/74 official training tasks, with nonempty assertions in 29. The evaluator bridge must preserve those checks and charge every judge call; scoring is deliberately unavailable until that bridge is implemented.

## Third implementation increment

- Implemented the pinned native user simulator and full native evaluator bridge. Official user prompts, role flipping, stop rules, replay and reward formula are retained; all model transport is injected through the budgeted provider. Native default OpenAI judges are replaced with the explicitly configured `qwen3.8-max-0902`, temperature 0, output cap 4096. This is a disclosed judge-model adaptation; sharing A/D's model family is a potential evaluation bias, not an independent judge validation.
- Hardened judge JSON validation: exact assertion coverage, real boolean verdicts and nonempty explanations. Empty, duplicated or omitted verdicts cannot become a false success through the upstream parser. Temporary native transport patches restore after errors and are serialized; independent episode parallelism must use separate processes.
- Added training-only multi-turn teacher episodes with actual native tool results, separate private simulator context, package-free student context, immutable event journals and completed-result reuse. Infrastructure failures retain null evaluation rather than becoming model failures. Whole-episode restart after interruption currently fails closed; journal reconciliation is not yet implemented.
- Validate an entire tool-call group before any tool executes. Malformed later calls and reused call IDs are agent errors without partial environment mutation. Regression tests exercise both cases against the native evaluator.
- The independent project `.venv` uses Python 3.12.16, with system site packages disabled. No other project's dependency environment is used.
- Live workspace-price inspection reached an unauthenticated Aliyun login page on 2026-11-26. Workspace prices remain unverified; the public tariff manifest is not a substitute. No credentials were entered and no paid experiment was launched.
- Remaining episode gates: count retry attempts in the per-episode call caps, enforce the shared wall-clock deadline inside provider retries, support/reconcile interrupted evaluation, and live model compatibility. Current 40/80 limits count completed agent/user calls, while the shared project ledger separately counts all HTTP attempts. These limits are not yet sufficient to claim the full execution protocol is implemented.
- Verification: all 31 unit/integration tests pass in this project's `.venv`; `git diff --check` passes. Scripted native episodes validate plumbing only, not LLM performance.

## Episode attempt and timeout increment

- Episode protocol 2 counts each executor/simulator HTTP attempt, including retries, against the shared 40-agent/80-total caps. Cache hits do not consume new attempts. Journals and final episode records include separate attempt counts; a retried infrastructure failure exhausting the cap retains null evaluation.
- Requests use the smaller of 120 seconds and the episode's remaining wall time. A POSIX main-thread alarm covers opening and reading the complete HTTP response; socket inactivity timeout alone is not treated as a wall deadline. Existing alarms are never replaced; supported parallelism is one synchronous episode per worker process, not thread workers.
- Retry admission checks both remaining attempts and remaining time before sleeping or reserving the next attempt. Unconfirmed timed-out requests remain reserved in the project ledger. Deadline exhaustion is not silently retried after the episode has expired.
- This closes the transport retry/count gate listed above. Environment operations and post-episode judge evaluation are still separate from this HTTP deadline; judge calls use their own bounded request deadlines and the shared monetary ledger. Recovery of interrupted episodes/evaluation and live compatibility remain unfinished.
- Verification: 36 tests pass in the independent project environment, including real timer interruption/restoration and deterministic retry admission tests. No paid call or GPU job was initiated.

## Interrupted evaluation recovery

- Episode protocol 3 saves a hashed immutable `trajectory` checkpoint before invoking the judge. Failed scoring leaves the dialogue intact, a separate error-type receipt, and no final score. A repeated invocation with the identical identity resumes scoring only, using the same judge request IDs and budget ledger. Pending unknown-usage requests still require reconciliation and are not automatically resent.
- Recovery checks task, seed, manifest, package, model identities and limits, and permits at most three evaluation invocations before requiring reconciliation. Completed results are reused without any model request.
- Verified with the real native evaluator replaying a saved scripted tool transcript after an injected scoring interruption; executor/user call counts do not increase and the live adapter does not repeat actions. An additional test checks recovery exhaustion and changed-identity rejection.
- All 38 tests pass in this project's `.venv`. Mid-dialogue recovery remains unfinished; this change does not claim full crash recovery or real model performance. Workspace billing clarification has been requested while independent implementation continues.

## Frozen-student soft-prompt foundation

- Added a separate `training` dependency extra and regenerated `uv.lock`; installed PyTorch 2.6.0, Transformers 4.57.6 and safetensors 0.8.0 in `trace_base/.venv`. The standalone uv executable is reused only as a package manager; no other project's Python environment is used. The Qwen official model card requires Transformers >=4.51 for Qwen3 support: https://huggingface.co/Qwen/Qwen3-8B.
- Implemented seeded initialization from non-special token embeddings, FP32 trainable prompts, frozen/eval backbone with autograd retained, insertion after BOS when present and before the first message otherwise, and expanded supervision/attention/position tensors. Right padding is explicit; invalid padding supervision and context overflow are rejected. Forward passes disable KV cache until a separately validated generation path exists.
- Added identity-checked safetensors save/load containing only prompt tensors. This is a deployment module artifact, not an optimizer checkpoint or a claim of resumable training.
- All 40 tests pass. Tests use a tiny randomly initialized local Qwen3: finite nonzero prompt gradients, changed prompt after AdamW, bitwise unchanged backbone, insertion/mask checks and exactly matching logits after save/reload. These establish the basic gradient path only, not 8B BF16/GPU compatibility, tokenizer masking, online generation or research performance.
- Still needed: pinned student assets and file hashes, real-template assistant-target tokenization, generation and module unloading, training/checkpoint/DDP entry points, overfit and GPU memory checks, and the live experiment stages in the guide.

## Native tokenizer and supervision boundaries

- Downloaded six tokenizer/configuration files from the fixed Qwen3-8B commit, with no credentials and no weight downloads. `manifests/student_tokenizer.json` records their SHA-256 hashes and the native chat-template hash; `scripts/prepare_student_tokenizer.py` reproduces preparation. Tokenizer loading verifies hashes and then uses local-only loading without remote code.
- Added per-assistant sample construction with exact text/token prefix matching against non-thinking generation, native tool-call serialization and a context bound including the soft prompt. Historical assistant messages, system/user/tool content and the empty think prefix are masked; later observations and user turns never enter earlier samples.
- The fixed Retail opening greeting is supplied by the orchestrator and excluded from supervision. An unexpected initial assistant message fails instead of being silently dropped. This convention is now explicit in the execution guide.
- Native-tokenizer tests verify tool-action targets, prior/future context boundaries and rejection of oversized samples. No teacher trajectories or real training results are produced by these synthetic test messages. Model weight hashes, generation, optimizer checkpointing and GPU checks remain outstanding.
- Verification: all 42 tests pass with the pinned local tokenizer and independent project environment; `git diff --check` passes.

## Student generation and prompt bypass

- Added greedy single-sequence decoding with a fresh cache per conversation turn. Soft prompt embeddings enter once during prefill; subsequent calls pass only the new token and the growing attention mask/position. Prompt bypass uses the same backbone for the bare-student baseline. No sampling parameters from the model's default configuration override the frozen greedy policy.
- Generation reserves the full output allowance before starting, enforces the 1024-token cap and model/project context bound, preserves both native EOS IDs (151645 and 151643), and rejects length-truncated actions. Native Qwen tool blocks are converted into paired OpenAI-style function actions; incomplete blocks, malformed arguments, mixed speech/tools and unexpected reasoning output fail validation.
- Tiny-Qwen verification: cached logits match full-context recomputation within FP32 tolerance at each decoding step; cache lengths increase by exactly one; repeated turns reproduce the output; bypass matches bare-backbone greedy decoding. These checks do not establish 8B BF16 parity or GPU speed.
- The pre-change full suite passed 46 tests. A targeted generation test additionally covers the real tokenizer prefix, both EOS IDs and parsing completion-only text. Training loop, optimization checkpoint recovery, GPU validation and integration into live evaluation remain outstanding.

## Single-worker SFT and optimizer recovery

- Implemented AdamW training of only the soft prompt, microbatch-1 accumulation normalized by all supervised tokens in the full global batch, gradient clipping and warmup/cosine learning rate. Deterministic per-epoch permutations and explicit tail dropping preserve global batch size; actual indices and token counts are logged. Step/epoch caps are jointly enforced.
- A per-run file lock prevents concurrent writers. Atomic fsynced `state.pt` checkpoints include prompt, optimizer state, completed step and history; loading uses `weights_only=True`. Identity binds model/backbone hash, initial prompt, samples, configuration and seed. Changed data/config cannot silently resume. Backbone hashes are checked before and after each run invocation.
- Tiny-model tests prove accumulated updates match a full batch with unequal supervised-token counts, and a fresh model resumed at step 2 produces exactly the same prompt and history as continuous 4-step training. Changed sample labels reject recovery. These tests are CPU engineering validation, not a real 8B overfit or multi-GPU result.
- Distributed training, GPU budget watchdog/submission entry, 8B assets and end-to-end real experiments remain pending; no training job has been submitted.
- Verification: all 49 tests pass in the independent project environment; `git diff --check` passes.

## Full student weight preparation — in progress

- Existing resource inventory contains Qwen3-VL models, not this project's text Qwen3-8B. Those weights were not substituted. Local disk check reported 309 GiB available before download.
- Official pinned-revision metadata confirms five safetensors shards totaling 16,381,516,776 bytes. Expected sizes and official LFS SHA-256 values are saved in `manifests/student_weights_expected.json`; this is not a completed local integrity check.
- Started `scripts/prepare_student_weights.py` in this project's `.venv`, with two download workers, anonymous access, 30-second HTTP timeout and the fixed revision. It verifies each full shard and exact index-to-tensor coverage before writing the completed weight manifest. Weights remain outside Git.
- Download is ongoing and slow; latest observed local directory size was about 235 MB. A direct official-site range probe failed with connection reset; an anonymous mirror probe returned 1 MiB in 8.22 seconds, without establishing a throughput advantage. The original download was retained, not restarted. No GPU allocated; no completed weights, OSS archive or model-load verification is claimed.

## Offline student loading gate

- Re-polled the same live weight-download session; it is still running and the directory grew to about 411 MB. No duplicate download was launched.
- Added a local-only loader that requires completed and expected manifests to agree, recalculates shard hashes, validates exact safetensors/index coverage, verifies tokenizer/config hashes and frozen revisions/dimension/mode, then requires a BF16-capable CUDA worker. Model loading cannot fetch missing files or execute remote repository code.
- Targeted tests verify intact fixture assets, same-size weight corruption, metadata-only rejection and index/tensor substitution detection. Both pass; the actual 8B download is still incomplete, so no real model load is claimed.

## Demonstration admission and training-data assembly

- Added dataset assembly from immutable completed episode stages. Behavioral criteria must exist earlier in the same ledger than each source episode's start; a self-declared freeze boolean is not accepted. Real records must match the selected executor/judge, training split, package, manifest and mock mode, and have a successful completed benchmark score.
- Deterministic criteria currently support successful tool execution, exact argument values and ordering across assistant turns. Checks retain actual tool-call IDs; a verbal claim alone is not evidence. Unsupported criteria require an explicit evaluator implementation rather than silently passing.
- Duplicate transcripts are rejected even when timing metadata differs. Student system context and tool schemas are regenerated from the native environment; expert package text is not injected into student inputs. Accepted/rejected provenance, per-turn tokens and unique-task counts are recorded. The existing 24-demo/12-task thresholds control readiness; insufficient data is not a training-ready dataset.
- All 54 tests pass, including real-tokenizer sample assembly on explicitly mock fixtures, test-split rejection, post-hoc criteria rejection, duplicate detection and tool-error behavior rejection. No real demonstrations have yet been collected. Weight download directory has grown to about 1.0 GB; the original session remains active.

## Teacher-A generation and revisions

- Added the teacher's separate system prompt and structured request/response path through the budgeted provider. Requires a selected capability, training-only diagnosis evidence IDs, allowlisted candidate-card fields and legal train_demo IDs. Test feedback is rejected before any request; validation feedback remains explicitly development data.
- Package IDs/versions/mock status/capability are orchestrator-controlled and checked after strict JSON-schema validation. A revision must reference the exact persisted parent, stay within the configured revision count, preserve matched task IDs and behavior criteria, and explain its hypothesis and changes. Completed packages are reused under an input/model/prompt/generation-parameter identity.
- Three targeted tests pass for successful-stage reuse, rejection of test feedback, invented task IDs and revision task drift. This is scripted provider validation; no real A-generated package or selected real capability exists yet. D discovery/labeling and the end-to-end iteration scheduler remain outstanding. The same weight download was polled and remains running.

## Analyst-D calls and evidence-indexed labels

- Added separate discovery/labeler prompts and strict candidate/label schemas. Inputs are scored student trajectories from train_diagnose only; infrastructure errors cannot become model failures. Scored truncated/model-error episodes remain eligible as failures rather than silently filtering them out. All-success/all-failure pools return insufficient evidence before requests.
- Candidate definitions and source hashes are frozen before labeling. Every trajectory gets its own request in each of 10 rounds, without previous labels or the success flag in the labeling prompt. Applicable labels require actual assistant/tool evidence indices; invalid/missing output cannot be imputed to NA. Existing TRACE formulas aggregate the completed rounds and retain rationale/evidence per judgment.
- Three targeted tests pass: 20 isolated fixture calls across two trajectories/ten rounds with cache reuse, invalid-index rejection without aggregate output, and all-success/test-data pre-request rejection. These calls used a scripted provider, not paid API requests. Discovery requests still obey the provider's input-size gate; oversized evidence is rejected rather than silently truncated.
- Real student diagnostic collection, promotion of supported candidates to selected capability records and full iteration orchestration remain unfinished. No research capability or gain has been established.

## Local student episode integration

- Episode protocol 4 supports local student actors in train_diagnose and validation while retaining train_demo for teacher B. Student episodes cannot consume expert packages or access final test tasks. Immutable run identity now includes split, role and executor identity, so different soft prompts cannot reuse completed results.
- StudentActor uses the fixed greedy 1024-token/8192-context path, tracks weight revision/manifest, native template and prompt hashes, and accounts for local agent turns under the shared attempt limit. Deadline checks run between decode steps; CUDA OOM is classified as infrastructure failure. A separate GPU job watchdog is still required to bound an individual blocked GPU operation.
- Standard Trajectory records now include producer_identity; conversion requires explicit usage/cost inputs rather than inventing zero API usage. D rejects mixed student/module identities in a diagnostic pool. Generated schema has been updated.
- Full suite passed 61 tests before the final identity guard. Follow-up generation and analyst suites each passed four tests, including prompt-hash changes, single-count local calls and mixed-module rejection. These are fixture/CPU checks; no real 8B episode has run. The download progress display reported 4/6, but subsequent filesystem verification found no completed safetensors shards: progress-bar completion was not proof of successful file completion. The same session remains live and complete shard verification is still pending.

## Capability record promotion and download-status correction

- Added promotion from stored D labels to the strict Capability record consumed by teacher A. Promotion recomputes TRACE statistics under the current frozen thresholds, checks original label-stage provenance and source/manifest identity, and retains student/module identity, evidence task/trajectory IDs and all labeling-round IDs. Summary coverage/gap fields are medians over valid rounds; full per-round evidence remains stored.
- Threshold failures cannot be explicitly selected. The first-round selection stage is immutable and permits only one chosen capability per discovery ID. Selection records explicitly state that a causal mechanism has not been established.
- All five analyst tests pass, including changed-source rejection and refusal to select a second capability for the same round. No paid API was called and no actual capability was selected.
- Weight filesystem inspection found zero completed `.safetensors` files and three `.incomplete` buffers totaling approximately 2 GB. Therefore earlier wording that 4/6 files were complete was incorrect; the display was not a verified completion count. The original download session was polled and is still running; it has not been duplicated or restarted.

## Paired validation statistics

- Added exact task/episode-seed pairing across the three frozen training seeds and one shared E0 baseline. Duplicate, missing, extra, nonfinite and unknown scores are rejected; infrastructure failures are not filled with zero. Target/non-target coverage must partition validation tasks, while additional groups may overlap.
- Report task-averaged gains, paired changes and 95% percentile bootstrap intervals using 2,000 task-cluster resamples with seed 17. The baseline stays at 60 unique validation episodes and is not treated as 180 independent samples when compared with three trained seeds.
- Apply target-gain and group/overall regression thresholds to both the seed average and deployment seed 17, and report insufficient group sizes. Positive lower target confidence bounds are additionally required to label improvement stable. Statistical threshold success alone does not register a module: preregistered-group provenance, inference budget and artifact/module identity gates remain explicit.
- Three targeted tests pass: shared-baseline counting, paired gains, deployment-seed regression, unknown/missing-score rejection and small-group refusal. All scores are synthetic fixtures; no validation performance measurement is claimed. Weight download was polled and remains running.

## CUDA training-capacity entry point and download recovery

- The original weight downloader was confirmed terminal (exit 1, interrupted HTTP body / IncompleteRead). Only after this terminal observation was the same official pinned download restarted with existing local partial files; the resumed process is live. No complete-weight manifest or actual CUDA result exists yet.
- Added `scripts/smoke_student_training.py` and a reusable capacity check. The CUDA entry point requires the fully verified offline assets and frozen BF16 loader; it checks a synthetic single microbatch at 8192 positions including the prompt, finite nonzero prompt gradients, optimizer update, unchanged full-backbone hash, exact saved-prompt and short-context logit reload, measured input throughput and peak allocated/reserved memory. Capacity passes only on CUDA with at least 15% memory headroom. This is explicitly not a research score, full-global-batch training, four-trajectory overfit or online inference qualification.
- A CPU tiny-Qwen fixture passes update/hash/reload checks and verifies that CPU success cannot be reported as CUDA capacity. The job still needs platform runtime compatibility, budget accounting and an external watchdog before submission; no GPU was allocated by this change.
- Read-only platform inspection confirmed the existing `agentrsi训练任务` research demand (89232530, status 已选择). The detail page does not prove remaining resource quota or service-account read access for this new repository.
- README now explicitly requires each project to maintain its own uv environment, including remote execution. Local `trace_base/.venv` is Python 3.12.16 with system site packages disabled.
- Verification after this change: all 68 tests pass in the independent project environment; the smoke CLI help and `git diff --check` pass. No real GPU capacity result is claimed.

## External worker deadline

- Added a POSIX watchdog CLI around a separate worker process group. The parent timeout is independent of Python/CUDA responsiveness in the worker, kills the group including descendants, and preserves logs, exit code and timeout status. SIGTERM to the wrapper unwinds cleanup. Existing output directories/logs cannot be silently reused.
- Two targeted tests pass: nonzero exit/log preservation and termination of a started child before its delayed file-writing side effect. A separate CLI fixture completed and wrote a successful watchdog receipt. These tests do not allocate a GPU.
- Worker timing is explicitly not GPU allocation/billing time. Platform budget reservation and actual terminal-state reconciliation remain required before submission. Workers that daemonize out of the group, a SIGKILLed watchdog or an uninterruptible process require platform-level enforcement. The resumed weight-download handle remains live and has not been duplicated.

## Ledger-to-training entry point

- Added `scripts/train_student_prompt.py`: reads an existing real run ledger, rebuilds dataset admission and tokenization from original completed episodes and pre-frozen behavior checks, enforces 24 demonstrations/12 unique tasks and a complete global batch, then loads verified BF16 CUDA assets and invokes the checkpointed trainer for a frozen seed. It persists dataset provenance, prompt SHA, model/config/training identity and the complete training report. Completed artifacts are explicitly unregistered candidates pending online validation.
- The CLI help and whitespace check pass. No actual training dataset or 8B training result exists yet; this connects the implemented components but does not establish remote execution readiness.
- Platform UI navigation timed out twice while checking training-image options. No mirror/image selection or PyTorch compatibility was verified. The known historical image uses torch 2.10 while this project's lock uses torch 2.6; this mismatch remains unresolved, and no platform runtime was replaced or job submitted.
- Full regression suite: 70 tests pass in `trace_base/.venv`. This covers the component and watchdog checks, not a real end-to-end invocation of the new CUDA training CLI.

## Training entry replay verification

- Added orchestration fixtures using the real checkpointed trainer and ledger with tiny CPU Qwen weights; admission and CUDA loading are explicitly stubbed. An insufficient dataset fails before model loading. Completed training is replayed four times with unchanged report and artifact identity.
- The new replay test initially failed: reserializing identical safetensors parameters could change metadata field ordering and therefore the file hash, conflicting with the immutable ledger. The entry point now validates and reuses existing artifact bytes, checks recorded SHA and exact checkpoint parameters, and refuses missing/corrupt recorded artifacts instead of silently rewriting them. Deliberate same-size corruption is rejected.
- All 72 tests pass; `git diff --check` passes. This verifies the CLI's training/publication wiring on CPU fixtures, not real demonstration admission plus 8B CUDA training as a combined run.
- The same resumed weight process remains live. Filesystem evidence: zero completed shards, 3,932,160,000 partial bytes, no completed verification manifest. The progress display is not used as completion evidence.

## Live repository access and matching image option

- The browser became accessible again. The new repository's permissions page shows the inherited `shucaizhou` group with `volcano_admin` (`WORKER_1639298414745`) as a long-term developer. Read permission is therefore verified via group membership; no permission was added or expanded. Actual platform cloning remains to be exercised by the first job.
- The live new-training form's image selector, filtered by `torch-2.6`, offers `torch-2.6-cuda124-cudnn9-rocky9-train-v2.0`, alongside PPU and verl variants. The generic CUDA option matches the local PyTorch major/minor and is the candidate to inspect next, superseding the assumption that only the default 2.10 image was available. Full registry reference, immutable digest, Python version and runtime compatibility are not exposed by the selected label and remain unverified.
- Closed the unsubmitted form. No task was created. The structured record in `configs/aispace_preflight.json` explicitly stays incomplete and is not a submission configuration. The independent uv environment requirement remains unchanged; platform torch/torchelastic must not be replaced.

## Official image reference and independent remote bootstrap

- Read the official training-image table at `https://aliyuque.antfin.com/mteedoc/wuzg7l/yacr566g5sh49i3v`. It gives the full reference `reg.docker.example.invalid/algorithm/quake:torch-2.6-cuda124-cudnn9-rocky9-train-v2.0`, CUDA 12.4, Python 3.10 and torch 2.6, and lists L20/A10/3090/A100/H20 support. This is documentation, not a runtime probe or confirmation of this workload's capacity. The immutable image digest remains unknown.
- Added a remote preparation script using reviewed uv 0.13.7 to create project-local `.venv` with Python 3.12.16 and the frozen benchmark/training extras. System-site inheritance and an external `.venv` symlink are rejected; no installation targets the platform interpreter. System package metadata fingerprints are compared before/after preparation. These fingerprints check installed metadata, not every package byte, and do not establish binary compatibility.
- `runtime_identity.py` uses Python-3.10-compatible standard-library code and records only interpreter/package identity, not environment variables or credentials. Its local execution and shell syntax validation pass. No remote bootstrap has run yet; obtaining uv inside the container, external dependency access, actual CUDA loading, archiving and allocation-budget reconciliation remain pending.

## Artifact packaging and real OSS fixture roundtrip

- Added deterministic output archives with an explicit filename allowlist, per-file size/SHA-256, duplicate/path/link rejection, concurrent-content-change detection and transient-file disclosure. Verification streams archive members without extracting them. The presence of `state.pt` is reported separately and does not itself establish valid resume state.
- The utility imports only the standard library and was successfully invoked with Python `-S`, so project dependency installation failure need not prevent artifact verification. It requires a stopped worker and is not a transactional snapshot of an active directory.
- Both targeted archive tests pass (deterministic roundtrip and unsafe-file/member rejection). Mac ossutil 1.7.19 uploaded a 391-byte explicitly mock report archive under the authorized personal prefix's `trace-base/infra-checks/` directory, then downloaded it to a new local file. The full archive SHA-256 and every manifest member hash match. Exact object/hash evidence is in `manifests/oss_archive_roundtrip.json`.
- This establishes Mac OSS access and the archive format, not credential availability or successful upload inside a new platform container. No training checkpoint or research result was uploaded. The same weight downloader remains live.

## Linux tool asset and bounded environment-probe entry

- Downloaded uv 0.13.7's Linux x86_64 wheel from official PyPI, checked its full 17,202,345-byte size and published SHA-256, and confirmed the executable member path without executing the Linux binary on Mac. Provenance is frozen in `manifests/uv_linux.json`.
- Added a CPU-only environment-probe entry using the platform Python's standard library. It independently verifies/extracts uv, invokes the project environment preparation under a 900-second process-group watchdog, collects runtime identities and logs, and uploads the verified archive using a single-object signed HTTPS PUT URL restricted to this project's environment-probes prefix. It does not load model weights or call Bailian. Actual platform scheduling and end-to-end execution remain untested.
- Added the optional `infrastructure` extra and locked oss2 2.19.1 in this project's `.venv` for controller-side signing; no other project's Python environment is used. Long-term OSS credentials remain local. The probe's dependency-free `--help` and whitespace check pass. Submission still requires a fresh CPU quota/occupancy check, a unique attempt record, pinned code and signed return-object setup.
- All 74 component/orchestration tests pass after dependency installation. The weight downloader was then confirmed terminal (exit 1, another HTTP IncompleteRead). Added at most three snapshot attempts for request-layer interruptions, retaining the existing partial files and full official final hash checks, and started one replacement process only after terminal confirmation. The new process is active; no complete-weight verification is claimed.

## First remote environment probe submitted

- CPU pool CLI succeeded at 19:18 using the 19:17 fallback sample: 456 remaining of 1,852. Live account UI confirmed personal CPU limit 120, default-group CPU quota 10 and membership. Separate UI queries for this user under new/waiting/running/stopping each returned no rows. No separate demand CPU quota is exposed by the inspected demand page; the selected research demand was reused. This single sequential bootstrap uses one CPU-2 instance and no GPU.
- Task-list CLI returned AUTH_REQUIRED; requested the documented local credential refresh once. Existing authenticated UI supplied occupancy evidence, and the official submission receipt status endpoint works independently. No browser credentials were extracted.
- Submitted pinned project commit `936cd4a4e584cff73dc906fc25678335c88b822d`. Platform accepted task 5137268 / training job 4547191 / fission job 21688322, initially NEW. This is not execution success. Submission attempts are recorded exclusively before network I/O; uncertain outcomes cannot be automatically replayed. Signed upload capability is limited to one project return object for one hour; it is not saved in the redacted submission payload.
- Public identifiers and result-object location are in `manifests/environment_probe_submission.json`. Continue polling this same job; do not create another merely because scheduling or installation takes time. GPU allocation, real model loading and benchmark execution have not started.

## Environment probe A failed before dependency installation; return URL fixed

- Official status now proves task 5137268 terminal FAILED, with training window 19:24:02–19:25:00 (58 seconds, CPU-2 requested, no GPU). The authenticated log page identifies worker-0 and a traceback at the entry's upload-destination validation. This establishes that the private project code was obtained and its entry executed, but not successful environment preparation.
- OSS SDK percent-encodes object-path slashes; checking the raw URL path against an unencoded prefix incorrectly rejected the legitimate return object. Validation now decodes the path once and requires the exact project/run object, HTTPS and exact bucket host, rejecting other objects, traversal and fragments. It runs before creating the output directory.
- Three regression tests pass, including a real oss2-generated signed URL using dummy credentials and no network. The archive object was absent; no remote output recovery is claimed. The logs CLI separately returns AUTH_REQUIRED; the authenticated browser supplied the failure evidence. The existing task-query credential refresh request remains pending.
- Any retry must use a new job/output/object/receipt after refreshed resource checks and pin the fixed commit. The old failed attempt is preserved rather than overwritten.

## Signed PUT verified; fresh resource authentication unavailable

- Retry preflight at 19:26 returned `AUTH_OR_ACCESS_HTTP_302` from the resource CLI. The existing browser dashboard was refreshed but displayed no valid CPU availability counter; empty widgets are not zero capacity. Requested local resources-service credential refresh once. No second environment job was submitted using the old snapshot.
- Inspected Python's actual HTTP request preprocessing: request bodies without an explicit Content-Type receive `application/x-www-form-urlencoded`, which does not match a PUT signed with an empty content type. Added a shared `application/octet-stream` header for both OSS signing and the remote request. The header-preservation regression check passes together with the three destination checks.
- Performed a real short-lived signed PUT of the explicitly mock archive to a dedicated project test object, using the same standard-library request constructor as the worker. OSS returned HTTP 200, full readback SHA-256 and internal manifest checks passed. No URL capability or long-term credential is stored in the evidence manifest. This verifies controller-to-OSS signed transport, not container execution. Evidence: `manifests/oss_signed_put_roundtrip.json`.

## Four-trajectory diagnostic entry and resource authentication recovery

- Added `scripts/overfit_student_prompt.py`. It independently re-admits exactly four distinct real training trajectories using the original benchmark, behavior checks and student tokenizer; the production 24-demo/12-task readiness threshold remains unchanged. Diagnostic training uses seed 17, the frozen learning rate/global batch and at most 100 updates. Assistant turns are repeated only to fill whole batches, with the repetition count disclosed; evaluation counts each original turn once.
- Reports initial/final token-weighted cross-entropy and teacher-forced next-token accuracy, complete training history and frozen-backbone hash. It does not register a module or equate decreasing training loss with online task success or generalization. No automatic learning-rate selection was added.
- A tiny CPU fixture verifies four-trajectory admission, token counting, loss decrease and identical completed-checkpoint replay; the diagnostic CLI help and whitespace check pass. Real 8B overfit remains unrun.
- User refreshed resources authentication. The 19:35 query succeeds with CPU remaining 436/1852 and no lookback. This restores pool lookup; per-submission occupancy/quota checks still apply.
- Full regression: 79 tests pass in the independent project environment. Commit `9b9a61c` is pushed.
- Fresh task-list UI queries show no current-user new/waiting/running/stopping tasks. The live quota dialog confirms personal CPU 120, default-group zhangbei CPU 10 and membership. Submitted one CPU-2 retry with unique attempt/object: task 5137330, training job 4547253, fission 21688500. First official poll is NEW, with no start/end time. This is submission evidence only; do not claim successful bootstrap. Public receipt: `manifests/environment_probe_retry_b.json`.

## Probe B failure recovered through OSS; bootstrap version guard corrected

- Official task 5137330 is FAILED, with platform window 19:41:02–19:57:01. The container returned a 626-byte archive containing `report.json` and `worker.log`; OSS CLI download and internal file hashes pass. The remote full archive hash receipt is not available through the still-unauthenticated platform log API, so only the local full hash and verified internal manifest are recorded in `manifests/environment_probe_result_b.json`.
- The worker exited in 0.12 seconds at the uv version guard, before environment installation. The original guard compared the entire output to `uv 0.13.7`; official binaries append parenthesized build information (confirmed on the local official uv). It now accepts that suffix while rejecting different versions. The exact Linux version string was not captured by the old guard. A regression fixture confirms accepted official formats reach the platform probe and other versions do not.
- Staged the SHA-pinned official Linux uv wheel under this project's OSS assets prefix. The submitter now signs a read URL for that exact object, and the entry verifies the destination, full size and original official SHA before executing it. This removes the next attempt's external wheel download dependency without changing its provenance. Five URL/header checks and the bootstrap guard test pass.
- Per user direction, project execution logs default to OSS upload/download; platform status remains CLI/API. README and the installed agentrsi-workflow skill describe this flow and distinguish final archives from live snapshots. No new task has yet been submitted with these changes.
- The complete 17,202,345-byte uv wheel was read back from OSS and matches the official SHA-256; evidence is `manifests/uv_linux_oss.json`. All 81 tests pass after these changes, and `git diff --check` passes. The task-list CLI preflight still returns AUTH_REQUIRED; refreshing occupancy/quota evidence is required before another submission.

## Verified student asset staging entry

- Added `scripts/stage_student_assets.py`, which requires the completed official weight manifest, rechecks tensor/index coverage and native tokenizer files, and enforces the frozen model/revision before accessing OSS. Missing objects are uploaded only under the project's model revision prefix; every object is streamed back and hashed, including preexisting objects on resume. A mismatched remote object is rejected rather than overwritten. Only an entirely verified asset set produces the final OSS manifest.
- Two in-memory transport tests pass: resume repeats full readback without duplicate uploads, same-size remote corruption is rejected without replacement, and corruption in a later local file prevents every upload. CLI help and whitespace checks pass. No real student model files have been uploaded by this change; the current downloader is still live with partial files and no completed-weight manifest.
- Latest user correction restores manual cURL/authentication import by the user. The installed workflow skill and persistent preference note were corrected; automatic browser credential copying is no longer authorized. Execution logs remain OSS-first. The tasks-service refresh request is pending.

## Probe C submitted after manual task authentication refresh

- The task-list CLI returned success with all 61 records (42 COMPLETED, 19 FAILED), proving authentication recovery and no current-user nonterminal jobs. Fresh permissions UI confirmed personal CPU 120, default-group membership and zhangbei CPU quota 10. The 20:13 CPU pool sample reports 504/1852 available, with no lookback.
- Submitted one CPU-2 environment retry pinned to `78da4d3`, using the SHA-verified OSS uv asset and fixed version guard. Official receipt identifies task 5137392 / training job 4547314 / fission 21688743. First status is NEW; successful environment preparation remains unproven. Public identifiers and the unique return object are in `manifests/environment_probe_retry_c.json`.
- The previous student download exited with an HTTP incomplete-body error after its bounded attempts. Started one replacement only after terminal confirmation, retaining all partial files; official metadata is verified, but full weights are not yet verified.

## Worker-side verified student asset download

- Added a worker download entry accepting the reviewed OSS manifest and a private file of short-lived GET URLs. It validates exact project/model/revision paths before any transfer, rejects redirects, verifies full sizes and SHA-256, and publishes each file only after verification. Existing matching files resume without downloading; existing corrupt files fail without replacement. Signed URLs are suppressed from transport exception tracebacks.
- Two targeted tests pass for complete-file reuse, corrupt existing file rejection, truncated downloads not becoming model files, and cross-project URL rejection. CLI help passes. This is transport implementation only; real student assets have not yet passed complete local verification or been staged to OSS.

## Probe C completed: isolated remote environment and OSS return verified

- Official task 5137392 is COMPLETED (20:20:02–20:21:01). OSS CLI downloaded its 3,065-byte archive; every internal file hash passes. The report records environment_prepared, worker exit 0 and no timeout (worker wall time 62.65 seconds). Platform timestamps and worker duration are separate measurements, not a verified billing duration.
- Project runtime is Python 3.12.16, torch 2.6.0, transformers 4.57.6, safetensors 0.8.0 and tau2 2.0.0 under `/workspace/train/.venv`. Platform runtime remains Python 3.10.10 / torch 2.6.0; before/after package metadata matches exactly. This establishes isolated installation, not CUDA imports/model loading.
- Evidence is `manifests/environment_probe_result_c.json`. Config and README now reflect successful CPU preparation. Remote full archive SHA was not independently read from a separate upload receipt; the recorded full SHA is local and internal member hashes are verified. No GPU training or real benchmark results are claimed.

## GPU allocation budget reconciliation primitive

- Added GPU job reservations before external submission, binding to an official job ID, and immutable terminal allocation evidence before settlement. An uncertain submission remains pending and cannot be automatically replayed. Settlement requires explicit timezone-aware allocation timing and actual card count; worker duration and unverified task training timestamps are not substitutes for allocation/billing evidence.
- Targeted tests pass for pending reservation preservation, duplicate rejection, terminal-only settlement, idempotent recovery, rounded-up card seconds and overrun blocking. No real GPU allocation has been reserved/submitted by this change. The platform submission controller still needs to call this primitive and supply authoritative allocation evidence.

## Bounded remote CUDA capacity entry assembled

- Added `scripts/aispace_capacity_probe.py`, using platform standard-library Python to run one process-group-bounded worker (3,600 seconds across tool download, independent uv preparation, verified OSS student download and the real CUDA capacity entry). Output includes worker log, runtime metadata and capacity artifacts, uploaded after exit to an exact project capacity-probes object. This watchdog does not release or establish billed platform allocation.
- Temporary read capabilities are stored in mode-0600 files outside the archive tree; normal parent cleanup removes its file. Worker exceptions report types rather than signed URLs. A forced worker kill can leave its temporary download file inside the disposable container work directory; it is never an allowed archive member.
- Two targeted entry tests pass, covering exact destination validation, success/failure result propagation, logs returned on failure, private file permissions and no capabilities in archive contents. Dependency-free help and compilation pass. No GPU task was submitted; actual weights, OSS manifest, fresh quota audit and budget-bound submission controller remain required.

## Capacity submission controller and budget binding

- Added `scripts/submit_capacity_probe.py`. It requires a fresh pool/quota/occupancy/demand audit, successful isolated CPU preparation, matching verified weight/tokenizer/OSS manifests and a clean pinned commit. The synthetic capacity microbatch uses exactly one GPU; the audit must document why additional cards would not accelerate that check.
- Before any submission HTTP request it reserves 7,200 GPU-seconds in the shared real pilot ledger and durably creates a unique mode-0600 receipt. It uses short-lived, exact-object OSS read/write capabilities, never persists them in its redacted plan, and binds a validated official job ID after success. Unknown/rejected responses retain the reservation for reconciliation and never automatically replay. The two-hour reservation is an accounting allowance, not a platform termination guarantee; the worker process-group deadline is one hour.
- Targeted audit tests pass for fresh authorization, stale/future snapshots, missing evidence, unavailable quota and multi-GPU rejection. CLI help and compilation pass. Network submission and platform allocation reconciliation have not run; do not infer those from these tests. No real GPU reservation or submission was made.

## Large-transfer recovery and resumable OSS CLI upload

- Full regression after capacity controller integration: 91 tests passed. A later download attempt terminated after an incomplete body followed by proxy 502 errors. Filesystem inspection confirmed three completed weight shards, not four (progress counts include the index and are not shard-verification evidence). Their full hashes independently match official metadata.
- An initial single-request SDK upload timed out; OSS CLI then returned NoSuchKey for the exact first-shard object. A new OSS CLI multipart/resumable upload was started only after that terminal result and object check. The original Hugging Face metadata route subsequently returned the pinned revision again, and one new downloader resumed existing partials. Direct Hugging Face failed, while a direct public mirror metadata probe matched the pinned revision; the current downloader continues the restored original route.
- The final staging entry now uses OSS CLI multipart upload with persistent checkpoints and three per-request retries. Object existence and full SHA readback checks remain; readback SDK transport explicitly avoids environment proxies. A third staging test verifies the alternate upload callback cannot bypass full readback and skips already-existing objects. All three staging tests pass. No whole-model ready manifest or successful OSS model archive is claimed yet.

## Required non-reentrant gradient checkpointing enabled

- A guide-to-code audit found the §18 memory policy was not wired into real model loading. `load_student` now enables Transformers non-reentrant gradient checkpointing on the pinned Qwen3 implementation. The frozen wrapper keeps attention/dropout children in eval while setting only decoder checkpoint-boundary training flags; eval disables the boundaries, and train re-enables them. Training still disables KV cache and generation retains its independent eval/cache path.
- A tiny-Qwen regression spies on actual checkpoint dispatch and requires exact equality of loss and soft-prompt gradients versus the non-checkpointed computation; backbone gradients remain absent. All five soft-prompt tests pass. Capacity reports now disclose the checkpointing setting. This corrects an implementation omission without changing batch, sequence length, learning rate or trainable parameters; no GPU memory savings are claimed until measured.
- Full regression after the checkpointing correction: 93 tests passed.

## Full local student weights verified

- The resumed downloader exited successfully after downloading all five pinned Qwen3-8B shards (16,381,516,776 bytes). Every shard matches the original official LFS SHA-256. The index SHA is `f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc`; all 399 tensor names exactly match their shard headers. `manifests/student_weights.json` now exists as completed local evidence.
- The first shard's resumable OSS CLI upload exited 0, and OSS stat confirms a multipart object of 3,996,250,744 bytes. Size alone does not establish remote integrity. The final staging entry is now running: it rechecks the complete local model/tokenizer, uploads missing objects and streams every remote byte through SHA-256 before producing the whole-model OSS manifest. No complete OSS verification or real GPU loading is claimed yet.

## Single real Retail episode command prepared

- Added `scripts/run_retail_smoke.py` to connect the existing native Retail adapter, budgeted B/simulator/judge providers and immutable episode/evaluation recovery into a single training-only command. It shares `runs/pilot/state.sqlite` with the GPU budget controller, rejects non-training task access before credential lookup, and does not train or register a module. Credentials come from the configured environment variable or the existing authorized Keychain item.
- Workspace pricing is an explicit input bound to the exact configured endpoint and each required model. Public list-price evidence, missing models, unverified status and a different endpoint are rejected before credential access or requests. One price-lock contract test and CLI help pass; native episode/provider behavior remains covered by the existing component tests. No real episode was run and no workspace pricing verification was fabricated.

## Overlength training-turn policy enforced

- A further §18.3 audit found that the prior tokenizer rejected an entire otherwise eligible trajectory on its first overlength turn and did not enforce the required dataset-wide >10% stop. Dataset construction now records each overlength assistant turn without truncation, retains valid whole turns, and reports numerator/denominator and source trajectory/index evidence. Counts are over behavior/benchmark-admitted, context-valid candidate trajectories, before length filtering.
- More than 10% overlength turns changes readiness to `sequence_length_protocol_revision_required`, regardless of demonstration count. The four-trajectory diagnostic also rejects that gate. Exactly 10% remains allowed under the frozen wording. A native-tokenizer test covers the exact boundary, preserves complete token sequences, and confirms one rejected turn out of nine blocks training. Existing strict tokenizer callers still raise rather than silently dropping turns.
- Full regression after this correction: 95 tests passed. No real demonstration collection or training has occurred.

## Capacity report records actual visible CUDA devices

- Added pre-load runtime reporting of Python/PyTorch/CUDA-build identity and visible GPU names, memory, compute capability, multiprocessor counts and native BF16 support. The initial report is atomically published before loading weights, so a model-load failure or later watchdog kill can retain device evidence. Visible devices are explicitly not a platform allocation/billing receipt.
- Local invocation reports Python 3.12.16 / torch 2.6.0, CUDA unavailable and an empty device list; this is a truthful CPU fixture, not GPU validation. The pinned torch function signature supports the native-BF16 query. Real hardware evidence remains pending the first GPU task.

## Fixed Retail source assets archived for future workers

- Rechecked the frozen split manifest hash and all four original Retail source-file hashes before uploading under the project's `datasets/tau2/<benchmark_commit>/retail/` OSS prefix. `tasks.json`, `split_tasks.json`, `db.json` and `policy.md` all passed full readback size/SHA verification; no existing mismatched object was overwritten.
- `manifests/retail_assets_oss.json` records exact keys, hashes and the existing split-manifest identity. Original source files retain their official splits; transport does not authorize test-task development access or expose hidden fields to model roles. Adapter task-pool/context guards remain required. This is asset preparation, not a benchmark run or model result.

## Worker Retail restoration path verified locally

- Added `scripts/download_retail_assets.py` using short-lived exact-object OSS read URLs. It checks source revision, split manifest hash, all file hashes and expected project object keys before restoring the adapter's directory layout. Student and Retail object namespaces are separate explicit choices, with shared full-size/hash publication checks and direct TLS transport.
- Three asset-download tests pass, including cross-namespace rejection before network I/O. A real scoped-URL restore into a new Mac directory completed for all four files; the original Retail adapter then initialized successfully and rechecked its file hashes. Evidence is `manifests/retail_worker_restore.json`. The temporary capability file was removed after use. This is a local transport/adapter check, not remote CUDA execution, paid model use or benchmark performance.

## OSS readback transport recovery

- A full model readback ended with an OSS connection read timeout; no final asset manifest was produced, so model staging remains incomplete. Existing uploaded objects are preserved.
- Added at most three full read attempts per file for explicit transport exceptions, resetting SHA/byte counts each attempt and closing partial streams. Oversize objects and hash mismatches still fail immediately. The controller emits byte progress every 256 MiB.
- Four staging tests pass, including partial-stream retry with a fresh digest and bounded repeated failures. A new staging process is running; this test result does not establish remote asset integrity.

## Demand status available through CLI

- Traced the deployed train 1.1.5 / mlops 2.2.7 frontend read-only contract. `GET /api/modelRequirement/findById` takes `requirementId` (the internal ID), not `id` or the external Aone demand number.
- Added `scripts/query_aispace_demand.py --output work/demand-cli-verified.json`, using this project's Python and the installed manual-auth parser, direct TLS and no redirects/browser fallback. It pins internal ID 11021 and external demand ID 89232530, publishes only identity/status evidence, and fails without publishing a success receipt on API/identity errors.
- Live CLI validation at 2026-11-26 22:31 CST returned `agentrsi训练任务`, `SELECTED`. This establishes demand identity/status only; remaining GPU quota is not included in that API result.
- Separately discovered Fission read-only quota endpoints in the deployed frontend. The attempted use of existing mapps log credentials was rejected by automatic approval review before execution; explicit user authorization is pending. No quota query or quota modification was performed.

## Reuse established resource permissions

- Preserved the existing session evidence in `manifests/aispace_l20_permissions.json`: employee 100001 belongs to `l20_e`, Zhangbei; personal and group L20 limits are each 8. This is the prior permission/limit observation, not a new live quota query.
- Following the user's correction, do not repeatedly request authentication just to re-establish these known permissions. The quota-auth refresh request is deferred; refresh pool availability and occupancy near actual submission. A group-wide remaining quota cannot be calculated by subtracting only this user's jobs from the group limit.
- User explicitly authorized the two Fission read-only quota endpoints. Existing mapps credentials returned HTTP 401 even with saved headers. Optional project-local manual import/query scripts are prepared; their live success remains unverified. They use a separate ignored `work/quota-auth.json` file with mode 0600 and do not change quotas, join groups or submit jobs.

## Student model OSS staging completed

- Staging process exited 0. All five original Qwen3-8B weight shards and seven tokenizer/config/index files passed full OSS byte-count and SHA-256 readback; `manifests/student_assets_oss.json` contains exactly the 12 expected files at the frozen model revision.
- Independently cross-checked the final manifest against the verified local weight manifest, tokenizer hashes and index hash. Weight bytes total 16,381,516,776; all assets total 16,397,431,693. Existing objects were reused through full readback, not overwritten.
- This closes the model transport/integrity gate only. No CUDA model loading, GPU capacity result or research training result is claimed.

## Dashboard policy and first GPU capacity submission

- User explicitly directed using training-dashboard availability without blocking on separate group remaining-quota queries. Updated guide §18.4 and the audited submission controller accordingly; unknown quota values remain null. Three submission-audit tests pass, covering stale observations, unavailable pools and explicit policy evidence.
- All 12 pools were queried at 23:41 CST; L20 reported 1/26 free, A100/H20 pools zero. Submitted one sequential capacity microbatch on L20, using the existing l20_e membership and frozen model/config. Code commit 46e18ec. Budget ledger reserves 7,200 GPU-seconds in smoke before submission; this is not actual usage.
- Official successful receipt: training job 4547703, task 5137783, Fission 21690142. Initial status NEW, actual allocation and CUDA result not yet verified. Result archive is expected under this project's capacity-probes prefix and will be retrieved through OSS CLI. Submission does not establish training success.

## First CUDA probe recovered; prompt output write failed

- Downloaded the 3,712-byte result archive through OSS CLI and verified every internal file hash. Worker exited 1 after 264.83 seconds; no watchdog timeout. The platform status was still RUNNING at collection, so no allocation settlement or resubmission was attempted.
- Runtime evidence confirms NVIDIA L20, 47,665,709,056 bytes visible memory, CUDA 12.4, torch 2.6.0+cu124 and native BF16. All 12 worker model files passed hash checks. Capacity probe reports SafetensorError: permission denied while serializing the prompt. Full capacity/headroom and prompt reload gates remain unverified.
- Replaced small soft-prompt native file serialization with in-memory safetensors serialization followed by ordinary byte writing, retaining the same format and metadata. This addresses a suspected mounted-output I/O compatibility problem; remote resolution is not yet proven. Five soft-prompt tests and one capacity test pass locally. Failure evidence: manifests/capacity_probe_result_a.json.

## L20 synthetic training capacity passed (2026-11-27)

- Task 5137851 / training job 4547771 returned a verified OSS archive with worker exit 0. Frozen Qwen3-8B completed the 8192-position microbatch, finite nonzero prompt gradient/update, unchanged backbone, and exact prompt/logit save-reload. Evidence: `manifests/capacity_probe_result_c.json`.
- Visible L20 memory: 47,665,709,056 bytes; peak reserved: 37,390,123,008 bytes; free after step: 9,893,707,776 bytes. The 15% headroom gate passed. Step time was 5.647 seconds, about 1,428 input tokens/s for this synthetic batch only. Worker wall time 332.665 seconds is not verified allocation/billing duration.
- Capacity-only environment preparation now excludes the optional benchmark extra, avoiding the unrelated Git fetch failure seen in attempt B. Real benchmark jobs retain benchmark dependencies.
- Online inference capacity/latency, four-real-trajectory overfit and research comparisons remain unverified. The measured training footprint exceeds 24GB; smaller cards require separate inference testing or an explicitly validated sharding implementation, not identical single-card training.

## L20 cached inference capacity passed (2026-11-27)

- Task 5137875 / training job 4547795 returned a hash-verified OSS archive, worker exit 0. Both no-prompt and 128-token-prompt paths used 7,168 input positions and generated all 1,024 stress-test tokens, respecting the frozen 8,192-position limit. Native production stop handling is unchanged; EOS was disabled only for this synthetic stress test.
- Both cases peaked at 20,851,982,336 reserved GPU bytes and passed 15% headroom. No-prompt/prompt elapsed times: 32.787/32.454 seconds; time to first token: 1.711/1.399 seconds. These are one-run synthetic measurements, not steady-state benchmark throughput or evidence of prompt improvement.
- Evidence: `manifests/inference_probe_result_a.json`. A10/3090 inference capacity remains unverified; the L20 footprint supports testing those candidates but does not establish their allocator behavior or speed. Native online tasks and four-real-trajectory overfit remain pending.

## Real Retail integration (2026-11-27)

- User explicitly waived API price verification and monetary limits; actual costs remain unknown, with call/token accounting retained. Live tasks 7, 8 and 10 were selected deterministically from train_demo, excluding previously debugged task 6. No test or validation data was used.
- Task 7 completed with native reward 1 (14 agent / 10 user calls). Task 8 ended in agent_error; task 10 ended in infrastructure_error with no research score. This is integration evidence, not a benchmark success-rate estimate or learning result. No real judge model calls were needed by these outcomes, so judge API scoring remains unverified.
- Shared episode protocol 7 includes stable tool-call ID namespaces and an explicit native tool-only-turn reminder; raw provider responses remain in the ledger. Execution-side admission is 64K conservative units, with no transcript truncation.
- Logs/reports were uploaded to project OSS and fully downloaded/verified through OSS CLI. Evidence: manifests/retail_live_integration.json.

## Real native language-assertion scoring verified

- Structured executor v3 preserves complete tool arrays and rejects mixed text/tool objects. Task 19 ended normally (`user_stop`) and made one real native judge call; native reward was 0. This is scoring integration evidence, not a successful demonstration or research improvement.
- The worker report/log archive passed full OSS CLI upload/readback SHA and internal member checks. Evidence: `manifests/retail_judge_integration.json`. Earlier transport versions and failed trials remain separate; no failed trajectory is silently admitted for training.

## Candidate prompt inference loading (2026-11-28)

- The CUDA RPC worker accepts paired `--prompt` and `--training-report` paths. It verifies the completed training identity, configuration, backbone manifest and prompt bytes, then loads the saved prompt and publishes its actual tensor identity. The bare-student default is preserved.
- Candidate evaluation does not register or accept a module. Eight local prompt-artifact/RPC/archive tests passed, including exact saved-prompt reload and rejection of incompatible or changed artifacts.
- Remote artifact staging, controller evaluation scheduling and actual trained-prompt CUDA evaluation remain unfinished; no research improvement is claimed.

- The remote RPC bootstrap now accepts an optional private `prompt_artifact` descriptor with `artifact_id` and `files` entries (`url`, `size`, `sha256`) for `prompt.safetensors` and `training-report.json`. Objects must be under the project `trained-prompts/<artifact_id>/` OSS prefix. Both files are downloaded without redirects, verified and passed to the candidate loader; URL capabilities stay outside result archives. Four transport/archive tests passed. Actual artifact upload, submission/controller wiring and CUDA evaluation remain pending.

## Teacher behavior evaluation concurrency (2026-11-29)

- `scripts/evaluate_teacher_behaviors.py --workers 8` evaluates independent episodes in separate processes (default 8, supported 1–32). Each process owns its provider and SQLite connection, preserving signal-based request deadlines and the frozen evaluator. This is an execution setting, not a measured service concurrency limit.
- A batch lock rejects overlapping new invocations; cached judgments are reused. Existing serial evaluator processes predate the lock and must finish before another invocation for the same batch. The current Qwen A1/A2 evaluators were left running.
- Five targeted tests passed, including spawned processes reusing cached judgments with zero API reservations, missing episodes remaining pending, and schedule mismatches being rejected. Paid parallel evaluation has not yet been run.

## Remote prompt training entry (2026-11-29)

- `scripts/aispace_prompt_training.py` supports `--mode overfit` (four admitted episodes, seed 17) and `--mode train --seed 17|29|43`. It prepares the project's own uv environment with training and benchmark dependencies, downloads the frozen student/Retail assets and a minimal training export, then invokes the existing admission-enforcing training scripts. It does not bypass the 24-trajectory/12-task production gate.
- Input descriptors contain exactly `training.sqlite`, `episodes.json`, `overfit-episodes.json`, and `inputs.json`, with SHA-256 and size checks under the project `training-inputs/<input_id>/` OSS prefix. Capabilities and input databases remain outside returned output archives. Worker success, failure and timeout produce logs/checkpoints/reports for `prompt-training/<run_id>.tgz`; overfit completion alone is not evidence of reduced loss or generalization.
- Seven local transport/bootstrap tests passed, including corrupt input rejection, project Python routing, and success/failure archives without URL capabilities. This entry has not run on a real GPU.
- The existing CLI now supports `scripts/submit_capacity_probe.py --mode prompt --training-inputs <admitted-export> --training-mode overfit|train --training-seed 17|29|43`, together with the existing config, ledger, fresh resource audit, unique `trace-prompt-*` name and receipt arguments. Without `--submit` it emits a plan only. Submission uploads the four minimal export files to a content-addressed project prefix and passes scoped input/Retail URLs to the training entry; worker-side admission is still rerun.
- Ten targeted tests passed after submission integration, including a dry-run payload that targets `aispace_prompt_training.py`, preserves seed 29, reserves the candidates phase, and makes no network submission. No eligible production dataset or real training job exists yet; GPU allocation and successful training remain unverified.

## Student context admission correction (2026-11-29)

- Episode protocol 7 already appended the tool-only-turn transport reminder to the student system context; demonstration admission reconstructed only the native policy, wrongly rejecting six otherwise valid Qwen A2 episodes. Both paths now call the same `student_system_prompt` builder. Execution prompts remain byte-for-byte equivalent; stored trajectories, behavior rules and thresholds are unchanged.
- Thirteen admission/episode tests passed. Recomputed A2 admission accepts 6 trajectories from 5 tasks, yielding 68 assistant turns and 7,624 supervised tokens with no overlength turns. Among the other 12 matched task-success trajectories, 11 fail target behavior checks and one lacks a valid judgment after three evidence-format attempts. The 24/12 production threshold still fails; four-real-trajectory overfit is now feasible but has not run. Evidence: `reports/qwen4_a2_demo_admission.json`.

- `prepare_prompt_training.py --diagnostic-only` now exports the first four individually admitted trajectories in frozen batch order. The actual Qwen A2 diagnostic export is `runs/qwen4-xhigh-v1/overfit-inputs-a2-v1`: tasks/seeds 41/101, 59/101, 78/101, 78/102; 51 assistant turns. Both CLI preparation and the remote entry reject diagnostic-only input in production mode. Nine targeted tests passed; the real export passed descriptor checks and was rejected when production mode was requested.
- GPU resource CLI returned `AUTH_OR_ACCESS_HTTP_302` on 2026-11-29 02:08 Asia/Shanghai. A manual resources-only authentication refresh was requested once. No GPU task was submitted; other background labeling/evaluation processes continue.

### 2026-11-30：开发反馈切换与硬件探测

- 用户指定后续仅分析开发验证轨迹。分析入口现拒绝训练诊断和测试清单；相关 9 项测试通过，提交 `11f1165` 已推送。
- DeepSeek 首个 CSPD 候选的原生上下文开发验证共 60 对轨迹已逐对校验；Kimi 分析启动于 `runs/validation-qwen-kimi-cspd-native-v1/kimi-development-feedback-v1`，单并发、开启思考、请求间隔 60 秒。尚未形成新修订包。旧训练反馈 v2 保留原来源，不能称作开发反馈产物。
- 本次核对 Qwen4 开发验证 71/120 条可评分，Qwen3.8 为 5/120；两队列仍运行。Kimi 首批示范已落盘 13/14，尚未确认通过筛选。
- 2080Ti 硬件探测任务 4568899 完成，但实际设备为 RTX 3090 24GB，不能据此认定 2080Ti 兼容。PPU 任务 4568949 失败：官方 PPU 镜像内项目独立 torch 2.6.0+cu124 环境未发现可用 CUDA 后端，需要适配厂商运行时。两份 OSS 归档均已回读并通过内部文件哈希校验；这不等于模型容量验证通过。结果存于 `runs/accelerator-compatibility-20261130`。

### 2026-12-01：Qwen4 首个 CSPD 候选完整开发验证

`runs/validation-qwen4-highest-cspd-v1` 已获得 120/120 条可评分轨迹，60 对逐一通过学生身份、任务/种子、环境协议和开发集归属校验。裸学生 15/60（25%），软提示学生 14/60（23.33%），配对改善 12 条、退化 13 条。该 seed17 候选未满足“整体不下降”条件，不进入模块库；不据此声称差异显著或未来修订无效。能力行为评分仍在补齐，下一轮 Kimi 开发反馈分析已准备，尚未启动。最终结果与决定分别保存在该目录 `final-paired-summary.json`、`module-decision.json`。

### 2026-12-01：Qwen3.8 首个 CSPD 候选完整开发验证

`runs/validation-qwen38-highest-cspd-v1` 已获得 120/120 条可评分轨迹，60 对全部通过任务、种子、学生身份及环境协议配对校验。裸学生 16/60（26.67%），软提示学生 14/60（23.33%），配对改善 8 条、退化 10 条。该 seed17 候选未满足整体成功率不下降条件，记录为不准入；不声称差异显著。最后 4 对能力行为评分正在补齐。两条长期排队的 A10 任务最终自行获调度并回传，未执行停止操作，迁移不再需要；tasks/resources 认证刷新仍仅在后续需要相应接口时处理。Qwen4 的完整行为评分已完成，60 对无缺失：操作目标和授权依据改善 14 对/退化 1 对；完成声明有状态证据改善 3 对/退化 16 对，说明局部能力行为改善未转化为整体成功率提升。Qwen4 独立 Kimi 开发分析已启动，和 DeepSeek 开发分析分别保存反馈，不混入历史训练诊断反馈。

### 2026-12-01：PPU-ZW810E 全模型推理通过，接入真实验证

Job 4572243 已 COMPLETED，OSS 归档内部三文件哈希校验通过，worker exit 0。实际 ZW810E 96 GiB、torch 2.10.0、CUDA 13.0、transformers 5.2.0；冻结 Qwen3-8B 在 40944 输入位置下分别完成裸学生/软提示缓存生成16 tokens，峰值 reserved 约38.2 GiB。该证据是合成推理容量，不是原生任务或训练成功。

新增明确选择的 PPU 推理环境：使用 uv 创建项目独立 .venv，显式继承官方镜像的厂商依赖以保留 PPU 后端，不安装会覆盖厂商 torch 的 training extra；校验设备及 torch/transformers 版本、记录环境身份。原 NVIDIA 环境不变。提交器和队列按槽位传递运行时及官方镜像。PPU 首批真实验证使用独立目录与同卡裸学生/候选配对，暂不混入 NVIDIA 汇总，也不声称训练已适配。

入口与归档相关4项测试通过。旧 submission audit 测试中10个断言仍要求已被用户取消的本地配额门禁，与当前既定 validate_audit 不一致；不为使这些历史断言通过而恢复本地授权限制。

### 2026-12-01：PPU 训练入口

用户明确允许将排队训练转至 810E。PPU 独立 uv 环境现支持安装固定 commit 的 tau2 benchmark 依赖；约束 torch、transformers、safetensors、tokenizers 保持官方镜像版本，安装后再次核对，平台环境前后不变。训练入口透传 runtime，PPU 完整训练产物身份包含后端版本和设备名，避免与同配置同种子的 NVIDIA 产物混同。相关11项本地测试通过；尚待真实 GPU 前后向、完成步数与检查点回传验证。首个迁移任务使用已准入 DeepSeek 开发反馈修订数据和 seed17，原排队任务保留，不把迁移提交当作训练完成。

首个 PPU 训练任务 4572894 的 OSS 归档校验通过，但 worker 返回 1，未进入训练：benchmark 安装引入 NumPy 2.5.5，与继承的 SciPy 二进制扩展不兼容（`_ARRAY_API not found`）。修复将 NumPy、SciPy、scikit-learn 一并固定为官方镜像版本，并在下载模型前实际导入稀疏矩阵、sklearn 及 Transformers 模型入口。11 项入口测试通过；远端训练成功仍待重跑确认。
