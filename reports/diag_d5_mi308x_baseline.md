# MI308X Bare thinking baseline

Completed 60/60 validation episodes: 20 tasks × 3 seeds. Success: 19.0/60 (31.67%); task-cluster bootstrap 95% CI [20.00%, 45.00%] (100,000 draws, seed 20261203). All 60 have benchmark scores.

Frozen Qwen3-8B, BF16, native SDPA math, 4096-token thinking budget, sampling 0.6/0.95/20, original frozen first-user openings; S1 Qwen3.8-Flash no-thinking simulator and Qwen4-Max xhigh judge. Twelve independently loaded single-card MI308X workers, five disjoint episodes each.

Termination counts: `{"user_stop": 58, "agent_error": 2}`.

Error counts: `{"ValueError": 2}`.

This is the MI308X-only control for future D5 paired comparisons. No A100 score enters this summary. Paired wins/losses, exact McNemar p and paired task-cluster CI are deferred until a MI308X treatment result exists. Independent test data were not read.

Machine-readable summary: `runs/diag-d5/mi308x/baseline-summary.json`. Episode results: `runs/diag-d5/mi308x/baseline-results/d2-4/a/`. Full launch receipts and per-worker evidence: `runs/diag-d5/mi308x/baseline/`.

Both agent errors were `partial tool call or mixed speech/tool output` (task 3 seed 102 and task 4 seed 103), confirmed in resident RPC responses; these are model action-format failures, not infrastructure interruptions. All 12 remote worker reports were retrieved through OSS CLI and report `stopped`.
