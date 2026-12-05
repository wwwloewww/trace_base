# Retail split audit — 2026-11-26

The official benchmark commit is `768f3d8fe8528b4f32a5096f9ed008ae50f48ead`.
`manifests/retail_v1.json` freezes 54 shared diagnosis/demo tasks, 20 validation tasks and the unchanged official 40 test tasks.

The 74 official training tasks are grouped into 44 connected components using normalized scenario/known-info identity, referenced orders and owners, and customer names/emails resolved against the benchmark database. Seed 17 selects whole components totaling exactly 20 validation tasks. All components are wholly in training or validation, and no task ID crosses these splits. The diagnosis/demo overlap is deliberate and recorded. This is an offline privileged preparation step; these scenario fields are not agent-visible prompts.

There is an important limitation: **26 of the 40 official test tasks share at least one audited scenario/entity key with the official training pool**. The audit reads test scenario metadata, never its expected actions or reward criteria, and no test information goes to teaching or diagnosis models. Official test membership is preserved rather than selected based on our model's results. Scores therefore cannot be advertised as performance on fully unseen users/orders or fully disjoint scenario families. Entity overlap alone also does not establish answer leakage.

The grouping is conservative lexical/entity matching, not a proof that all paraphrased semantic templates are separated. The claim supported is exact ID separation plus no cross-boundary matches under this documented rule between our train and validation pools. Any future stronger family-disjoint test must be a separately frozen protocol, not a relabeling of this test.

Reproduction:

```sh
.venv/bin/python -m trace_base.data_split
```

The builder verifies the source commit, checks official counts, hashes all four Retail source files, and refuses to overwrite a different frozen manifest. It does not run any model or read model outcomes. Manifest hash: `87b82eb905f2bcf68221bad381feeeea1953b569343ece416f6e9b45e796044f`.
