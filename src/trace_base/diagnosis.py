"""TRACE contrastive aggregation, with conservative undefined-denominator handling.

Formula source: TRACE d2db23085409555b3f13ea426f42d62cf0bbc43d,
prompts/tau-bench/capability_selection.md, Step 3. Reimplemented, not vendored.
"""


def aggregate(labels_by_run, outcomes, coverage_threshold=0.10, gap_threshold=0.20,
              required_runs=10, consistency_min=8):
    if len(labels_by_run) != required_runs or not 1 <= consistency_min <= required_runs:
        raise ValueError('incorrect labeling run count')
    if not outcomes or any(type(v) is not bool for v in outcomes.values()):
        raise ValueError('outcomes must be trajectory_id to boolean')
    rows = []
    for labels in labels_by_run:
        if set(labels) != set(outcomes) or any(v not in {'NA', 'PRESENT', 'LACKING'} for v in labels.values()):
            raise ValueError('missing, extra or invalid labels; API errors are not NA')
        failed = [i for i, passed in outcomes.items() if not passed]
        passed = [i for i, success in outcomes.items() if success]
        applicable_failed = [i for i in failed if labels[i] != 'NA']
        applicable_passed = [i for i in passed if labels[i] != 'NA']
        if not failed or not passed or not applicable_failed or not applicable_passed:
            rows.append({'status': 'insufficient_evidence', 'coverage': None, 'gap': None, 'passes': False})
            continue
        lacking_failed = sum(labels[i] == 'LACKING' for i in failed)
        lacking_passed = sum(labels[i] == 'LACKING' for i in passed)
        coverage = lacking_failed / len(failed)
        gap = lacking_failed / len(applicable_failed) - lacking_passed / len(applicable_passed)
        rows.append({'status': 'valid', 'coverage': coverage, 'gap': gap,
                     'passes': coverage >= coverage_threshold and gap >= gap_threshold})
    count = sum(row['passes'] for row in rows)
    return {'runs': rows, 'consistency_count': count, 'selected': count >= consistency_min}
