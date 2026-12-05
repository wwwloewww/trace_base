"""Step-indexed schedules, independent of segment/resume boundaries."""
import math


def warmup_cosine_factor(step, max_steps):
    if max_steps < 2 or not 0 <= step < max_steps:
        raise ValueError('invalid schedule step or budget')
    warmup = max(1, math.ceil(max_steps * 0.1))
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step + 1 - warmup) / (max_steps - warmup)))
