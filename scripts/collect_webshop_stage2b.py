"""Reuse W2 OSS-only collector in the independent W2-b namespace."""
from pathlib import Path
import collect_webshop_w2 as collector
collector.RUN=Path('runs/webshop/stage2b_gap_aware_dorm')
collector.EV=Path('evidence/webshop/stage2b')
if __name__=='__main__':collector.main()
