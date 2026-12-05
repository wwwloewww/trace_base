"""Read only W2-b platform tasks and live pool capacity."""
from pathlib import Path
import snapshot_webshop_w2 as snapshot
snapshot.RUN=Path('runs/webshop/stage2b_gap_aware_dorm')
snapshot.EV=Path('evidence/webshop/stage2b')
if __name__=='__main__':snapshot.main()
