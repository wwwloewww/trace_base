"""Hold each B retrieval lock until its counts-only RAM verification completes.

This keeps the existing queue alive without restarting it. Its already-loaded
legacy collector cannot download user/judge logs while this guard owns a lock;
afterward it reuses the saved numeric receipt. Remote jobs are never changed.
"""
import fcntl,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import _collect_tau2_counts
LOCAL=ROOT/'runs/modern_benchmarks'


def main():
    handles={}
    with (LOCAL/'tau2-private-controls.lock').open('a')as lifetime:
        fcntl.flock(lifetime,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (LOCAL/'tau2-private-controls-process.json').write_text(json.dumps({'pid':os.getpid()})+'\n')
        while True:
            for pattern in ('tau2-local-determinism-s*-job.json','tau2-local-probe-s*-job.json'):
                for pointer in LOCAL.glob(pattern):
                    file=Path(json.loads(pointer.read_text())['plan'])
                    if (file.parent/'retrieval.json').exists()or file in handles:continue
                    handle=(file.parent/'retrieval.lock').open('a')
                    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:handle.close();continue
                    handles[file]=handle
            for file in list(handles):
                try:receipt=_collect_tau2_counts(file,json.loads(file.read_text()))
                except Exception as error:
                    # Preserve the lock and error; never fall back to disk download.
                    print(json.dumps({'job':file.parent.name,'collector_error':type(error).__name__}),flush=True);continue
                if receipt is not None:
                    handles.pop(file).close();print(json.dumps({'job':file.parent.name,'counts_only_verified':True,'exit_code':receipt['exit_code']}),flush=True)
            status=LOCAL/'tau2-local-sim-status.json'
            if status.exists()and 'report_and_pause'in json.loads(status.read_text())['status']and not handles:return
            time.sleep(30)

if __name__=='__main__':main()
