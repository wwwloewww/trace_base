"""Stop only current-goal Qwen3-14B actors; retain platform GPU holders."""
import json, os, signal, time
from pathlib import Path
ROOT = Path('/workspace/trace-base-closure-cuda/cross')

def actors():
    found = []
    scripts = {str(ROOT/'runtime/cross_model_service.py'), str(ROOT/'runtime/cross_model_client.py')}
    for path in Path('/proc').iterdir():
        if not path.name.isdecimal(): continue
        try:
            args = (path/'cmdline').read_bytes().decode().split('\0')
            status = (path/'status').read_text()
        except (OSError, UnicodeError): continue
        if 'State:\tZ' in status: continue
        if (len(args)>2 and args[1] in scripts and '--model' in args
                and args[args.index('--model')+1]=='B'):
            found.append((int(path.name),args))
    return found

def main():
    found=actors()
    for pid,args in sorted(found,key=lambda item:'client.py' in item[1][1]):
        try: os.kill(pid,signal.SIGTERM)
        except ProcessLookupError: pass
    deadline=time.monotonic()+20
    while actors() and time.monotonic()<deadline: time.sleep(.2)
    remaining=actors()
    ready=ROOT/'service-B/ready.json'
    if ready.exists() and not remaining: ready.rename(ROOT/'service-B/ready.before-user-closure.json')
    result={'time':time.time(),'reason':'user_strategy_shift_to_modern_multimodal_benchmarks',
            'B_processes_signalled':[pid for pid,args in found],
            'remaining_B_actor_or_client_pids':[pid for pid,args in remaining],
            'platform_GPU_holders_preserved':True,'GPU_release_requested':False,
            'new_training_or_evaluation_started':False}
    out=Path(os.environ['TRACE_JOB_OUTPUT']);(out/'B-stop-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    assert not remaining
if __name__=='__main__':main()
