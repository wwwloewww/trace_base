"""Check only software/tool registration; never open query or database payloads."""
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path


def main():
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path.insert(0,'/workspace/trace-base-closure-cuda/cross/modern')
    from deepplanning_env import load_tools
    modules=['pandas','numpy','rank_bm25','json5','jsonschema','pydantic']
    available={name:importlib.util.find_spec(name) is not None for name in modules}
    result={'dependency_available':available,'uv_binary':shutil.which('uv'),
            'task_payloads_read':0,'database_payloads_read':0,'paid_API_requests':0}
    if all(available.values()):
        for domain in ['travelplanning','shoppingplanning']:
            result[domain]={'registered_tools':sorted(load_tools(base/'vendor/deepplanning',domain))}
        en=load_tools(base/'vendor/deepplanning','travelplanning',language='en')
        zh=load_tools(base/'vendor/deepplanning','travelplanning',language='zh')
        result['travel_language_registries_separate']=en is not zh
        result['travel_zh_registered_tools']=sorted(zh)
    result['passed']=all(available.values()) and all(x in result for x in ['travelplanning','shoppingplanning'])
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'runtime-probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
