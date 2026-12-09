"""Offline wiring for pinned DeepPlanning tools and deterministic validators.

Only the qwen-agent registration/argument interface is replaced. The official
travel/shopping tool implementations and evaluator functions stay unchanged;
their LLM clients, format-conversion API and agent launchers are never imported.
"""
import importlib.util
import json
import sys
import types
from pathlib import Path


def install_tool_interface(*,fresh=False):
    """Minimal BaseTool ABI used by travel tools, avoiding unrelated API tools."""
    key='qwen_agent.tools.base'
    if key in sys.modules and not fresh:return sys.modules[key]
    module=types.ModuleType(key);module.TOOL_REGISTRY={}
    class BaseTool:
        name='';description='';parameters=[]
        def __init__(self,cfg=None):self.cfg=cfg or {}
        def _verify_json_format_args(self,params,strict_json=False):
            if isinstance(params,str):
                if strict_json:params=json.loads(params)
                else:
                    try:params=json.loads(params)
                    except json.JSONDecodeError:
                        import json5
                        params=json5.loads(params)
            if isinstance(self.parameters,dict):
                import jsonschema
                jsonschema.validate(params,self.parameters)
            else:
                for item in self.parameters:
                    if item.get('required') and item['name'] not in params:
                        raise ValueError('Missing required tool parameter')
            return params
    def register_tool(name,allow_overwrite=False):
        def register(cls):
            if name in module.TOOL_REGISTRY and not allow_overwrite:raise ValueError('Duplicate tool')
            if cls.name and cls.name!=name:raise ValueError('Conflicting tool name')
            cls.name=name;module.TOOL_REGISTRY[name]=cls;return cls
        return register
    module.BaseTool=BaseTool;module.register_tool=register_tool
    for package in ['qwen_agent','qwen_agent.tools']:
        if package not in sys.modules:
            value=types.ModuleType(package);value.__path__=[];sys.modules[package]=value
    sys.modules[key]=module
    return module


def load_file_module(name,path,*,package=False):
    if name in sys.modules:return sys.modules[name]
    spec=importlib.util.spec_from_file_location(name,path,
        submodule_search_locations=[str(Path(path).parent)] if package else None)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    try:spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
    return module


def load_tools(vendor,domain,*,language='en'):
    vendor=Path(vendor)
    if domain not in {'travelplanning','shoppingplanning'}:raise ValueError('Unknown domain')
    if language not in {'en','zh'}:raise ValueError('Unsupported tool language')
    directory=vendor/domain/'tools';name='modern_dp_'+domain+'_tools_'+language
    if name in sys.modules and hasattr(sys.modules[name],'_modern_registry'):
        return sys.modules[name]._modern_registry
    if domain=='travelplanning':
        # Upstream schemas are class attributes. Separate language packages
        # prevent an English instance's cached schema leaking into Chinese.
        registry=install_tool_interface(fresh=True).TOOL_REGISTRY
        load_file_module(name,directory/'__init__.py',package=True)
    else:
        # Some upstream files use relative imports and others use the bare
        # base_shopping_tool name. Give both the same module/registry instance.
        pkg=types.ModuleType(name);pkg.__path__=[str(directory)];sys.modules.setdefault(name,pkg)
        base=load_file_module(name+'.base_shopping_tool',directory/'base_shopping_tool.py')
        sys.modules['base_shopping_tool']=base
        spec=importlib.util.spec_from_file_location(name,directory/'__init__.py',submodule_search_locations=[str(directory)])
        spec.loader.exec_module(sys.modules[name]);registry=base.TOOL_REGISTRY
    sys.modules[name]._modern_registry=registry
    return registry


def travel_grade(vendor,task,plan,database_dir):
    """Call the same pure-code functions used by official eval_converted.py."""
    directory=Path(vendor)/'travelplanning/evaluation'
    name='modern_dp_travel_evaluation'
    if name not in sys.modules:
        # Upstream __init__ imports the API conversion client. Give the pure
        # evaluators a package namespace without executing that initializer.
        package=types.ModuleType(name);package.__path__=[str(directory)];sys.modules[name]=package
    package=sys.modules[name]
    module=load_file_module(package.__name__+'.eval_converted',directory/'eval_converted.py')
    commonsense=module.eval_commonsense(plan,task['meta_info'],database_dir=Path(database_dir))
    hard=module.eval_hard(plan,task['meta_info'])
    common_score=module.calculate_weighted_score(commonsense)['total_weighted_score']
    hard_score=module.calculate_hard_score(hard)['score']
    return {'all_constraints':int(common_score==1 and hard_score==1),
            'score':(common_score+hard_score)/2,
            'commonsense_score':common_score,'hard_score':hard_score,
            'commonsense_checks':commonsense,'hard_checks':hard}


def shopping_grade(vendor,case_dir):
    module=load_file_module('modern_dp_shopping_evaluation',
        Path(vendor)/'shoppingplanning/evaluation/evaluation_pipeline.py')
    result=module.evaluate_single_case(Path(case_dir))
    if not result.get('success'):raise RuntimeError('Official shopping evaluation could not run')
    # Keep official case_score separately: the strict protocol additionally
    # requires completion and no extraneous cart products/coupons.
    cart=json.loads((Path(case_dir)/'cart.json').read_text())
    expected=json.loads((Path(case_dir)/'validation_cases.json').read_text())
    actual_coupons={c['coupon_name'] for c in cart.get('used_coupons',[])}
    expected_coupons=set(expected.get('ground_truth_coupons',{}))
    strict=(result['case_score']==1 and result['is_completed']
            and result['extra_products_count']==0 and actual_coupons<=expected_coupons)
    return {'all_constraints':int(strict),'score':result['score'],
            'official_case_score':result['case_score'],'official_result':result}
