"""Offline wiring for pinned DeepPlanning tools and deterministic validators.

Only the qwen-agent registration/argument interface is replaced. The official
travel/shopping tool implementations and evaluator functions stay unchanged;
their LLM clients, format-conversion API and agent launchers are never imported.
"""
import importlib.util
import json
import sys
import types
import copy
import hashlib
import re
import shutil
import contextlib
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


def planning_grade_signature(grade):
    """Compare actual constraint decisions, excluding unordered report details."""
    result={'all_constraints':int(grade['all_constraints']),'score':float(grade['score'])}
    for name in ('commonsense_checks','hard_checks'):
        if name in grade:
            result[name]={key:None if value[0] is None else bool(value[0]) for key,value in grade[name].items()}
    for name in ('commonsense_score','hard_score','official_case_score'):
        if name in grade:result[name]=float(grade[name])
    official=grade.get('official_result',{})
    for name in ('matched_count','expected_count','extra_products_count','coupon_score','is_completed'):
        if name in official:result[name]=official[name]
    return result


class PlanningSession:
    """One role-authorized scenario, isolated mutable cart, unchanged official tools.

    The caller must load the row through SealedTaskStore after the scene split
    approval. This object never reads aggregate query files or other scenarios.
    Validation answers are copied only to the separate evaluator directory.
    """
    travel_files={'query_train_info':'trains/trains.csv','query_flight_info':'flights/flights.csv',
        'query_hotel_info':'hotels/hotels.csv','query_attraction_details':'attractions/attractions.csv',
        'recommend_attractions':'attractions/attractions.csv','search_location':'locations/locations_coords.csv',
        'query_road_route_info':'transportation/distance_matrix.csv','recommend_restaurants':'restaurants/restaurants.csv',
        'query_restaurant_details':'restaurants/restaurants.csv'}
    cart_check=('Check whether the items in the shopping cart meet the requirements. '
        'If not, add the required items to the cart. If there are multiple possible solutions, '
        'choose the optimal one. The final result should be based on the items in the cart. '
        'If the task is already complete, then stop.')

    def __init__(self,row,vendor,scenario_dir,workdir):
        self.row=row;self.vendor=Path(vendor);self.source=Path(scenario_dir);self.work=Path(workdir)
        self.shopping=row['category']=='Shopping-EN';self.language='zh' if row['category']=='Travel-ZH' else 'en'
        if row['category'] not in {'Shopping-EN','Travel-EN','Travel-ZH'}:raise ValueError('Unknown planning category')
        self.domain='shoppingplanning' if self.shopping else 'travelplanning'
        inventory=json.loads((self.source/'scenario-inventory.json').read_text())
        if inventory['task_id']!=row['id']:raise ValueError('Scenario inventory belongs to a different task')
        if self.work.exists() and any(self.work.iterdir()):raise FileExistsError('Scenario work directory must be fresh')
        self.work.mkdir(parents=True,exist_ok=True)
        self.tool_dir=self.work/'tools';self.tool_dir.mkdir()
        registry=load_tools(self.vendor,self.domain,language=self.language)
        schema_file=self.vendor/self.domain/'tools'/('shopping_tool_schema.json' if self.shopping else f'tool_schema_{self.language}.json')
        raw_tools=json.loads(schema_file.read_text())
        self.tools=[tool if tool.get('type')=='function' and isinstance(tool.get('function'),dict)
                    else {'type':'function','function':tool} for tool in raw_tools]
        self.instances={}
        if self.shopping:
            for name in ('products.jsonl','user_info.json','cart.json'):
                shutil.copyfile(self.source/name,self.tool_dir/name)
            cfg={'database_path':str(self.tool_dir)}
            with (self.work/'official-tools.log').open('w') as log,contextlib.redirect_stdout(log):
                for name,cls in registry.items():self.instances[name]=cls(cfg=cfg)
        else:
            with (self.work/'official-tools.log').open('w') as log,contextlib.redirect_stdout(log):
                for name,cls in registry.items():
                    relative=self.travel_files[name];file=self.source/relative;cfg={'language':self.language}
                    if file.is_file():cfg['database_path']=str(file)
                    elif relative not in inventory['official_absent_files']:
                        raise FileNotFoundError('Extracted authorized-scenario database is unexpectedly missing')
                    # Match upstream _build_tool_config: absent files leave
                    # database_path unset; the unchanged tool returns no DB.
                    self.instances[name]=cls(cfg=cfg)
        if {tool['function']['name'] for tool in self.tools}!=set(self.instances):
            raise ValueError('Official tool schemas and implementations disagree')
        prompts=load_file_module('modern_dp_'+self.domain+'_prompts',self.vendor/self.domain/'agent/prompts.py')
        if self.shopping:system=getattr(prompts,f'SYSTEM_PROMPT_level{row["level"]}')
        else:
            system=prompts.get_system_prompt(self.language)
            # Use the official converter's schema/rules directly. No converter
            # client, additional model, hidden meta_info or answer is supplied.
            format_prompt=prompts.get_format_convert_prompt('en')
            schema=format_prompt.split('JSON Output Schema Definition',1)[1].split('Complete Example',1)[0]
            system+='\nFinal output override: submit the plan directly as a JSON object inside <JSON>...</JSON>; '
            system+='do not output Markdown or call a conversion service. Use the following official schema and field rules:\n'+schema
        self.initial_messages=[{'role':'system','content':system},{'role':'user','content':row['task']['query']}]
        self.max_calls=400 if self.shopping else 150

    def execute(self,call):
        # Instances were built only from the official fixed registry.
        value=self.instances[call['name']].call(json.dumps(call['arguments'],ensure_ascii=False))
        return value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,sort_keys=True)

    def state_digest(self):
        data=(self.tool_dir/'cart.json').read_bytes() if self.shopping else b'read-only-travel-database'
        return hashlib.sha256(data).hexdigest()

    def grade(self,messages,final_text):
        directory=self.work/'evaluation';directory.mkdir(exist_ok=True)
        if self.shopping:
            shutil.copyfile(self.source/'validation_cases.json',directory/'validation_cases.json')
            shutil.copyfile(self.tool_dir/'cart.json',directory/'cart.json')
            (directory/'messages.json').write_text(json.dumps({'messages':messages},ensure_ascii=False)+'\n')
            with (directory/'official-grader.log').open('w') as log,contextlib.redirect_stdout(log):
                return shopping_grade(self.vendor,directory)
        match=re.search(r'<JSON>\s*(.*?)\s*</JSON>',final_text,re.S)
        raw=match.group(1) if match else final_text
        try:plan=json.loads(raw)
        except (ValueError,TypeError):return {'all_constraints':0,'score':0.,'failure_type':'invalid_plan_JSON'}
        if not isinstance(plan,dict) or not isinstance(plan.get('daily_plans'),list):
            return {'all_constraints':0,'score':0.,'failure_type':'invalid_plan_structure'}
        try:
            with (directory/'official-grader.log').open('w') as log,contextlib.redirect_stdout(log):
                return travel_grade(self.vendor,self.row['task'],plan,self.source)
        except (KeyError,TypeError,ValueError,IndexError) as exc:
            return {'all_constraints':0,'score':0.,'failure_type':'invalid_plan_fields','error_class':type(exc).__name__}


def run_planning_episode(session,policy,*,seed=17,prefix_steps=None,reflection=None,thinking_token_cap=1536):
    """Local native-tool loop, replaying exact state and hiding transient guidance."""
    from .bfcl_env import parse_calls,visible_reply
    if thinking_token_cap not in (1536,4096):raise ValueError('Unsupported explicitly frozen planning budget')
    messages=copy.deepcopy(session.initial_messages);steps=[];prefix_steps=prefix_steps or []
    allowed=set(session.instances);attempts=legal=0;forced=False;final='';index=0
    phases=2 if session.shopping else 1
    for phase in range(phases):
        if phase:messages.append({'role':'user','content':session.cart_check})
        for _ in range(session.max_calls):
            replay=index<len(prefix_steps);normal=copy.deepcopy(messages);state=session.state_digest()
            teacher=copy.deepcopy(normal)
            if replay:
                old=prefix_steps[index]
                if old['messages']!=normal or old['environment_sha256']!=state:
                    raise ValueError('Planning replay did not reach the exact observed state')
                generated={k:old[k] for k in ('text','token_ids','thinking','think_closed')}
                trigger=old.get('trigger',False);teacher=copy.deepcopy(old.get('teacher_messages',normal))
            else:
                trigger=bool(reflection) and index==len(prefix_steps)
                if trigger:teacher.append({'role':'user','content':'Corrective strategy for this decision only:\n'+reflection})
                generated=policy.generate(teacher,session.tools,seed=seed+index,max_new_tokens=thinking_token_cap if policy.thinking else 256)
                # Determine output kind from the same prefix, without feedback.
                # Greedy final replies may extend to the separately frozen
                # 1024-token final cap; tool actions remain capped at 256.
                if not policy.thinking and '<tool_call>' not in generated['text'] and generated.get('truncated'):
                    extended=policy.generate(teacher,session.tools,seed=seed+index,max_new_tokens=1024)
                    if '<tool_call>' in extended['text']:raise RuntimeError('Output kind changed after deterministic extension')
                    generated=extended
            visible=visible_reply(generated['text']) if generated.get('think_closed',True) else '';calls=[];error=None
            attempts+=visible.count('<tool_call>')
            try:
                if not generated.get('think_closed',True):raise ValueError('Incomplete thinking')
                calls=parse_calls(visible,allowed);legal+=len(calls)
            except (ValueError,KeyError,TypeError) as exc:error=str(exc)
            record={'messages':normal,'teacher_messages':teacher,'environment_sha256':state,'phase':phase,
                    'tools':session.tools,'trigger':trigger,'replayed':replay,'calls':calls,'parse_error':error,
                    **{k:generated[k] for k in ('text','token_ids','thinking','think_closed')}}
            # Structured calls are rendered by the native chat template. Keep
            # the raw generated call in steps only, or history duplicates it.
            assistant={'role':'assistant','content':'' if calls else visible}
            if calls:
                assistant['tool_calls']=[{'id':f'call_{index}_{j}','type':'function','function':{
                    'name':call['name'],'arguments':json.dumps(call['arguments'],ensure_ascii=False)}} for j,call in enumerate(calls)]
            messages.append(assistant);results=[]
            for j,call in enumerate(calls):
                try:result=session.execute(call)
                except (ValueError,KeyError,TypeError) as exc:result='Error during execution: '+type(exc).__name__+': '+str(exc)
                results.append(result);messages.append({'role':'tool','tool_call_id':f'call_{index}_{j}','content':result})
            record['execution_results']=results;steps.append(record);index+=1
            if replay and results!=old['execution_results']:raise ValueError('Planning tool replay mismatch')
            if error:forced=True;break
            if not calls:final=visible;break
        else:forced=True
        if forced:break
    if index<len(prefix_steps):raise ValueError('Replay terminated before the requested prefix')
    grade=session.grade(messages,final)
    if forced:grade={**grade,'all_constraints':0,'failure_type':'invalid_or_incomplete_trajectory'}
    return {'task_id':session.row['id'],'success':bool(grade['all_constraints']),'grade':grade,
            'steps':steps,'messages':messages,'final_text':final,'forced_quit':forced,
            'tool_call_attempts':attempts,'legal_tool_calls':legal}
