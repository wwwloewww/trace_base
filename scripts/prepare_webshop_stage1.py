"""Build the native 1k Lucene environment, freeze IDs, and test real replay."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from dormant_kv.webshop_env import canonical,task_id,build_server,WebShopEpisode

ROOT=Path.cwd();WORK=ROOT/'work/webshop';SITE=WORK/'site'
RUN=ROOT/'runs/webshop/stage1_baseline_and_pools';EVIDENCE=ROOT/'evidence/webshop/stage1'
UPSTREAM=ROOT/'work/upstream/LEAFE'

def digest_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    import jdk4py
    os.environ['JAVA_HOME']=str(jdk4py.JAVA_HOME)
    assert sys.version_info[:2]==(3,10),'Use this project WebShop uv environment'
    source=UPSTREAM/'agent_system/environments/env_package/webshop/webshop'
    if not (SITE/'web_agent_site').exists():
        shutil.copytree(source/'web_agent_site',SITE/'web_agent_site',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (SITE/'data').mkdir(exist_ok=True)
    downloads=json.loads((WORK/'data/download-manifest.json').read_text())
    for row in downloads['files']:
        path=WORK/'data'/row['filename'];assert digest_file(path)==row['sha256']
        dest=SITE/'data'/row['filename']
        if dest.exists():assert digest_file(dest)==row['sha256']
        else:shutil.copy2(path,dest)
    sys.path.insert(0,str(SITE))
    from web_agent_site.engine.engine import load_products
    engine=SITE/'search_engine';docs=engine/'resources_1k';docs.mkdir(parents=True,exist_ok=True)
    products,*_=load_products(str(SITE/'data/items_shuffle_1000.json'),str(SITE/'data/items_ins_v2_1000.json'),num_products=1000,human_goals=False)
    document_file=docs/'documents.jsonl'
    if not document_file.exists():
        rows=[]
        for p in products:
            options=', and '.join(f"{name}: {', '.join(values)}" for name,values in p.get('options',{}).items())
            rows.append({'id':p['asin'],'contents':' '.join([p['Title'],p['Description'],p['BulletPoints'][0],options]).lower(),'product':p})
        document_file.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    index=engine/'indexes_1k'
    if not list(index.glob('segments_*')):
        env={**os.environ,'PYTHONPATH':str(SITE)}
        subprocess.run([sys.executable,'-m','pyserini.index.lucene','--collection','JsonCollection','--input',str(docs),
            '--index',str(index),'--generator','DefaultLuceneDocumentGenerator','--threads','1',
            '--storePositions','--storeDocvectors','--storeRaw'],env=env,check=True)
    runtime=build_server(SITE,SITE/'data');server=runtime[1];n=len(server.goals)
    assert n>=800,'Native catalogue must provide >=500 sealed +100 dev +200 train tasks'
    manifest=ROOT/'manifests/webshop_stage1.json'
    if not manifest.exists():
        population=list(range(500,min(5500,n)));dev=sorted(random.Random(101).sample(population,100))
        pool=[i for i in population if i not in set(dev)];cohort=random.Random(17).sample(pool,200)
        test=[task_id(i) for i in range(500)]
        assert json.loads((EVIDENCE/'sealed-test-ids.json').read_text())==test
        payload={'schema':1,'upstream_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=UPSTREAM,text=True).strip(),
            'data_size':'small','environment_seed':1000,'human_goals':False,'goal_count':n,'product_count':len(products),
            'partitions':{'train':[task_id(i) for i in range(500,n) if i not in set(dev)],'dev':[task_id(i) for i in dev],'test':test},
            'train_cohort':[task_id(i) for i in cohort],'dev_cohort':[task_id(i) for i in dev],
            'train_selection_seed':17,'dev_selection_seed':101,'inference_seed':101,'max_steps':15,'history_length':2,
            'collection':{'max_depth':3,'max_branches':16,'max_solutions':3,'period':5,'temperature':.7,'top_p':.95},
            'assets':downloads['files']}
        payload['manifest_sha256']=hashlib.sha256(canonical(payload).encode()).hexdigest()
        manifest.write_text(json.dumps(payload,indent=2)+'\n')
    frozen=json.loads(manifest.read_text());assert frozen['goal_count']==n
    RUN.mkdir(parents=True,exist_ok=True);EVIDENCE.mkdir(parents=True,exist_ok=True)
    replay=[];raw=[]
    for identifier in frozen['train_cohort'][:2]:
        first=WebShopEpisode(SITE,SITE/'data',manifest,identifier,'train',runtime=runtime)
        states=[first.current];actions=['search[<r>]'];states.append(first.step(actions[-1]))
        product=next((a for a in first.current.actions if a.startswith('click[b')),None)
        assert product,'Native random search must return product links'
        actions.append(product);states.append(first.step(product))
        navigation={'click[buy now]','click[description]','click[features]','click[reviews]','click[attributes]','click[back to search]'}
        option=next((a for a in first.current.actions if a not in navigation and not a.startswith('search[')),None)
        if option:actions.append(option);states.append(first.step(option))
        assert 'click[buy now]' in first.current.actions
        actions.append('click[buy now]');states.append(first.step(actions[-1]))
        second=WebShopEpisode(SITE,SITE/'data',manifest,identifier,'train',runtime=build_server(SITE,SITE/'data'))
        other=[second.current]
        for action in actions:other.append(second.step(action))
        assert states==other,'Native observation/button/score replay diverged'
        replay.append({'task_id':identifier,'actions':actions,'state_sha256':[s.sha256 for s in states],
            'observations_character_equal':True,'buttons_equal':True,'scores_equal':True,'terminal_score':states[-1].score})
        from dataclasses import asdict
        raw.append({'task_id':identifier,'actions':actions,'first':[asdict(s) for s in states],'second':[asdict(s) for s in other]})
    (RUN/'environment-replay.json').write_text(json.dumps(raw,indent=2)+'\n')
    packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    result={'native_replay_passed':True,'replays':replay,'catalogue_input_products':1000,'loaded_products':len(products),
        'goal_count':n,'environment_seed':1000,'human_goals':False,'packages':packages,
        'java_home_package':'jdk4py','spacy_model':json.loads((WORK/'spacy-model-verified.json').read_text()),
        'documents_sha256':digest_file(document_file),'index_files':{str(p.relative_to(index)):digest_file(p) for p in sorted(index.rglob('*')) if p.is_file()},
        'manifest_sha256':frozen['manifest_sha256'],'partition_counts':{k:len(v) for k,v in frozen['partitions'].items()},
        'partition_ids_sha256':{k:hashlib.sha256(canonical(v).encode()).hexdigest() for k,v in frozen['partitions'].items()},
        'split_intersections':{'train_dev':[],'train_test':[],'dev_test':[]},'test_sessions_opened':0,'training_authorized':False}
    (EVIDENCE/'environment-preflight.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Native replay passed:',len(replay),'tasks; catalogue',len(products),'goals',n,'partitions',result['partition_counts'],flush=True)

if __name__=='__main__':main()
