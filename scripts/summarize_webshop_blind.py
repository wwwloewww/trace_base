"""Final-only analysis of the predeclared one-shot eight-group WebShop blind test."""
import json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from summarize_webshop_stage1 import metrics
from summarize_webshop_w2 import paired,holm,bootstrap_ci

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/webshop/test500_blind';EV=ROOT/'evidence/webshop/test500_blind'

def main():
    protocol=json.loads((EV/'protocol.json').read_text());protocol_sha=hashlib.sha256((EV/'protocol.json').read_bytes()).hexdigest()
    ids=protocol['task_ids'];cohorts={};archives=[];runtimes=[]
    for group in protocol['groups']:
        records={}
        for planfile in sorted((RUN/group).glob('*/plan.json')):
            folder=planfile.parent;plan=json.loads(planfile.read_text());receipt=json.loads((folder/'retrieval.json').read_text())
            assert receipt['worker_exit']==0 and receipt['full_oss_readback_verified']
            assert plan['protocol_sha256']==protocol_sha
            archives.append({**receipt,'result_object':plan['result_object']})
            out=folder/'retrieved/output/smoke';assert json.loads((out/'completed.json').read_text())['passed']
            actors=list(out.glob('rank-*/runtime.json'));assert len(actors)==plan['gpus']
            for file in actors:
                runtime=json.loads(file.read_text());assert 'MI308X' in runtime['device'] and runtime['transformers']=='4.57.6'
                assert runtime['group']==group and runtime['checkpoint_sha256']==plan['checkpoint_sha256']
                runtimes.append(runtime)
            found=[]
            for file in out.glob('rank-*/webshop-*.json'):
                if file.name.endswith('-upload-error.json'):continue
                row=json.loads(file.read_text());identifier=row['task_id'];assert identifier not in records
                assert row['split']=='test' and row['group']==group and row['checkpoint_step']==47 and not row['thinking'] and row['seed']==101
                assert row['protocol_sha256']==protocol_sha and row['checkpoint_sha256']==plan['checkpoint_sha256']
                assert all(t['generation']['settings']['max_new_tokens']==96 and not t['generation']['settings']['do_sample'] for t in row['turns'])
                assert len(row['turns'])<=15 and 0<=row['score']<=1
                records[identifier]=row;found.append(identifier)
            assert set(found)==set(plan['items'])
        assert set(records)==set(ids) and len(records)==500
        cohorts[group]=records
    for group,records in cohorts.items():
        for identifier,row in records.items():
            bare=cohorts['bare'][identifier]
            assert row['goal']==bare['goal'] and row['turns'][0]['state']==bare['turns'][0]['state']
    scores={g:np.array([r[i]['score'] for i in ids]) for g,r in cohorts.items()};groups={}
    for group,records in cohorts.items():
        rows=list(records.values());m=metrics(rows);buy=sum(any(t['action_type']=='click[Buy Now]' and t['admissible'] for t in r['turns']) for r in rows)
        m.update(buy_episodes=buy,purchase_precision=m['successes']/buy if buy else None,
            strict_success_ci95=bootstrap_ci((scores[group]==1).astype(float)),mean_score_ci95=bootstrap_ci(scores[group]),
            action_shares={v:m['action_types'].get(v,0)/m['steps'] for v in ('search','click[product]','click[option]','click[Buy Now]','click[details]','click[Back/Next/Prev]')})
        groups[group]=m
    tests={}
    for family,pairs in [('main10',protocol['main10']),('supplementary4',protocol['supplementary4'])]:
        rows=[{'candidate':a,'reference':b,**paired(scores[a],scores[b])} for a,b in pairs]
        for field,new in [('mcnemar_exact_two_sided_p','mcnemar_holm_p'),('paired_permutation_two_sided_p','permutation_holm_p')]:
            adjusted=holm([r[field] for r in rows])
            for row,value in zip(rows,adjusted):row[new]=value
        tests[family]=rows
    result={'protocol_sha256':protocol_sha,'groups':groups,'paired_tests':tests,'unique_episodes':4000,
        'external_api_calls':0,'new_training_runs':0,'checkpoints_selected_by_test':False,'WebShop_closed':True,'W3_authorized':False}
    (EV/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (EV/'archive-index.json').write_text(json.dumps(archives,indent=2)+'\n')
    (EV/'per-task-scores.json').write_text(json.dumps({g:[{'task_id':i,'score':float(scores[g][k])} for k,i in enumerate(ids)] for g in scores},indent=2)+'\n')
    lines=['# WebShop test-500 一次性盲测结果','',
        '固定官方 indices 0–499，与 1,400 道训练题及 100 道开发题交集均为 0。八组共 4,000 局，全部使用 MI308X、冻结 Qwen3-8B、no-think 贪婪 96 tokens、15 步；仅使用 Step 47，不重训、不挑步数。',
        '',f'协议 SHA-256：`{protocol_sha}`。所有结束归档通过 OSS 完整回读与远端 SHA-256 校验。零外部 API 调用。','',
        '| 组别 | Strict Success | 合法购买局数 | Purchase Precision | Mean Score | 重复查询局数 |',
        '|---|---:|---:|---:|---:|---:|']
    for group,m in groups.items():
        precision=f"{m['purchase_precision']:.2%}" if m['purchase_precision'] is not None else '未购买，未定义'
        lines.append(f"| {group} | {m['successes']}/500 ({m['strict_success_rate']:.2%}) | {m['buy_episodes']} | {precision} | {m['mean_score']:.6f} | {m['repeated_identical_query_episodes']} |")
    lines+=['','## 预设配对检验','', 'Bootstrap 为任务级配对重采样 20,000 次、seed 17；区间表示候选减参照。主检验族各自对成功率与连续分 p 值做 Holm10，附表单独做 Holm4，不混入主族。']
    for family,rows in tests.items():
        lines+=['',f'### {family}','','| 候选 − 参照 | 胜/负 | 成功率差 [95% CI] | 精确 McNemar p / 校正 | 连续分差 [95% CI] | 置换 p / 校正 |','|---|---:|---:|---:|---:|---:|']
        for r in rows:
            c=r['success_difference_ci95'];d=r['mean_score_difference_ci95']
            lines.append(f"| {r['candidate']} − {r['reference']} | {r['paired_wins']}/{r['paired_losses']} | {r['success_difference']*100:.2f} pp [{c[0]*100:.2f}, {c[1]*100:.2f}] | {r['mcnemar_exact_two_sided_p']:.5g} / {r['mcnemar_holm_p']:.5g} | {r['mean_score_difference']:.5f} [{d[0]:.5f}, {d[1]:.5f}] | {r['paired_permutation_two_sided_p']:.5g} / {r['permutation_holm_p']:.5g} |")
    lines+=['','## 六类动作分布','','| 组别 | search | product | option | Buy Now | details | back/next/prev |','|---|---:|---:|---:|---:|---:|---:|']
    for group,m in groups.items():lines.append('| '+group+' | '+' | '.join(f'{v:.2%}' for v in m['action_shares'].values())+' |')
    lines+=['','WebShop 正式封存；不启动 W3。原始轨迹与权重保留在私有 OSS，轻量统计见 `evidence/webshop/test500_blind/`。Retail 独立测试未读取。','']
    (ROOT/'reports/webshop_test500_blind_results.md').write_text('\n'.join(lines))
    (EV/'SEALED.json').write_text(json.dumps({'completed':True,'unique_episodes':4000,'protocol_sha256':protocol_sha,'no_W3':True},indent=2)+'\n')
    print(json.dumps({g:{k:m[k] for k in ('successes','buy_episodes','mean_score')} for g,m in groups.items()}))

if __name__=='__main__':main()
