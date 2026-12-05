"""Fit independent L2-PU gates on the frozen ALFWorld training cohort."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .baseline import QwenPolicy
from .calibrate_sparse_fusion import (FAMILIES, checkpoint_tensors, get_inputs, select_candidate,
                                      threshold_gate)
from .trigger_fusion import equal_cache_bits, pu_active_weights, pu_cache, pu_prompt_features


POOLS = ('full', 'head64_tail1_full', 'head48')
REGULARIZERS = (.05, .2, 1., 5.)
THRESHOLDS = (.55, .65, .75, .85)
TEMPERATURES = (.2, .5, 1.)
TOLERANCE = 1e-6


def pool_prompts(policy, prompts, batch_size=8):
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    chunks = []
    for start in range(0, len(order), batch_size):
        batch = [[{'role':'user','content':prompts[j]}] for j in order[start:start+batch_size]]
        ids = policy.tokenizer.apply_chat_template(batch, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False, padding=True, return_dict=True,
                                                  return_tensors='pt').to(policy.model.device)
        chunks.append(tuple(value.cpu() for value in pu_prompt_features(policy.model,ids)))
    restore = torch.tensor(order).argsort()
    return [torch.cat(parts)[restore] for parts in zip(*chunks,strict=True)]


def fit_module(positive, unlabeled, positive_ids, background_ids):
    """Fit each LOTO fold and full model. Only this module's positives enter optimization."""
    held_tasks = [*dict.fromkeys(positive_ids), None]
    positive_keep = torch.tensor([[s!=t for s in positive_ids] for t in held_tasks], device=positive.device)
    background_keep = torch.tensor([[s!=t for s in background_ids] for t in held_tasks], device=positive.device)
    if not background_keep.all():
        raise ValueError('Frozen background and positive task IDs must be disjoint after the exclusion mask')
    positive_weight = positive_keep.double()
    positive_weight /= positive_weight.sum(1,keepdim=True)
    background_weight = background_keep.double()
    background_weight /= background_weight.sum(1,keepdim=True)
    example_weights = torch.cat((positive_weight,background_weight),dim=1).repeat(len(REGULARIZERS),1)
    direction = positive.new_ones(len(positive)+len(unlabeled))
    direction[len(positive):] = -1
    inputs = torch.cat((positive,unlabeled),dim=0)
    lam = positive.new_tensor(REGULARIZERS).repeat_interleave(len(held_tasks))
    fit_count = len(lam)
    width = inputs.size(1)

    # Fold objectives are separable. Batch their loss and gradient evaluations.
    solution = inputs.new_zeros((fit_count,width+1),requires_grad=True)
    optimizer = torch.optim.LBFGS([solution], max_iter=200, history_size=12, tolerance_grad=1e-9,
                                  tolerance_change=1e-15, line_search_fn='strong_wolfe')

    def objective():
        u, b = solution[:,:-1], solution[:,-1:]
        signed = (u @ inputs.T + b) * direction
        loss = (F.softplus(-signed) * example_weights).sum(1) + .5 * lam * u.square().sum(1)
        derivative = -(-signed).sigmoid() * direction * example_weights
        gradients = torch.cat((derivative @ inputs + lam[:,None]*u, derivative.sum(1,keepdim=True)),dim=1)
        return loss,gradients

    @torch.enable_grad()
    def closure():
        with torch.no_grad():
            loss,gradients = objective()
            solution.grad = gradients
        return loss.sum()

    optimizer.step(closure)
    with torch.no_grad():
        losses,gradient = objective()
        norm = gradient.norm(dim=1)
        # Restart the quasi-Newton history with tighter tolerances if needed.
        if float(norm.max())>=TOLERANCE:
            optimizer = torch.optim.LBFGS([solution], max_iter=300, history_size=18, tolerance_grad=1e-10,
                                          tolerance_change=1e-17, line_search_fn='strong_wolfe')
            optimizer.step(closure)
            losses,gradient = objective()
            norm = gradient.norm(dim=1)
        if not torch.isfinite(norm).all() or float(norm.max())>=TOLERANCE:
            raise RuntimeError(f'PU fitting exceeded gradient tolerance: {float(norm.max()):.3g}')
        result = solution.detach().reshape(len(REGULARIZERS),len(held_tasks),width+1)
        index = torch.tensor([held_tasks.index(task) for task in positive_ids],device=inputs.device)
        loto = (result[:,index,:-1]*positive[None]).sum(-1)+result[:,index,-1]
    return {'loto':loto.cpu(), 'full':result[:,-1].cpu(), 'max_gradient':float(norm.max()),
            'fits':fit_count, 'held_out_tasks':len(held_tasks)-1, 'minimum_loss':float(losses.min()),
            'excluded_background_entries':int((~background_keep).sum())}


def module_scores(trained, positive, slices, index):
    logits = []
    for family in FAMILIES:
        module = trained[family]
        full = module['full'][index]
        values = positive @ full[:-1] + full[-1]
        values[slices[family]] = module['loto'][index]
        logits.append(values)
    return torch.stack(logits,dim=1)


def summarize(logits, slices, threshold, beta):
    weights = pu_active_weights(logits,threshold,beta)
    rows = {}
    for index, family in enumerate(FAMILIES):
        family_slice = slices[family]
        own = weights[family_slice]
        others = [i for i in range(len(FAMILIES)) if i!=index]
        removed = pu_active_weights(logits[family_slice][:,others],threshold,beta)
        null = removed[:,0]
        rows[family] = {'states':len(null), 'mean_weights':dict(zip(FAMILIES,own[:,1:].mean(0).tolist())),
                        'null_weight':float(own[:,0].mean()),
                        'removed_null_weight':float(null.mean()),
                        'removed_null_only_fraction':float(null.mean()),
                        'removed_exact_init_on_empty_fraction':float(null.mean()),
                        'removed_empty_count':int(null.sum())}
    target = min(row['mean_weights'][f] for f,row in rows.items())
    off = max(w for f,row in rows.items() for m,w in row['mean_weights'].items() if m!=f)
    null = min(row['removed_null_weight'] for row in rows.values())
    return {'families':rows, 'min_target':target, 'max_off':off, 'min_removed_null':null,
            'targets_met':threshold_gate(target,off,null)}


def export_assets(output, lock, fit, background, base, residuals, originals):
    index = REGULARIZERS.index(lock['regularizer'])
    tensors = {'pu.pooling':torch.tensor(POOLS.index(lock['pooling'])), 'pu.background':background.cpu(),
               'pu.threshold':torch.tensor(lock['threshold'],dtype=torch.float64),
               'beta':torch.tensor(lock['beta'],dtype=torch.float64)}
    tensors.update({f'base.{k}':v.cpu() for k,v in base.items()})
    for f in FAMILIES:
        prefix = f'module.{f}'
        u = fit[f]['full'][index]
        tensors.update({f'{prefix}.u':u[:-1].clone(),f'{prefix}.b':u[-1].clone()})
        tensors.update({f'{prefix}.{key}':tensor.cpu() for key,tensor in residuals[f].items()})
        tensors.update({f'{prefix}.exact_{key}':tensor for key,tensor in originals[f].items()})
    shas = {}
    for role, data in (('full',tensors),('hot',{k:v for k,v in tensors.items() if not k.startswith('module.Heat.')})):
        path = output / f'fusion-{role}.safetensors'
        save_file(data,path)
        shas[role] = hashlib.sha256(path.read_bytes()).hexdigest()
    return shas


def run(args):
    start = monotonic()
    spec = json.loads(args.spec.read_text())
    background, cohorts = get_inputs(spec,args.spec.parent)
    if torch.cuda.device_count()!=1 or 'MI308X' not in torch.cuda.get_device_name():
        raise RuntimeError('Expected one visible MI308X')
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(8)
    policy = QwenPolicy(args.model_dir)
    policy.model.requires_grad_(False)
    policy.tokenizer.padding_side = 'right'
    base,residuals = checkpoint_tensors(args.model_dir,spec,policy.model.device)
    originals = {f:load_file(args.model_dir/f'{f.lower()}.safetensors') for f in FAMILIES}
    originals_gpu = {f:{k:v.to(policy.model.device) for k,v in state.items()} for f,state in originals.items()}
    _,empty = pu_cache(base,residuals,originals_gpu,dict.fromkeys(FAMILIES,0.))
    if not equal_cache_bits(empty,base):
        raise ValueError('Empty active set changed original Init KV bits')
    for f in FAMILIES:
        _,exact = pu_cache(base,residuals,originals_gpu,{m:float(m==f) for m in FAMILIES})
        if not equal_cache_bits(exact,originals_gpu[f]):
            raise ValueError('Single active module lost original checkpoint bits')
    del originals_gpu

    positive = [row for cohort in cohorts.values() for row in cohort]
    prompts = [r['prompt'] for r in background] + [r['student_prompt'] for r in positive]
    with torch.no_grad():
        pooled = pool_prompts(policy,prompts)
    print('Frozen features extracted', [tuple(x.shape) for x in pooled], flush=True)
    starts = [0]
    for f in FAMILIES:
        starts.append(starts[-1] + len(cohorts[f]))
    slices = {f:slice(a,b) for f,a,b in zip(FAMILIES,starts[:-1],starts[1:],strict=True)}
    background_ids = [r['task_id'] for r in background]
    grid, artifacts, fits = [], {}, {}
    for name, features in zip(POOLS,pooled,strict=True):
        background_raw = features[:len(background)].to(policy.model.device,dtype=torch.float64)
        mean_bg = background_raw.mean(0)
        unlabeled = F.normalize(background_raw-mean_bg,dim=1)
        samples = F.normalize(features[len(background):].to(policy.model.device,dtype=torch.float64)-mean_bg,dim=1)
        trained = {f:fit_module(samples[slices[f]],unlabeled,[r['task_id'] for r in cohorts[f]],background_ids)
                   for f in FAMILIES}
        fits[name] = {f:{k:v for k,v in fit.items() if k not in ('loto','full')} for f,fit in trained.items()}
        artifacts[name] = trained,mean_bg
        for i,lam in enumerate(REGULARIZERS):
            logits = module_scores(trained,samples.cpu(),slices,i)
            for threshold in THRESHOLDS:
                for beta in TEMPERATURES:
                    grid.append({'pooling':name,'regularizer':lam,'threshold':threshold,'beta':beta,
                                 **summarize(logits,slices,threshold,beta)})
        print(name,'max gradient',max(f['max_gradient'] for f in trained.values()),flush=True)

    lock = select_candidate(grid)
    args.output.mkdir(parents=True,exist_ok=False)
    hashes = export_assets(args.output,lock,*artifacts[lock['pooling']],base,residuals,originals) if lock else {}
    result = {'split':'train', 'holdout_unit':'task_id', 'device':torch.cuda.get_device_name(), 'visible_gpus':1,
              'positive_count':len(positive), 'positive_unique_tasks':len({r['task_id'] for r in positive}),
              'background_count':len(background), 'inputs':spec, 'candidates':grid, 'fit_diagnostics':fits,
              'exact_init_empty_verified':True, 'exact_checkpoint_singleton_verified':True,
              'locked':lock, 'targets_met':lock is not None, 'artifact_sha256':hashes,
              'selection_rule':'max min_target, min max_off, max min_removed_null, grid order; passing configurations only',
              'seconds':monotonic()-start}
    (args.output/'calibration.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
