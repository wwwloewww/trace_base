"""Prespecified paired task statistics; no checkpoint or protocol selection."""
import itertools
import math
import numpy as np


def _values(values):
    result=np.asarray(values,dtype=np.float64)
    if result.ndim!=1 or not len(result) or not np.isfinite(result).all():raise ValueError('Finite one-dimensional task observations required')
    return result


def mean_ci(values,*,replicates=20000,seed=17):
    values=_values(values)
    if type(replicates) is not int or replicates<1:raise ValueError('Positive resampling count required')
    rng=np.random.default_rng(seed);samples=[]
    for start in range(0,replicates,1000):
        size=min(1000,replicates-start)
        samples.append(values[rng.integers(0,len(values),size=(size,len(values)))].mean(axis=1))
    draws=np.concatenate(samples)
    return {'mean':float(values.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist(),
            'tasks':len(values),'bootstrap_replicates':replicates,'bootstrap_seed':seed}


def exact_mcnemar(candidate,reference):
    candidate=_values(candidate);reference=_values(reference)
    if (candidate.shape!=reference.shape or not np.isin(candidate,[0,1]).all()
            or not np.isin(reference,[0,1]).all()):raise ValueError('Paired binary outcomes required')
    delta=candidate-reference;wins=int((delta>0).sum());losses=int((delta<0).sum());n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    return {'wins':wins,'losses':losses,'ties':len(delta)-n,'mcnemar_exact_two_sided_p':p}


def paired_binary(candidate,reference,*,replicates=20000,seed=17):
    candidate=_values(candidate);reference=_values(reference)
    stats=exact_mcnemar(candidate,reference)
    interval=mean_ci(candidate-reference,replicates=replicates,seed=seed)
    return {**stats,'success_difference':interval['mean'],'ci95':interval['ci95'],
            'tasks':interval['tasks'],'bootstrap_replicates':replicates,'bootstrap_seed':seed}


def paired_score(candidate,reference,*,replicates=20000,seed=17):
    candidate=_values(candidate);reference=_values(reference)
    if candidate.shape!=reference.shape or ((candidate<0)|(candidate>1)|(reference<0)|(reference>1)).any():
        raise ValueError('Paired programmatic scores must be in [0,1]')
    delta=candidate-reference;nonzero=delta[delta!=0];observed=abs(delta.sum());hits=0
    if len(nonzero)<=16:
        permutations=2**len(nonzero)
        for signs in itertools.product((-1,1),repeat=len(nonzero)):
            hits+=abs(float(np.dot(signs,nonzero)))>=observed-1e-12
        p=hits/permutations;method='exact paired sign permutation'
    else:
        permutations=replicates;rng=np.random.default_rng(seed)
        for start in range(0,replicates,1000):
            size=min(1000,replicates-start);signs=rng.integers(0,2,size=(size,len(nonzero)))*2-1
            hits+=int((np.abs(signs@nonzero)>=observed-1e-12).sum())
        p=(hits+1)/(permutations+1);method='Monte Carlo paired sign permutation with plus-one correction'
    interval=mean_ci(delta,replicates=replicates,seed=seed)
    return {'score_difference':interval['mean'],'ci95':interval['ci95'],'paired_permutation_two_sided_p':p,
            'permutation_method':method,'permutations':permutations,'tasks':len(delta),
            'bootstrap_replicates':replicates,'bootstrap_seed':seed}


def holm_frozen_family(pvalues):
    """Retain untested predefined-skip hypotheses as conservative p=1 slots."""
    values=[1. if p is None else float(p) for p in pvalues]
    if not values or any(not math.isfinite(p) or not 0<=p<=1 for p in values):raise ValueError('Valid family p-values required')
    ordered=sorted(range(len(values)),key=lambda i:values[i]);adjusted=[None]*len(values);previous=0.
    for rank,index in enumerate(ordered):
        previous=max(previous,min(1.,(len(values)-rank)*values[index]));adjusted[index]=previous
    return [None if p is None else adjusted[i] for i,p in enumerate(pvalues)]
