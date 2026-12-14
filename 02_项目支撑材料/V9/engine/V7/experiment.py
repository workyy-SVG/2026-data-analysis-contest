"""Offline, stratified household mail experiment. No real trial data are bundled."""
from pathlib import Path
import numpy as np
import pandas as pd
import argparse
from scipy.stats import norm

def assign(frame,seed):
    d = frame[['household','stratum']].sort_values(['stratum','household']).reset_index(drop=True)
    if d.isna().any().any() or not d.household.is_unique:
        raise ValueError('Require one row per household and complete strata')
    rng = np.random.default_rng(seed)
    d['extra_mail'] = 0
    for _,g in d.groupby('stratum'):
        if len(g)<4:
            raise ValueError('Pre-specify strata with at least four households')
        d.loc[rng.choice(g.index,len(g)//2,replace=False),'extra_mail'] = 1
    return d

def estimate(d,obs):
    if set(d.household)!=set(obs.household) or not d.extra_mail.isin([0,1]).all():
        raise ValueError('Cannot discard assigned households')
    z = d.merge(obs[['household','margin30']],on='household',validate='one_to_one')
    if not np.isfinite(z.margin30).all() or z.stratum.isna().any():
        raise ValueError('Resolve missing outcomes before analysis')
    delta = var = 0
    for _,g in z.groupby('stratum'):
        a,b = [g.margin30[g.extra_mail==i] for i in [1,0]]
        if min(len(a),len(b))<2:
            raise ValueError('Each arm needs at least two observations per stratum')
        w = len(g)/len(z)
        delta += w*(a.mean()-b.mean())
        var += w*w*(a.var()/len(a)+b.var()/len(b))
    return dict(ITT=delta,lo=delta-1.96*np.sqrt(var),hi=delta+1.96*np.sqrt(var))

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('roster')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--outcomes')
    p.add_argument('--allocation',required=True)
    args = p.parse_args()
    read = lambda f: pd.read_csv(f,dtype={'household':str,'stratum':str})
    d = assign(read(args.roster),args.seed)
    if args.outcomes:
        pd.testing.assert_frame_equal(d,read(args.allocation))
        print(estimate(d,read(args.outcomes)))
    else:
        d.to_csv(Path(args.allocation),mode='x',index=False)
