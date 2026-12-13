"""Solve A4. Run after forecast and response, from any working directory."""
from pathlib import Path
from itertools import product
import json
import os
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
WORK = OUT.parent
ROOT = WORK.parent
data_dir = os.environ.get('A_CONTEST_DATA')
DATA = (Path(data_dir) if data_dir
        else next(p.parent for p in ROOT.rglob('附件1_月度销售与经营数据.xlsx')))
X = ['mail', 'page', 'phone', 'print', 'service']
Y = ['men', 'women', 'jewel']
MONTH = ['AUG', 'SEP', 'OCT', 'NOV', 'DEC']
UNIT = np.array([1, 1, 1, .01, 1])
CAP = [0, 3]


def dd(frame, spec):
    tab = frame[frame.spec == spec].pivot(index='input', columns='category', values='estimate')
    return tab.loc[X, Y].to_numpy()


def balanced_round(values, target=None):
    if target is None:
        return np.rint(values).astype(int)
    floors = np.floor(values + 1.e-8).astype(int)
    remaining = round(target) - floors.sum()
    order = np.argsort(-(values - floors), kind='stable')
    floors[order[:remaining]] += 1
    return floors


def solve(baseline, beta, ref, lo, hi):
    """Use tick units for resource quantities. Value = original sales units."""
    chosen = ref.copy()
    cost_caps, choices = {}, {}
    for j, key in enumerate(X):
        old = ref[:, j]
        low, high = lo[:, j], hi[:, j]
        exponent = beta[j, :]

        def increment_values(q):
            return np.sum(baseline * np.expm1(np.log(q[:, None] / old[:, None]) * exponent), axis=1)

        def marginal(k):
            # Value at k minus value at k-1, computed without cancellation.
            k = np.maximum(k[:, None], 2)
            return (baseline * ((k - 1) / old[:, None]) ** exponent
                    * np.expm1(exponent * np.log1p(1 / (k - 1)))).sum(axis=1)

        if j in CAP:
            assert np.all((exponent > 0) & (exponent < 1))
            cap = min(old.sum(), high.sum())
            # Separable strictly concave returns: keep the cap largest unit increments.
            # Find the price of the last selected tick by two nested binary searches.
            left, right = 0.0, float(marginal(low + 1).max()) + 1
            def units_above(price):
                a, b = low.copy(), high.copy()
                while np.any(b > a):
                    middle = (a + b + 1) // 2
                    take = marginal(middle) >= price
                    a, b = np.where(take, middle, a), np.where(take, b, middle - 1)
                return a

            for _ in range(53):
                mid = (left + right) / 2
                if units_above(mid).sum() > cap:
                    left = mid
                else:
                    right = mid
            q = units_above(right)
            while q.sum() < cap:
                q[np.argmax(np.where(q < high, marginal(q + 1), -np.inf))] += 1
            chosen[:, j] = q
            removable, addable = q > low, q < high
            last_tick = np.min(marginal(q)[removable])
            next_tick = np.max(marginal(q + 1)[addable]) if addable.any() else 0
            assert last_tick + 1.e-8 >= next_tick
            cost_caps[key] = float(last_tick / UNIT[j])
        else:
            limits = []
            for i in range(5):
                levels = np.arange(low[i], high[i] + 1)
                sales = np.expm1(np.log(levels[:, None]/old[i]) * exponent) @ baseline[i]
                best = np.argmax(sales)
                chosen[i, j] = levels[best]
                if best:
                    limits.append(np.min((sales[best] - sales[:best]) / (levels[best] - levels[:best])))
            cost_caps[key] = float(min(limits)) if limits else None
        choices[key] = increment_values(chosen[:, j])
    return chosen, cost_caps, np.array(list(choices.values())).T


def score_candidates(nominal, ref, scenario_ref, beta, lag):
    """Six execution levels per resource, with matched whole five-month scenarios."""
    levels = np.linspace(0, 1, 6)
    count = scenario_ref.shape[0]
    schedules = np.empty((5, 6, 5), int)
    gains = np.zeros((2, 5, 6, count))
    for j in range(5):
        for a, weight in enumerate(levels):
            v = ref[:, j] * (1-weight) + nominal[:, j] * weight
            target = v.sum() if j in CAP else None
            z = balanced_round(v, target)
            schedules[j, a] = z
            logratio = np.log(z / ref[:, j])[:, None]
            gains[0,j,a] = (scenario_ref * np.expm1(logratio * beta[j])).sum(axis=(1,2))
            gains[1,j,a] = (scenario_ref[:,1:] * np.expm1(logratio[:-1] * lag[j])).sum(axis=(1,2))
    paths = np.array(list(product(range(6), repeat=5)))
    values = sum(gains[:,j,paths[:,j],:] for j in range(5))  # model x package x origin
    tail = int(np.ceil(.1 * count))
    lower = np.mean(np.sort(values, axis=2)[:,:,:tail], axis=2)
    target = lower.min(axis=0)
    # Tie-break by current-response mean.
    ids = np.where(target >= target.max()-1e-8)[0]
    best = ids[np.argmax(values[0,ids].mean(axis=1))]
    best_path = paths[best]
    chosen = np.stack([schedules[j,best_path[j]] for j in range(5)],axis=1)
    pd.DataFrame(np.column_stack([levels[paths],values.mean(2).T,lower.T,target]),
         columns=X+['mean_now','mean_later','tail_now','tail_later','floor']).to_csv(OUT/'frontier.csv',index=False)
    summary = []
    base_totals = scenario_ref.sum(axis=(1,2))
    single_ids = [(key, int(np.flatnonzero((paths == np.eye(5,dtype=int)[j]*5).all(axis=1))[0])) for j,key in enumerate(X)]
    for policy,idx in [('baseline',0),('nominal',len(paths)-1),('robust',best)] + single_ids:
        for s,model in enumerate(['current','lag1']):
            lift = values[s,idx]
            total = base_totals + lift
            summary.append({'policy':policy,'spec':model,'mean_sales':total.mean(),
                            'q10_sales':np.quantile(total,.1),'mean_lift':lift.mean(),
                            'tailmean_lift':lower[s,idx],'p_below_base':(lift < -1e-8).mean()})
    return chosen, levels[best_path], pd.DataFrame(summary)


def main():
    history = pd.read_excel(next(DATA.glob('附件1*.xlsx')),sheet_name='MonthlyData').dropna()
    history['month'] = history.DATE_.str.split().str[0]
    history['year'] = history.DATE_.str.split().str[1].astype(int)
    ref_raw = history[(history.year == 1997) & history.month.isin(MONTH)].set_index('month').loc[MONTH,X]
    ref = np.rint(ref_raw.to_numpy() / UNIT).astype(int)
    lower = np.rint(history[X].min().to_numpy()/UNIT).astype(int)
    upper = np.rint(history[X].max().to_numpy()/UNIT).astype(int)
    lo = np.tile(lower, (5,1))
    hi = np.tile(upper, (5,1))
    betas = pd.read_csv(WORK/'response'/'response.csv')
    beta, lag = dd(betas,'current'), dd(betas,'lag1')
    forecasts = pd.read_csv(WORK/'forecast'/'附件5_预测结果.csv')
    demand = forecasts[Y].to_numpy()
    # Demand anchor assumption: typical inputs = monthly median of 1995--1997.
    anchor = history[history.year.between(1995,1997)].groupby('month')[X].median().loc[MONTH].to_numpy()
    nominal_ref = demand * np.exp(np.log(ref_raw.to_numpy()/anchor) @ beta)
    nominal, cost, gains = solve(nominal_ref, beta, ref, lo, hi)
    anchor_check, _, anchor_gains = solve(demand, beta, ref, lo, hi)
    local_lo = np.maximum(lo,np.ceil(ref * .8-1e-8).astype(int))
    local_hi = np.minimum(hi,np.floor(ref * 1.2+1e-8).astype(int))
    local, _, local_gains = solve(nominal_ref,beta,ref,local_lo,local_hi)
    hist = pd.read_csv(WORK/'forecast'/'selected_oof.csv')
    hist['ratio'] = hist.y/hist.pred
    paths = hist.pivot(index='origin',columns=['h','category'],values='ratio')
    paths = paths.reindex(columns=pd.MultiIndex.from_product([range(1,6),Y])).dropna()
    err = paths.to_numpy().reshape(-1,5,3)
    err = err / err.mean(axis=0)
    robust, intensities, risk = score_candidates(nominal,ref,nominal_ref[None,:,:]*err,beta,lag)
    # With fixed demand and policy, change response estimates one year at a time.
    estimates = pd.read_csv(WORK/'response'/'year_out.csv')
    sensitivity = []
    for (year,delay),group in estimates.groupby(['year','lag']):
        coef = group.pivot(index='input',columns='category',values='beta').loc[X,Y].to_numpy()
        for key,plan in [('nominal',nominal),('robust',robust)]:
            ratio = np.log(plan/ref)[:5-delay]
            gains_year = nominal_ref[delay:,None,:]*np.expm1(ratio[:,:,None]*coef)
            sensitivity.append([year,delay,key,gains_year.sum(),*gains_year.sum(axis=(0,2))])
    pd.DataFrame(sensitivity,columns=['year','lag','policy','gain']+X).to_csv(OUT/'sensitivity.csv',index=False)
    def save_plan(name, plan):
        assert np.all((plan>=lo) & (plan<=hi))
        assert np.all(plan[:,CAP].sum(axis=0)<=ref[:,CAP].sum(axis=0))
        table = forecasts[['DATE_']].copy()
        for j, key in enumerate(X):
            table[key] = plan[:,j] * UNIT[j] if j == 3 else plan[:,j]
        table.to_csv(OUT/name,encoding='utf-8-sig',index=False,float_format='%.2f')
    def lift(plan):
        single = np.expm1(np.log(plan/ref)[:,:,None]*beta[None,:,:])
        return (nominal_ref[:,None,:]*single).sum(axis=2)
    def multiplicative(plan):
        return (nominal_ref * np.expm1(np.log(plan/ref)@beta)).sum()
    for name, plan in [('附件7_配置方案.csv',robust),('nominal.csv',nominal),('reference.csv',ref),('local20.csv',local)]:
        save_plan(name,plan)
    risk.to_csv(OUT/'risk.csv',index=False)
    totals = pd.DataFrame({'month':MONTH,'base':nominal_ref.sum(axis=1),'nominal':nominal_ref.sum(axis=1)+gains.sum(axis=1),
                           'robust':nominal_ref.sum(axis=1)+lift(robust).sum(axis=1)})
    totals.to_csv(OUT/'totals.csv',index=False)
    single = pd.DataFrame({'input':X,'gain':gains.sum(axis=0),'pct':100*gains.sum(axis=0)/nominal_ref.sum(),
                           'cost_max':[cost[k] for k in X],'robust_factor':intensities})
    single.to_csv(OUT/'single.csv',index=False)
    # Marginal returns and opportunity cost for one unit moved between months.
    marginal_plus = (nominal_ref[:,None,:] * np.expm1(np.log1p(1/ref)[:,:,None]*beta)).sum(axis=2)/UNIT
    marginal_minus = -(nominal_ref[:,None,:] * np.expm1(np.log1p(-1/ref)[:,:,None]*beta)).sum(axis=2)/UNIT
    pd.DataFrame(marginal_plus,index=MONTH,columns=X).to_csv(OUT/'marginal_plus.csv')
    pd.DataFrame(marginal_minus,index=MONTH,columns=X).to_csv(OUT/'marginal_minus.csv')
    summary = {'risk_origins':len(paths),'tail_origins':int(np.ceil(.1*len(paths))),
               'lo':lower*UNIT,'hi':upper*UNIT,'caps':ref[:,CAP].sum(axis=0)*UNIT[CAP],
               'local20_gain':local_gains.sum(),'ref_as_anchor_gain':anchor_gains.sum(),
               'ref_as_anchor_base':demand.sum(),'multiplicative_nominal_gain':multiplicative(nominal),
               'multiplicative_robust_gain':multiplicative(robust),'base_by_category':nominal_ref.tolist(),
               'robust_gain_by_variable':lift(robust).sum(axis=0),'anchors':anchor.tolist()}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,
                                        default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x)),encoding='utf-8')
    print(totals.round(2).to_string(index=False))
    print(single.round(4).to_string(index=False))
    print(risk.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
