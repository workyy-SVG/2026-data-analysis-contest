import locale; locale.setlocale(locale.LC_TIME,"C")
"""Audit sources 2–4 and evaluate their predictive increments. Run with Python 3 + numpy + pandas + openpyxl."""
import argparse
import calendar
import csv
import json
import re
from collections import Counter
from datetime import date, timedelta, datetime
from pathlib import Path

import numpy as np
import pandas as pd

CATS = ["men", "women", "jewel"]
SEED = 20261211
TOPICS = ["礼赠需求", "经营团队", "消费者倾向", "换季商品"]


def parse_candidates(s):
    if "/" not in s:
        return [date.fromisoformat(s)]
    options = []
    for fmt in ("%m/%d/%Y", "%d/%m/%Y"):
        try:
            options.append(datetime.strptime(s, fmt).date())
        except ValueError:
            pass
    return list(dict.fromkeys(options))


def get_span(dates):
    return [min(dates).isoformat(), max(dates).isoformat()] if dates else []


def prepare(data, out):
    def src(i):
        return next(data.glob(f"附件{i}_*"))
    sales = pd.read_excel(src(1), sheet_name="MonthlyData")
    matrix=sales[CATS+['mail','page','phone','print','service']]
    assert matrix.shape==(120,8) and matrix.iloc[115:].isna().all().all()
    assert np.isfinite(matrix.iloc[:115]).all().all() and matrix.iloc[:115].gt(0).all().all()
    hist = sales.dropna(subset=CATS).copy()
    months = pd.to_datetime(hist["DATE_"].str.strip(), format="%b %Y").dt.to_period("M").tolist()
    with src(2).open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    seen, rows, dup = set(), [], []
    for row in raw:
        key = tuple(row.items())
        row = dict(row, dates=parse_candidates(row["date"]))
        (dup if key in seen else rows).append(row)
        seen.add(key)
    clean, steps = rows, []
    def step(name, removed, retained):
        dates = [d for r in removed for d in r["dates"]]
        steps.append(dict(rule=name, removed=len(removed), retained=retained, removed_span=get_span(dates)))
    step("整行重复", dup, len(clean))
    checks = [
        ("歧义或无合法日期", lambda r: len(r["dates"]) != 1),
        ("无品类", lambda r: r["category"] not in CATS),
        ("空正文", lambda r: not r["comment"].strip()),
        ("客服确认", lambda r: r["comment"].startswith("客服回复")),
        ("非邮购", lambda r: r["channel"] != "邮购"),
    ]
    issues = {}
    for label, fail in checks:
        bad = [r for r in rows if fail(r)]
        issues[label] = [len(bad),get_span([d for r in bad for d in r["dates"]])]
        bad = [r for r in clean if fail(r)]
        clean = [r for r in clean if not fail(r)]
        step(label, bad, len(clean))
    def feedback(policy, channel):
        counts = Counter()
        for r in rows:
            if not r["dates"] or any(test(r) for _, test in checks[1:4]) or r["channel"] != channel:
                continue
            if len(r["dates"]) != 1 and policy == "strict":
                continue
            stamp = r["dates"][-1 if policy == "dmy" else 0]
            counts[(pd.Period(stamp, freq="M"), r["category"])] += 1
        return counts
    counts = {k:feedback(p, ch) for k,p,ch in [
        ("feedback","strict","邮购"),("feedback_mdy","mdy","邮购"),
        ("feedback_dmy","dmy","邮购"),("feedback_shop","strict","门店")]}
    counts["both"]=counts["feedback"]+counts["feedback_shop"]
    counts["reply"]=Counter()
    counts["dedup_cat"]=Counter()
    counts["dedup_all"]=Counter()
    counts["raw_all"]=Counter()
    counts["delay_topic"]=Counter()
    # Preserve raw lines and provenance. Never count the same event twice.
    registry, annotated, unique = {}, [], []
    for line,rec in enumerate(raw,2):
        key=tuple(rec.items())
        dates=sorted(parse_candidates(rec["date"]))
        event=registry.setdefault(key,line)
        flags=dict(source_line=line,first_line=event,duplicate=int(event!=line),
            first_date=dates[0].isoformat(),last_date=dates[-1].isoformat(),
            available_month=dates[-1].strftime('%Y-%m'),ambiguous=int(len(dates)>1),
            unknown=int(rec["category"] not in CATS),blank=int(not rec["comment"].strip()),
            staff=int(rec["comment"].startswith("客服回复")),shop=int(rec["channel"]=="门店"))
        group=("blank" if flags["blank"] else "staff" if flags["staff"] else
               "shop" if flags["shop"] else "mail")
        row=dict(**rec,**flags,group=group,strict=int(group=="mail" and
                 not flags["unknown"] and not flags["ambiguous"] and event==line))
        annotated.append(row)
        if line==event: unique.append(row)
    assert len(unique)==len(rows) and sum(r['strict'] for r in unique)==len(clean)
    for name,data_rows in [('feedback_raw',annotated),('feedback_events',unique)]:
        pd.DataFrame(data_rows).to_csv(out/(name+'.csv'),index=False,encoding="utf-8-sig")
    panel=pd.DataFrame(unique).groupby(['available_month','group']).size().unstack(fill_value=0)
    panel=panel.reindex([str(m) for m in months],fill_value=0)
    assert panel.values.sum()==len(unique)
    panel.to_csv(out/'feedback_month.csv',encoding='utf-8-sig')
    for group in ('mail','shop','staff','blank','unknown'):
        counts['layer_'+group]=Counter()
    for rec in unique:
        m=pd.Period(rec['available_month'],freq='M')
        if rec['unknown']:
            for c in CATS: counts['layer_unknown'][m,c]+=1
        else: counts['layer_'+rec['group']][m,rec['category']]+=1
    for rec in rows+dup:
        month=pd.Period(max(rec["dates"]),freq="M")
        for c in CATS: counts["raw_all"][month,c]+=1
    for rec in rows:
        month=pd.Period(max(rec["dates"]),freq="M")
        for c in CATS: counts["dedup_all"][month,c]+=1
        if rec["category"] in CATS:
            key=(month,rec["category"])
            counts["dedup_cat"][key]+=1
            if len(rec["dates"])==1 and rec["channel"]=="邮购" and rec["comment"].strip():
                counts["reply"][key]+=1
    for rec in clean:
        if re.search("慢|延迟|等待|缺货",rec["comment"]):
            counts["delay_topic"][pd.Period(max(rec["dates"]),freq="M"),rec["category"]]+=1
    pd.DataFrame([[k,sum(v.values())//(3 if k.endswith('_all') or k=='layer_unknown' else 1),len(v)] for k,v in counts.items()],
                  columns=['model','records','cells']).to_csv(out/'counts.csv',index=False)
    pd.DataFrame([dict(record_id=r['record_id'],month=r['dates'][0].strftime('%Y-%m'),category=r['category']) for r in clean]).to_csv(out/'clean.csv',index=False)
    events = json.loads(src(3).read_text(encoding="utf-8-sig"))["events"]
    events = [(date.fromisoformat(e["start_date"]), date.fromisoformat(e["end_date"]), e) for e in events]
    market = src(4).read_text(encoding="utf-8-sig")
    entries = re.findall(r"【(\d{4})年第([1-4])季度市场观察】\s*([^【]*)", market)
    bodies, themes = [], {}
    for y,q,body in entries:
        body = "\n".join(x.strip() for x in body.splitlines() if x.strip())
        bodies.append(body)
        themes[pd.Period(f"{y}Q{q}",freq="Q")] = next(i for i,s in enumerate(TOPICS) if body.startswith(s))
    features = []
    for m in months:
        end = m.end_time.date()
        for c in CATS:
            # Count coverage in trailing three months from events closed by the origin.
            start = (m-2).start_time.date()
            all_days, active = set(), []
            for s,t,e in events:
                if c not in e["product_categories"]:
                    continue
                if t >= m.start_time.date() and s <= end:
                    active.append(e["activity_id"])
                if t <= end and t >= start:
                    first=max(s,start)
                    all_days.update(first+timedelta(days=k) for k in range((t-first).days+1))
            row = {"origin":str(m),"category":c,"record_count":counts["feedback"][(m,c)],
                   "active_ids":" ".join(active),"activity":len(all_days)/((end-start).days+1)}
            for name,cnt in counts.items():
                row[name] = np.log1p(sum(cnt[(m-k,c)] for k in range(3)))
            row["feedback_delayed"] = np.log1p(sum(counts["feedback"][(m-k,c)] for k in (1,2,3)))
            q = m.asfreq("Q")
            for lag,name in [(1,"market"), (2,"market_delayed")]:
                row[name] = themes.get(q-lag,-1)
            features.append(row)
    feats = pd.DataFrame(features)
    feats.to_csv(out/"features.csv",index=False,encoding="utf-8-sig")
    # Full 115 x 3 origin panel. Remove retrospective activity IDs.
    panel=feats.drop(columns=['active_ids','feedback_mdy','feedback_dmy','raw_all']).copy()
    panel['sales']=hist[CATS].values.reshape(-1)
    for k in ['mail','page','phone','print','service']:
        panel[k]=np.repeat(hist[k].values,3)
    assert len(panel)==345 and not panel.isna().any().any()
    panel.to_csv(out/'model_panel.csv',index=False,encoding='utf-8-sig')
    a = [r[2] for r in events]
    slash = [r for r in rows if "/" in r["date"]]
    audit = dict(raw=len(raw),dedup=len(rows), raw_span=get_span([d for r in rows for d in r["dates"]]),
             sequential=steps,overlap_issues=issues,slash=len(slash),slash_span=get_span([d for r in slash for d in r["dates"]]),
             unique_text=len({r["comment"] for r in rows if r["comment"]}),channels=dict(Counter(r["channel"] for r in rows)),
             unique_ids=len({r["record_id"] for r in rows}),clean_span=get_span([r["dates"][0] for r in clean]),
             strict_month_cells_positive=int((feats.record_count>0).sum()),strict_month_cells=len(feats),
             nonempty=sum(bool(r["comment"]) for r in rows), market_quarters=len(bodies),
             market_text_counts=sorted(Counter(bodies).values(),reverse=True),
             market_lag16_matches=sum(x==y for x,y in zip(bodies,bodies[16:])),market_titles=[entries[0][:2],entries[-1][:2]],
             market_missing_body=sum(not b for b in bodies),
             events=len(a),event_span=[min(s for s,t,e in events).isoformat(),max(t for s,t,e in events).isoformat()],
             invalid_events=sum(t<s for s,t,e in events),event_duplicate=len(a)-len({json.dumps(r,sort_keys=True,ensure_ascii=False) for r in a}),
             event_empty=sum(any(not v for v in r.values()) for r in a),event_types=dict(Counter(e["campaign_type"] for e in a)),
             event_coverage_cells=int((feats.active_ids!="").sum()), event_desc=dict(Counter(e["description"] for e in a)),
             budget_counts=dict(Counter(e["budget_note"] for e in a)),budget_note_span={label:get_span([d for s,t,e in events if e["budget_note"]==label for d in [s,t]]) for label in {e["budget_note"] for e in a}},
             crosses=[[e["activity_id"],s.isoformat(),t.isoformat()] for s,t,e in events if (s.year,s.month)!=(t.year,t.month)])
    (out/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    return months, hist[CATS].values, feats


def paired_analysis(months, Y, feat, out):
    models = ["base","feedback","activity","market","feedback_delayed","feedback_mdy","feedback_dmy","feedback_shop","market_delayed","both","reply","dedup_cat","dedup_all","raw_all","delay_topic","layers","layer_mail"]
    combos = ["feedback+activity","feedback+market","activity+market","feedback+activity+market"]
    models.extend(combos+["feedback3","complaint","praise"])
    scores = []
    # At training origin i the response y[i+h] enters only once observed by evaluation origin t.
    for ci,c in enumerate(CATS):
        logy = np.log(Y[:,ci])
        f = feat.loc[feat.category==c].reset_index(drop=True)
        f["feedback3"]=f.feedback.rolling(3,min_periods=1).mean()
        raw=pd.read_csv(out/"feedback_raw.csv")
        raw=raw[(raw.category==c)&(raw.strict==True)]
        for label,regex in [("complaint","缺货|送货慢|等待较久|不够明确|有限"),("praise","不错|欢迎|精致|清楚|细致")]:
            counts=raw[raw.comment.str.contains(regex,na=False)].groupby("available_month").size()
            f[label]=f.origin.astype(str).map(counts).fillna(0)
        for h in range(1,6):
            idx = np.arange(12,len(Y)-h)
            design = np.column_stack([np.eye(12)[(idx+h)%12],idx/12,logy[idx],logy[idx]-logy[idx-12]])
            for name in models:
                X = design
                if "+" in name:
                    X=np.column_stack([design]+[(f[k].to_numpy()[idx,None]==np.arange(4)).astype(float)
                        if k=="market" else f[k].to_numpy()[idx] for k in name.split("+")])
                elif name=="layers":
                    X=np.column_stack([design,f[['layer_'+k for k in ('mail','shop','staff','blank','unknown')]].values[idx]])
                elif name!="base":
                    v=f[name].to_numpy()[idx]
                    extra=(v[:,None]==np.arange(4)).astype(float) if name.startswith("market") else v[:,None]
                    X=np.column_stack([design,extra])
                for t in range(59,110):
                    train=idx+h<=t
                    xt=X[train]
                    mean, sd=xt.mean(0),xt.std(0)
                    sd[sd<1e-9]=1
                    xt=(xt-mean)/sd
                    yt=logy[idx[train]+h]
                    coef=np.linalg.solve(xt.T@xt+5*np.eye(X.shape[1]),xt.T@(yt-yt.mean()))
                    pred=float(np.exp(yt.mean()+((X[t-12]-mean)/sd)@coef))
                    actual=Y[t+h,ci]
                    scale=np.abs(Y[12:t+1,ci]-Y[:t-11,ci]).mean()
                    scores.append([str(months[t]),c,h,name,pred,actual,
                        abs(actual-pred)/scale,200*abs(actual-pred)/(actual+pred)])
    d=pd.DataFrame(scores,columns=["origin","category","h","model","forecast","actual","MASE","sMAPE"])
    d.to_csv(out/"ablation_predictions.csv",index=False)
    d.groupby(["model","category","h"])[["MASE","sMAPE"]].mean().to_csv(out/"ablation_by_category_h.csv")
    d.groupby(["model","category"])[["MASE","sMAPE"]].mean().to_csv(out/"ablation_by_category.csv")
    d.groupby(["model","h"])[["MASE","sMAPE"]].mean().to_csv(out/"ablation_by_h.csv")
    paired=d.groupby(["model","origin"])[["MASE","sMAPE"]].mean()
    rng=np.random.default_rng(SEED)
    n=51
    # Circular blocks across forecast origins; all categories and horizons stay paired.
    starts=rng.integers(0,n,(5000,11,1))
    sample=((starts+np.arange(5))%n).reshape(5000,-1)[:,:n]
    bycat=[]
    for cat in CATS:
        frame=d[d.category==cat].groupby(["model","origin"]).MASE.mean().unstack()
        for model in models:
            delta=(frame.loc[model]-frame.loc["base"]).values
            bycat.append([cat,model,delta.mean(),*np.quantile(delta[sample].mean(1),[.025,.975])])
    pd.DataFrame(bycat,columns=['category','model','delta','lower','upper']).to_csv(out/'source_category.csv',index=False)
    result=[]
    for model in models:
        p=paired.loc[model]
        delta=(p-paired.loc["base"])["MASE"].values
        ci=np.quantile(delta[sample].mean(1),[.025,.975])
        result.append([model,*p.mean().values,delta.mean(),*ci,int((delta<0).sum())])
    pd.DataFrame(result,columns=["model","MASE","sMAPE","deltaMASE","lower","upper","wins"]).to_csv(out/"ablation.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("2026年A题"))
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    paired_analysis(*prepare(args.data,args.out),args.out)
