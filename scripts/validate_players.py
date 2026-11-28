"""Validate player evidence against timestamped reports and completed box scores."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from rotation_evidence import ROOT, COLUMNS, cached_box, key, rotation, signals, STATES
from validate_context import AUDIT,metrics

RESEARCH=ROOT/"data/research"
PARAMS=ROOT/"models/player_weights.json"
GROUPS={"original":[],"injuries":COLUMNS[:3],"matchups":COLUMNS[3:],"combined":COLUMNS}


def safe_box(event):
    try:
        return cached_box(event)
    except (OSError,ValueError,KeyError,IndexError) as e:
        print(f"Box {event}: {e}",flush=True)
        return None


def evidence():
    sched=pd.read_csv(RESEARCH/"schedule_2025_26.csv",dtype={"espn_id":str})
    sched["tip"]=pd.to_datetime(sched.tip,utc=True)
    sched["date"]=sched.tip.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    sched=sched.sort_values("tip")
    reports=pd.read_csv(RESEARCH/"injury_reports_2026.csv")
    reports["published"]=pd.to_datetime(reports.REPORT_TIMESTAMP,utc=True)
    logs=pd.read_csv(RESEARCH/"player_game_logs_2025_26.csv")
    logs["date"]=logs.GAME_DATE.str[:10]
    teams={}
    for (team,date),rows in logs.groupby(["TEAM_ABBREVIATION","date"]):
        teams.setdefault(team,{})[date]=list(rows[["PLAYER_NAME","MIN","PTS","AST"]].itertuples(index=False,name=None))
    ids={t:str(i) for side in ("home","away") for t,i in zip(sched[side+"_team"],sched[side+"_espn_id"])}
    predictions=pd.read_csv(AUDIT/"walk_forward.csv")
    predictions=predictions[predictions.SEASON=="2025-26"]
    paired=sched.merge(predictions,left_on=["date","home_team","away_team"],right_on=["GAME_DATE","home_team","away_team"],validate="one_to_one")
    report_groups=dict(tuple(reports.groupby(["GAME_DATE","MATCHUP"])))
    rows=[]
    events=set()
    for r in paired.itertuples():
        h,a=r.home_team,r.away_team
        rep=report_groups.get((r.date,f"{a}@{h}"))
        if rep is None:
            continue
        rep=rep[rep.published<r.tip]
        if rep.empty:continue
        rep=rep[rep.published==rep.published.max()]
        sides={}
        rots={}
        for t in (h,a):
            lines=rep[(rep.TEAM_ABBREVIATION==t)&rep.STATUS.isin(STATES)&rep.PLAYER_NAME.str.contains(",",na=False)]
            if lines.empty:break
            sides[ids[t]]={key(" ".join(reversed(n.split(",",1)))):s for n,s in zip(lines.PLAYER_NAME,lines.STATUS)}
            prior=sorted(d for d in teams[t] if d<r.date and (pd.Timestamp(r.date)-pd.Timestamp(d)).days<35)[-5:]
            rots[ids[t]]=rotation([teams[t][d] for d in prior])
        if len(sides)!=2 or not all(rots.values()):continue
        past=sched[(sched.tip<r.tip)&(sched.date<r.date)&
                   (((sched.home_team==h)&(sched.away_team==a))|((sched.home_team==a)&(sched.away_team==h)))]
        match=past.espn_id.tail(3).tolist()
        events.update(match)
        rows.append((r,ids[h],ids[a],rots,sides,match))
    print("Pregame reports matched:",len(rows),"previous boxes:",len(events),flush=True)
    with ThreadPoolExecutor(6) as pool:
        boxes=dict(zip(sorted(events),pool.map(safe_box,sorted(events))))
    records=[]
    for r,h,a,rots,sides,match in rows:
        vals,n=signals(h,a,rots,sides,[boxes[e] for e in match])
        if not n:continue
        records.append(dict(date=r.date,home_team=r.home_team,away_team=r.away_team,base=r.ensemble,
                            y=r.home_win,major_absence=any(s=="Out" and rots[t].get(p,(0,))[0]>=28
                            for t in (h,a) for p,s in sides[t].items()),**dict(zip(COLUMNS,vals))))
    return pd.DataFrame(records)


def fit(frame,cols):
    if not cols:return {}
    x=frame[cols].to_numpy()
    scale=np.maximum(x.std(axis=0),1e-6)
    x=x/scale
    offset=logit(frame.base.to_numpy())
    y=frame.y.to_numpy()
    def loss(w):
        z=offset+x@w
        return np.logaddexp(0,z).sum()-y@z+5*(w@w), x.T@(expit(z)-y)+10*w
    res=minimize(loss,np.zeros(x.shape[1]),jac=True,method="BFGS")
    if not res.success and np.linalg.norm(res.jac)>.001:
        raise RuntimeError(res.message)
    return dict(zip(cols,res.x/scale))


def run():
    frame=evidence()
    frame.to_csv(AUDIT/"pregame_player_evidence.csv",index=False)
    # Choose a variant on February. Freeze its weights before the March-April holdout.
    jan=frame[frame.date<"2026-02-01"]
    feb=frame[(frame.date>="2026-02-01")&(frame.date<"2026-03-01")]
    test=frame[frame.date>="2026-03-01"]
    if min(len(jan),len(feb),len(test))<20:raise ValueError("Insufficient dated reports")
    rows=[]
    weights={}
    for split,training,evaluation in [("feb",jan,feb),("mar_apr",pd.concat([jan,feb]),test)]:
        for name,cols in GROUPS.items():
            w=fit(training,cols)
            if split=="mar_apr":weights[name]=w
            p=expit(logit(evaluation.base)+sum(evaluation[k]*v for k,v in w.items()))
            for label,mask in [("all",evaluation.y.notna()),("major_absence",evaluation.major_absence)]:
                if mask.any():
                    rows.append(dict(period=split,group=name,subset=label,n=int(mask.sum()),**metrics(evaluation.y[mask],p[mask])))
    report=pd.DataFrame(rows)
    report.to_csv(AUDIT/"player_ablation.csv",index=False)
    full=report[report.subset=="all"]
    selected=full[full.period=="feb"].sort_values("log_loss").iloc[0].group
    hold=full[full.period=="mar_apr"].set_index("group")
    active=selected!="original" and all(hold.loc[selected,m]<hold.loc["original",m] for m in ("brier","log_loss"))
    # Resample entire game days to retain same-day dependence in paired scores.
    rng=np.random.default_rng(2026)
    uncertainty=[]
    for name,w in weights.items():
        p=expit(logit(test.base)+sum(test[k]*v for k,v in w.items()))
        def loss(prob):
            return -np.where(test.y,np.log(prob),np.log1p(-prob))
        daily=pd.DataFrame({"date":test.date,"delta":loss(p)-loss(test.base)}).groupby("date").delta.agg(["sum","size"])
        idx=rng.integers(0,len(daily),(2000,len(daily)))
        samples=daily["sum"].to_numpy()[idx].sum(1)/daily["size"].to_numpy()[idx].sum(1)
        uncertainty.append(dict(variant=name,delta_logloss=daily["sum"].sum()/len(test),
                                lower=np.quantile(samples,.025),upper=np.quantile(samples,.975)))
    pd.DataFrame(uncertainty).to_csv(AUDIT/"player_uncertainty.csv",index=False)
    result=dict(selected=selected,active=bool(active),weights=weights[selected] if active else {},holdout_games=len(test),
                trained_through="2026-02-28",season="2025-26")
    PARAMS.write_text(json.dumps(result,indent=2))
    print(report.round(4).to_string(index=False),result)


if __name__=="__main__":
    run()
