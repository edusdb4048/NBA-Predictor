"""Pregame-only player evidence, with explicit coverage and validated weights."""
import json
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from pypdf.errors import PdfReadError
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from official_report import EAST,current
from rotation_evidence import COLUMNS,ROOT,cached_box,fetch,key,rotation,signals


def safe(loader,value):
    try:
        return loader(value)
    except (OSError,ValueError,TypeError,KeyError,IndexError,PdfReadError) as exc:
        print(f"Player context unavailable ({value}): {type(exc).__name__}")
        return None


def schedule(key_pair):
    team,season=key_pair
    events=fetch(f"teams/{team}/schedule?season={season}&seasontype=2")["events"]
    return [(pd.Timestamp(e["date"]),str(e["id"]),{str(c["id"]) for c in e["competitions"][0]["competitors"]})
            for e in events if e["seasonType"]["type"]==2 and e["competitions"][0]["status"]["type"]["completed"]]


def player_context(games,schedule_file,now=None):
    now=pd.Timestamp.now(tz="UTC") if now is None else now
    upcoming=pd.read_csv(schedule_file,dtype=str)
    ids={t:i for s in ("home","away") for t,i in zip(upcoming[s+"_team"],upcoming[s+"_espn_id"])}
    season=now.year+int(now.month>=9)
    official=safe(current,now)
    reports,stamp,url=official or ({},None,"")
    weights_file=ROOT/"models/player_weights.json"
    weights=json.loads(weights_file.read_text()) if weights_file.exists() else {"weights":{},"active":False}
    recent={}
    matches={}
    with ThreadPoolExecutor(6) as pool:
        teams=sorted(set(ids.values()))
        histories=dict(zip(teams,pool.map(lambda t:safe(schedule,(t,season)),teams)))
        for t,events in histories.items():
            past=sorted((e for e in events or [] if e[0]<now),reverse=True)
            recent[t]=[e[1] for e in past if now-e[0]<timedelta(days=35)][:5]
            for other in teams:
                matches[t,other]=[e[1] for e in past if other in e[2]][:3]
        fixtures=[(ids.get(r.home_team),ids.get(r.away_team)) for r in games.itertuples()]
        needed=sorted({e for seq in [*recent.values(),*(matches.get(pair,[]) for pair in fixtures)] for e in seq})
        boxes=dict(zip(needed,pool.map(lambda e:safe(cached_box,e),needed)))
    rotations={}
    for t,events in recent.items():
        rotations[t]=rotation([[(n,m,p,a) for side,n,m,p,a in boxes[e]["players"] if side==t]
                               if boxes[e] else None for e in events])
    names={key(n):n for box in boxes.values() if box for _,n,_,_,_ in box['players']}
    rows=[]
    for r,(h,a) in zip(games.itertuples(),fixtures):
        tip=pd.Timestamp(r.GAME_DATE)
        day=tip.tz_convert(EAST).date().isoformat()
        pair=f"{r.away_team}@{r.home_team}"
        statuses={}
        notes=[]
        details=[]
        major=0
        reserves=[]
        for t,abbr in ((h,r.home_team),(a,r.away_team)):
            report=reports.get((day,pair,abbr),{})
            statuses[t]={key(n):s for n,s in report.items()}
            if not report:notes.append(f"{abbr}: sin reporte oficial confirmado")
            if not rotations.get(t):notes.append(f"{abbr}: rotación incompleta")
            for n,s in report.items():
                mins=rotations.get(t,{}).get(key(n),(0,))[0]
                details.append(f"{abbr} {n} ({s}, {mins:.0f} min/partido últimos 5)" if key(n) in rotations.get(t,{}) else f"{abbr} {n} ({s}, sin minutos vinculados en los últimos 5)")
                major+=int(s=="Out" and mins>=28)
            ranked=sorted(rotations.get(t,{}).items(),key=lambda item:item[1][0],reverse=True)
            if report and any(statuses[t].get(n)=="Out" for n,_ in ranked[:5]):
                bench=[f"{names.get(n,n)} ({v[0]:.0f} min)" for n,v in ranked[5:10]
                       if statuses[t].get(n) in (None,"Available","Probable")]
                if bench:reserves.append(abbr+" "+", ".join(bench))
        vals=[np.nan]*4
        samples=0
        if all(rotations.get(t) for t in (h,a)):
            vals,samples=signals(h,a,rotations,statuses,[boxes[e] for e in matches.get((h,a),[])])
        if not samples:notes.append("sin duelos previos con seguimiento")
        if tip<=pd.Timestamp.now(tz="UTC"):notes.append("partido iniciado")
        covered=not notes
        baseline=getattr(r,"team_home_probability",r.ensemble_home_probability)
        if baseline!=r.ensemble_home_probability:
            notes.append("ajuste individual sin validación conjunta con el modelo de equipos")
        w=weights["weights"] if covered and weights["active"] and baseline==r.ensemble_home_probability else {}
        injury=sum(w.get(k,0)*v for k,v in zip(COLUMNS[:3],vals) if k in w)
        duel=w.get("duels",0)*vals[3] if "duels" in w else 0.
        p=baseline
        adjusted=expit(logit(p)+injury+duel) if w else p
        if not weights["active"]:notes.append("ajustes individuales sin mejora validada")
        rows.append(dict(adjusted_home_probability=adjusted,injury_log_odds=injury,matchup_log_odds=duel,
                         matchup_games=samples,major_absences=major,rotation_options=" / ".join(reserves),injury_players="; ".join(details),
                         player_data_status=" / ".join(notes) or "ok",player_report_url=url,
                         player_report_at=stamp.isoformat() if stamp else "",player_data_checked_utc=pd.Timestamp.now(tz="UTC").isoformat(),
                         **dict(zip(COLUMNS,vals))))
    return pd.DataFrame(rows,index=games.index)
