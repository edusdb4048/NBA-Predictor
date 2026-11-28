"""Exploratory schedule/venue ablation with geocoded host cities."""
import numpy as np
import pandas as pd
from team_context import ROOT,BASE,GROUPS,EXTRA,build
from validate_context import metrics,logistic,AUDIT


def travel():
    venues=pd.read_csv(ROOT/"data/research/scheduled_venues.csv")
    rows=[]
    for side in ("home","away"):
        one=venues.copy()
        one["team"]=one[side+"_team"]
        one["side"]=side
        rows.append(one)
    routes=pd.concat(rows).sort_values(["team","tip"])
    routes["tip"]=pd.to_datetime(routes.tip,utc=True)
    routes["date"]=routes.tip.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    by=routes.groupby("team")
    lat1,lon1=np.radians(by.lat.shift()),np.radians(by.lon.shift())
    lat2,lon2=np.radians(routes.lat),np.radians(routes.lon)
    arc=np.sin((lat2-lat1)/2)**2+np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    routes["km"]=12742*np.arcsin(np.sqrt(arc.clip(0,1)))
    routes["offset"]=np.nan
    for tz,idx in routes.groupby("tz").groups.items():
        routes.loc[idx,"offset"]=routes.loc[idx,"tip"].dt.tz_convert(tz).map(lambda t:t.utcoffset().total_seconds()/3600)
    routes["tz_change"]=(routes.offset-by.offset.shift()).abs()
    routes["climb"]=(routes.altitude_m-by.altitude_m.shift()).clip(lower=0)
    routes.loc[by.tip.diff().dt.days.gt(14),["km","tz_change","climb"]]=np.nan
    cols=["km","tz_change","climb"]
    join=["date","home_team","away_team"]
    sides=[routes[routes.side==s].set_index(join)[cols] for s in ("home","away")]
    return (sides[0]-sides[1]).reset_index()


if __name__=="__main__":
    df=build()
    df["date"]=df.GAME_DATE.dt.strftime("%Y-%m-%d")
    df=df.merge(travel(),on=["date","home_team","away_team"],how="left",validate="one_to_one")
    results=[]
    for year in sorted(df.SEASON.unique())[2:]:
        tr,te=df[df.SEASON<year],df[df.SEASON==year]
        for name,cols in [("base",BASE),*((label,BASE+cols) for label,cols in EXTRA.items()),("fatigue",BASE+GROUPS["fatigue"]),("fatigue_travel",BASE+GROUPS["fatigue"]+["km","tz_change","climb"])]:
            p=logistic().fit(tr[cols],tr.home_win).predict_proba(te[cols])[:,1]
            results.append(dict(season=year,variant=name,n=len(te),venue_pairs=int(te.km.notna().sum()),**metrics(te.home_win,p)))
    pd.DataFrame(results).to_csv(AUDIT/"travel.csv",index=False)
