"""Pregame team features from completed NBA team game logs."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
GROUPS = {
    "advanced": ["ortg", "drtg", "pace", "efg", "tov_rate", "orb_rate", "ftr"],
    "form": ["net3", "net10", "net15", "net_trend", "spread_sd"],
    "schedule_strength": ["opp_elo", "adj_attack", "adj_defense"],
    "fatigue": ["games4", "games6", "games7", "games14", "away_run"],
    "tactics": ["three_interaction", "rebound_interaction", "turnover_interaction", "ft_interaction"],
}
BASE = [f"{side}_{col}" for col in ("win_pct_last5","points_scored_last5","points_allowed_last5","point_diff_last5","rest_days","elo") for side in ("home","away")] + ["elo_difference","elo_home_probability"]


EXTRA = {
    "shooting": ["ts","assist_rate","three_rate","opp_efg","opp_tov","opp_ftr","def_rebound"],
    "situational": ["season_trend","close_form","site_form","strong_form"]
}


def build(upcoming=None):
    hist = pd.read_csv(DATA/"model_features_elo.csv", dtype={"GAME_ID": str})
    raw = pd.concat([pd.read_csv(p, dtype={"GAME_ID":str}) for p in sorted((ROOT/"data/raw").glob("nba_*.csv"))])
    raw = raw[raw.WL.isin(["W","L"])].drop_duplicates(["GAME_ID","TEAM_ID"]).copy()
    raw = raw[raw.groupby("GAME_ID").GAME_ID.transform("size").eq(2)]
    raw = raw.sort_values(["GAME_ID","TEAM_ID"]).reset_index(drop=True)
    opp = raw.iloc[np.arange(len(raw)) ^ 1].reset_index(drop=True)
    raw["team"], raw["opponent"] = raw.TEAM_ABBREVIATION, opp.TEAM_ABBREVIATION
    raw["road"] = raw.MATCHUP.str.contains("@")
    poss = ((raw.FGA+.44*raw.FTA-raw.OREB+raw.TOV)+(opp.FGA+.44*opp.FTA-opp.OREB+opp.TOV))/2
    raw["ortg"],raw["drtg"] = 100*raw.PTS/poss,100*opp.PTS/poss
    raw["pace"] = poss*240/raw.MIN
    raw["efg"] = (raw.FGM+.5*raw.FG3M)/raw.FGA
    raw["tov_rate"],raw["opp_tov"] = raw.TOV/poss,opp.TOV/poss
    raw["orb_rate"],raw["opp_orb"] = raw.OREB/(raw.OREB+opp.DREB),opp.OREB/(opp.OREB+raw.DREB)
    raw["ftr"],raw["opp_ftr"] = raw.FTA/raw.FGA,opp.FTA/opp.FGA
    raw["three_rate"],raw["opp_three"] = raw.FG3A/raw.FGA,opp.FG3M/opp.FG3A.replace(0,np.nan)
    raw["ts"]=raw.PTS/(2*(raw.FGA+.44*raw.FTA))
    raw["assist_rate"]=raw.AST/raw.FGM.replace(0,np.nan)
    raw["opp_efg"]=(opp.FGM+.5*opp.FG3M)/opp.FGA
    raw["def_rebound"]=1-raw.opp_orb
    raw["net"] = raw.ortg-raw.drtg
    raw["GAME_DATE"]=pd.to_datetime(raw.GAME_DATE)
    ratings = pd.concat([hist[["GAME_ID",s+"_team",s+"_elo"]].set_axis(["GAME_ID","opponent","opp_elo"],axis=1) for s in ("home","away")])
    raw=raw.merge(ratings,on=["GAME_ID","opponent"],how="left",validate="many_to_one")
    raw=raw.sort_values(["team","GAME_DATE"])
    if raw.duplicated(["team","GAME_DATE"]).any():
        raise ValueError("Multiple games per team date")
    # Compare each performance against its opponent's prior ten games.
    prior=raw[["GAME_ID","team"]].copy()
    for c in ("ortg","drtg"):
        prior[c]=raw.groupby("team")[c].transform(lambda s:s.shift().rolling(10,min_periods=3).mean())
    raw=raw.merge(prior.rename(columns={"team":"opponent","ortg":"prior_attack","drtg":"prior_defense"}),
                  on=["GAME_ID","opponent"],validate="one_to_one")
    raw["adj_attack"]=raw.ortg-raw.prior_defense
    raw["adj_defense"]=raw.drtg-raw.prior_attack
    target=hist.copy()
    if upcoming is not None:
        target=upcoming.copy()
        target["GAME_DATE"]=pd.to_datetime(target.GAME_DATE,utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    target["GAME_DATE"]=pd.to_datetime(target.GAME_DATE)
    # Include scheduled travel/volume, while keeping rolling performance frozen.
    lookups=[]
    for team,played in raw.groupby("team"):
        played=played.sort_values("GAME_DATE").set_index("GAME_DATE")
        performance=pd.DataFrame(index=played.index)
        cols=GROUPS["advanced"]+GROUPS["schedule_strength"]+["three_rate","opp_three","opp_orb","opp_ftr","opp_tov"]
        cols=list(dict.fromkeys(cols+EXTRA["shooting"]))
        # Shrink small samples with a neutral prior of five games at zero margin.
        season=played.SEASON_ID
        season_net=played.net.groupby(season).expanding().mean().droplevel(0)
        performance["season_trend"]=played.net.ewm(span=7,adjust=False).mean()-season_net
        for name,mask in [("close_form",played.PLUS_MINUS.abs()<=5),("strong_form",played.opp_elo>1500)]:
            points=played.net.where(mask,0).groupby(season).cumsum()
            counts=mask.astype(int).groupby(season).cumsum()
            performance[name]=points/(counts+5)
        for site,mask in [("home_site",~played.road),("away_site",played.road)]:
            performance[site]=played.net.where(mask,0).groupby(season).cumsum()/(mask.astype(int).groupby(season).cumsum()+5)
        performance[cols]=played[cols].ewm(span=15,min_periods=3,adjust=False).mean()
        for n in (3,10,15):
            performance[f"net{n}"]=played.net.rolling(n,min_periods=2).mean()
        performance["net_trend"]=performance.net3-performance.net15
        performance["spread_sd"]=played.net.rolling(10,min_periods=3).std()
        team_dates=target[(target.home_team==team)|(target.away_team==team)].sort_values("GAME_DATE")
        if team_dates.empty:
            continue
        pre=pd.merge_asof(team_dates[["GAME_ID","GAME_DATE"]],performance.reset_index(),on="GAME_DATE",allow_exact_matches=False)
        itinerary=played.road.copy()
        if upcoming is not None:
            future=team_dates.set_index("GAME_DATE").away_team.eq(team)
            itinerary=pd.concat([itinerary,future]).sort_index()
            itinerary=itinerary[~itinerary.index.duplicated()]
        dates=itinerary.index
        idx=dates.searchsorted(pre.GAME_DATE)
        for n in (4,6,7,14):
            pre[f"games{n}"]=idx-dates.searchsorted(pre.GAME_DATE-pd.Timedelta(days=n-1))
        streak=itinerary.astype(int).groupby((~itinerary).cumsum()).cumsum()
        pre["away_run"]=[streak.iloc[i-1] if i else 0 for i in idx]
        pre["team"]=team
        lookups.append(pre.drop(columns="GAME_DATE"))
    lookup=pd.concat(lookups).set_index(["GAME_ID","team"])
    sides=[lookup.reindex(pd.MultiIndex.from_arrays([target.GAME_ID,target[s+"_team"]])).set_axis(target.index) for s in ("home","away")]
    h,a=sides
    for col in sum([v for k,v in GROUPS.items() if k!="tactics"],[]):
        target[col]=h[col]-a[col]
    for col in EXTRA["shooting"]+["season_trend","close_form","strong_form"]:
        target[col]=h[col]-a[col]
    target["site_form"]=h.home_site-a.away_site
    for col,attack,defense in [("three_interaction","three_rate","opp_three"),("rebound_interaction","orb_rate","opp_orb"),
                               ("turnover_interaction","tov_rate","opp_tov"),("ft_interaction","ftr","opp_ftr")]:
        target[col]=h[attack]*a[defense]-a[attack]*h[defense]
    return target
