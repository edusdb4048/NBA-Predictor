"""Market calibration benchmark and pregame timestamped single-book replay."""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from team_context import ROOT
from validate_context import metrics,AUDIT


def decimal(s):
    return np.where(s>0,1+s/100,1+100/s.abs())


def design(df):
    return np.column_stack([logit(df.ensemble),logit(df.market)])


def run():
    pred=pd.read_csv(AUDIT/"walk_forward.csv",dtype={"GAME_ID":str})
    odds=pd.read_csv(ROOT/"data/research/espn_market.csv.gz",dtype={"game_id":str})
    odds=odds[(odds.snapshot=="open") & odds.benchmark_eligible & odds.score_verified &
              (odds.season_type=="Regular Season")].copy()
    odds["GAME_ID"]=odds.game_id.str.zfill(10)
    odds["market"]=odds.home_no_vig_probability
    prices=odds.groupby(["GAME_ID","home_abbr","away_abbr"]).market.median().reset_index().rename(columns={"home_abbr":"home_team","away_abbr":"away_team"})
    joined=pred.merge(prices,on=["GAME_ID","home_team","away_team"],validate="one_to_one")
    train=joined[joined.SEASON<"2025-26"]
    test=joined[joined.SEASON=="2025-26"].copy()
    model=LogisticRegression().fit(design(train),train.home_win)
    test["blend"]=model.predict_proba(design(test))[:,1]
    scores=[]
    for name in ("ensemble","market","blend"):
        for group,mask in [("all",test.home_win.notna()),("gap_15pp",abs(test.ensemble-test.market)>=.15)]:
            sub=test[mask]
            scores.append(dict(model=name,subset=group,n=len(sub),**metrics(sub.home_win,sub[name])))
    pd.DataFrame(scores).to_csv(AUDIT/"market_benchmark.csv",index=False)
    quotes=pd.read_csv(ROOT/"data/research/sample_quotes.csv.gz")
    quotes["date"]=pd.to_datetime(quotes.commence_time,utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    from official_report import NAMES
    quotes["home_team"]=quotes.home.map(NAMES)
    quotes["away_team"]=quotes.away.map(NAMES)
    rows=quotes.merge(pred,left_on=["home_team","away_team","date"],right_on=["home_team","away_team","GAME_DATE"],validate="many_to_one")
    schedule=pd.read_csv(ROOT/"data/research/scheduled_venues.csv")
    schedule["scheduled"]=pd.to_datetime(schedule.tip,utc=True)
    schedule["date"]=schedule.scheduled.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    rows=rows.merge(schedule[["home_team","away_team","date","scheduled"]],on=["home_team","away_team","date"],validate="many_to_one")
    lead=rows.scheduled-pd.to_datetime(rows.snapshot_ts,utc=True,format="mixed")
    rows=rows[lead.between(pd.Timedelta(minutes=30),pd.Timedelta(minutes=120))]
    # A single decision per game, pricing both sides from the same DraftKings scan.
    pivot=rows.pivot_table(index=["game_id","snapshot_ts","ensemble","home_win"],columns="side",values="american_odds").dropna().reset_index()
    pivot=pivot.sort_values("snapshot_ts").drop_duplicates("game_id",keep="last")
    pivot["market"]=(1/decimal(pivot.home))/(1/decimal(pivot.home)+1/decimal(pivot.away))
    pivot["blend"]=model.predict_proba(design(pivot))[:,1]
    results=[]
    for name in ("ensemble","blend","market"):
        p=pivot[name]
        eh=p*decimal(pivot.home)-1
        ea=(1-p)*decimal(pivot.away)-1
        take=np.maximum(eh,ea)>0
        home=eh>ea
        win=home==pivot.home_win.astype(bool)
        pnl=np.where(win,np.where(home,decimal(pivot.home),decimal(pivot.away))-1,-1)
        results.append(dict(model=name,games=len(p),bets=int(take.sum()),units=pnl[take].sum(),
                            roi=pnl[take].mean() if take.any() else None,
                            selected_hit_rate=win[take].mean() if take.any() else None,
                            selected_mean_probability=np.where(home,p,1-p)[take].mean() if take.any() else None,**metrics(pivot.home_win,p)))
    pd.DataFrame(results).to_csv(AUDIT/"market_replay.csv",index=False)
    pivot.to_csv(AUDIT/"replay_quotes.csv",index=False)
    print(pd.DataFrame(scores).round(4).to_string(index=False))
    print(pd.DataFrame(results).round(4).to_string(index=False))


if __name__=="__main__":run()
