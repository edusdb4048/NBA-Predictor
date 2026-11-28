"""Chronological ablation. Run after rebuilding historical features."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from team_context import ROOT, BASE, GROUPS, build

AUDIT=ROOT/"data/research/validation"
MODEL=ROOT/"models/team_context.pkl"


def metrics(y,p):
    bins=np.minimum((np.asarray(p)*10).astype(int),9)
    table=pd.DataFrame({"p":p,"y":np.asarray(y),"bin":bins}).groupby("bin").agg(
        n=("y","size"),observed=("y","mean"),predicted=("p","mean"))
    return dict(accuracy=accuracy_score(y,p>=.5),log_loss=log_loss(y,p,labels=[0,1]),
                brier=brier_score_loss(y,p),auc=roc_auc_score(y,p) if len(set(y))==2 else np.nan,
                ece=((table.observed-table.predicted).abs()*table.n).sum()/len(y))


def logistic():
    return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=1500))


def train():
    AUDIT.mkdir(parents=True,exist_ok=True)
    data=build()
    groups={"base":BASE, **{k:BASE+v for k,v in GROUPS.items()}, "all":BASE+sum(GROUPS.values(),[])}
    predictions=[]
    scores=[]
    importance=[]
    for season in sorted(data.SEASON.unique())[1:]:
        train=data[data.SEASON<season]
        test=data[data.SEASON==season]
        out=test[["GAME_ID","GAME_DATE","SEASON","home_team","away_team","home_win"]].copy()
        out["elo"]=test.elo_home_probability
        for name,cols in groups.items():
            model=logistic().fit(train[cols],train.home_win)
            out[name]=model.predict_proba(test[cols])[:,1]
            if season=="2025-26" and name=="all":
                perm=permutation_importance(model,test[cols],test.home_win,scoring="neg_log_loss",n_repeats=5,random_state=42)
                importance=pd.DataFrame({"feature":cols,"standardized_coefficient":model[-1].coef_[0],
                                         "permutation_loss_increase":perm.importances_mean,"permutation_sd":perm.importances_std})
        tree=make_pipeline(SimpleImputer(strategy="median"),XGBClassifier(n_estimators=300,max_depth=3,
             learning_rate=.03,subsample=.85,colsample_bytree=.85,random_state=42,n_jobs=2,eval_metric="logloss"))
        tree.fit(train[BASE],train.home_win)
        out["xgb"]=tree.predict_proba(test[BASE])[:,1]
        if season=="2025-26":
            # Frozen production artifacts trained on 2022-23 through 2024-25.
            features=joblib.load(ROOT/"models/feature_columns.pkl")
            out["base"]=joblib.load(ROOT/"models/logistic_model.pkl").predict_proba(test[features])[:,1]
            out["xgb"]=joblib.load(ROOT/"models/xgboost_model.pkl").predict_proba(test[features])[:,1]
        out["ensemble"]=(out.base+out.xgb)/2
        if season>="2025-26":
            features=joblib.load(ROOT/"models/feature_columns.pkl")
            frozen=[joblib.load(ROOT/"models"/file).predict_proba(test[features])[:,1]
                    for file in ("logistic_model.pkl","xgboost_model.pkl")]
            out["frozen_deployed"]=np.mean(frozen,axis=0)
        if predictions:
            previous=pd.concat(predictions)
            logit=lambda p: np.log(p/(1-p)).to_numpy().reshape(-1,1)
            platt=LogisticRegression().fit(logit(previous.ensemble),previous.home_win)
            out["calibrated"]=platt.predict_proba(logit(out.ensemble))[:,1]
        for name in [*groups,"elo","xgb","ensemble","calibrated","frozen_deployed"]:
            if name in out:
                scores.append(dict(season=season,variant=name,n=len(test),**metrics(test.home_win,out[name])))
        predictions.append(out)
    scores=pd.DataFrame(scores)
    scores.to_csv(AUDIT/"ablation.csv",index=False)
    joined=pd.concat(predictions,ignore_index=True)
    joined.to_csv(AUDIT/"walk_forward.csv",index=False)
    importance.sort_values("permutation_loss_increase",ascending=False).to_csv(AUDIT/"importance.csv",index=False)
    # Select on 2024-25 only, then require both proper scoring rules to improve on 2025-26.
    dev=scores[(scores.season=="2024-25") & scores.variant.isin(groups)]
    selected=dev.sort_values("log_loss").iloc[0].variant
    hold=scores[scores.season=="2025-26"].set_index("variant")
    deploy=all(hold.loc[selected,k]<hold.loc["ensemble",k] for k in ("log_loss","brier"))
    cols=groups[selected]
    bundle=dict(name=selected,columns=cols,active=deploy,trained_through=str(data.GAME_DATE.max().date()),
                model=logistic().fit(data[cols],data.home_win))
    joblib.dump(bundle,MODEL)
    calibrated=[]
    for name in ("ensemble",selected,"calibrated"):
        subset=joined[joined.SEASON>="2025-26"].dropna(subset=[name])
        z=subset.groupby(["SEASON",pd.cut(subset[name],np.linspace(0,1,11),include_lowest=True)],observed=True)
        b=z.agg(n=("home_win","size"),observed=("home_win","mean"),forecast=(name,"mean")).reset_index()
        b["model"]=name
        calibrated.append(b.rename(columns={name:"bin"}))
    pd.concat(calibrated).to_csv(AUDIT/"calibration.csv",index=False)
    print("Candidate:",selected,"active:",deploy)
    print(scores[scores.season>="2025-26"].round(4).to_string(index=False))


if __name__=="__main__":
    train()
