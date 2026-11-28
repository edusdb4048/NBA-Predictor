"""Rotation evidence and a compact cache of completed ESPN game summaries."""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from numpy import dot
from team_context import ROOT

CACHE=ROOT/"data/research/boxes"
COLUMNS=["out_minutes","out_creation","uncertain_minutes","duels"]
STATES={"Out","Doubtful","Questionable","Probable","Available"}


def key(name):
    value=unicodedata.normalize("NFKD",name.casefold())
    value="".join(c for c in value if c.isalnum())
    return re.sub(r"(jr|sr|iii|ii|iv)$","",value)


def fetch(path):
    with urlopen("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/"+path,timeout=12) as response:
        return json.load(response)


def cached_box(event):
    CACHE.mkdir(exist_ok=True,parents=True)
    dest=CACHE/f"{event}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    data=fetch("summary?event="+str(event))
    if not data["header"]["competitions"][0]["status"]["type"]["completed"]:
        raise ValueError("Game not final")
    players={}
    for side in data["boxscore"]["players"]:
        line=side["statistics"][0]
        for row in line["athletes"]:
            athlete=row.get("athlete",{})
            if row.get("didNotPlay") or not row.get("stats") or not athlete.get("id") or not athlete.get("displayName"):
                continue
            stats=dict(zip(line["labels"],row["stats"]))
            if stats["MIN"] in ("--","DNP",""):
                continue
            minutes=stats["MIN"].split(":")
            minutes=float(minutes[0])+(float(minutes[1])/60 if len(minutes)>1 else 0)
            if minutes>0:
                players[str(athlete["id"])]=[str(side["team"]["id"]),athlete["displayName"],minutes,int(stats["PTS"]),int(stats["AST"])]
    if len({p[0] for p in players.values()})!=2:
        raise ValueError("Incomplete box score")
    plays=data.get("plays") or []
    duels=Counter()
    for play in plays:
        pair=[str(p.get("athlete",{}).get("id","")) for p in play.get("participants",[])]
        if len(pair)!=2 or not all(p in players for p in pair) or players[pair[0]][0]==players[pair[1]][0]:
            continue
        desc=play.get("text","")
        steal=re.search(r"\(([^()]+) steals\)",desc)
        if " blocks " in desc:
            defender=key(desc.split(" blocks ")[0])
        elif steal:
            defender=key(steal[1])
        else:
            continue
        for d,a in (pair,pair[::-1]):
            if key(players[d][1])==defender:
                duels[(players[d][0],key(players[d][1]),key(players[a][1]))]+=1
                break
    result=dict(players=list(players.values()),duels=[[*k,count] for k,count in duels.items()],plays=bool(plays))
    with NamedTemporaryFile(dir=CACHE,delete=False,mode="w",encoding="utf-8") as tmp:
        json.dump(result,tmp)
    Path(tmp.name).replace(dest)
    return result


def rotation(games):
    """Five team games. A DNP contributes zero to minutes and creation per team game."""
    if len(games)!=5 or any(g is None for g in games):
        return {}
    rows=defaultdict(lambda:[0.,0.,0.])
    for game in games:
        for name,minutes,pts,ast in game:
            r=rows[key(name)]
            r[0]+=minutes/5
            r[1]+=(pts+ast)/5
            r[2]+=.2
    return dict(rows)


def personnel(rot,report):
    reserve=sorted((v for n,v in rot.items() if report.get(n)!="Out"),reverse=True)[5:]
    minutes=sum(r[0] for r in reserve)
    rate=sum(r[1] for r in reserve)/minutes if minutes else 0
    absent=creation=uncertain=0.
    for name,(mins,work,_) in rot.items():
        state=report.get(name)
        if state=="Out":
            absent+=mins
            creation+=work-mins*rate
        if state in ("Doubtful","Questionable"):
            uncertain+=mins
    return absent,creation,uncertain


def signals(home,away,rotations,reports,boxes):
    a=personnel(rotations[away],reports[away])
    h=personnel(rotations[home],reports[home])
    values=[x-y for x,y in zip(a,h)]
    net=0.
    samples=0
    for b in boxes:
        if not b or not b["plays"]:
            continue
        samples+=1
        for side,d,op,n in b["duels"]:
            side=str(side)
            other=away if side==home else home
            dr=rotations.get(side,{}).get(d)
            ar=rotations[other].get(op)
            if dr and ar and reports[side].get(d)!="Out" and reports[other].get(op)!="Out":
                net+=(1 if side==home else -1)*n*dr[2]*ar[2]
    return values+[net/(2+samples)],samples
