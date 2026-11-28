"""Read the latest published official NBA report, keyed by ET game date and matchup."""
from collections import defaultdict
from io import BytesIO
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen
from datetime import datetime
from zoneinfo import ZoneInfo
from nba_api.stats.static.teams import get_teams
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
EAST=ZoneInfo("America/New_York")
NAMES={team["full_name"]:team["abbreviation"] for team in get_teams()}
NAMES.update({"LA Clippers":"LAC","Los Angeles Clippers":"LAC"})
STATES={"Out","Doubtful","Questionable","Probable","Available"}


def parse(content):
    groups=defaultdict(dict)
    date=match=side=None
    for page in PdfReader(BytesIO(content)).pages:
        lines=defaultdict(list)
        def token(text,cm,tm,*_):
            if text.strip() and 75 < tm[5] < 535:
                lines[round(tm[5])].append((tm[4],text.strip()))
        page.extract_text(visitor_text=token)
        for _,words in sorted(lines.items()):
            words.sort()
            def field(left,right):
                return " ".join(text for x,text in words if left<=x<right)
            day=field(10,100)
            if re.fullmatch(r"\d{2}/\d{2}/\d{4}",day):
                date=datetime.strptime(day,"%m/%d/%Y").date().isoformat()
            game=field(193,260)
            if re.fullmatch(r"[A-Z]{2,3}@[A-Z]{2,3}",game):
                match,side=game,None
            name=field(260,420)
            if name and name!="Team":
                side=NAMES.get(name)
            status=field(580,660)
            player=field(420,580)
            if status in STATES and side and date and match and side in match.split("@") and "," in player:
                last,first=player.split(",",1)
                groups[date,match,side][f"{first.strip()} {last.strip()}"]=status
    if not groups:
        raise ValueError("unrecognized NBA report layout")
    return groups


def current(now):
    season=now.year-int(now.month<9)
    page=f"https://official.nba.com/nba-injury-report-{season}-{str(season+1)[-2:]}-season/"
    with urlopen(Request(page,headers={"User-Agent":"Mozilla/5.0"}),timeout=10) as response:
        html=response.read().decode()
    pattern=r"https://ak-static\.cms\.nba\.com/referee/injury/Injury-Report_(\d{4}-\d\d-\d\d)_(\d\d_\d\d[AP]M)\.pdf"
    links=[]
    for item in re.finditer(pattern,html):
        stamp=datetime.strptime(" ".join(item.groups()),"%Y-%m-%d %I_%M%p").replace(tzinfo=EAST)
        if 0<=(now-stamp).total_seconds()<=86400:
            links.append((stamp,item[0]))
    if not links:
        raise ValueError("no current NBA report")
    stamp,url=max(links)
    cache=ROOT/"data/research/official"
    cache.mkdir(parents=True,exist_ok=True)
    path=cache/url.rsplit("/",1)[1]
    if path.exists():
        content=path.read_bytes()
    else:
        with urlopen(Request(url,headers={"User-Agent":"Mozilla/5.0"}),timeout=12) as response:
            content=response.read()
        groups=parse(content)
        path.write_bytes(content)
        return groups,stamp,url
    return parse(content),stamp,url
