"""Archive the exact local inputs for later point-in-time audits."""
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import NamedTemporaryFile

ROOT=Path(__file__).resolve().parents[1]


def snapshot(paths):
    dest=ROOT/"data/research/snapshots"
    dest.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with NamedTemporaryFile(dir=dest,delete=False) as temp:
        name=temp.name
    with ZipFile(name,"w",ZIP_DEFLATED) as archive:
        for path in paths:
            if path.is_file():
                archive.write(path,str(path.relative_to(ROOT)))
    Path(name).replace(dest/f"{stamp}.zip")

def previous_prices(downloaded_at):
    import pandas as pd
    archive_dir=ROOT/"data/research/snapshots"
    member="data/processed/nba_moneyline_odds.csv"
    for path in sorted(archive_dir.glob("*.zip"),reverse=True):
        with ZipFile(path) as archive:
            if member not in archive.namelist():
                continue
            with archive.open(member) as stream:
                old=pd.read_csv(stream)
        timestamps=pd.to_datetime(old.downloaded_at,utc=True,errors="coerce")
        if len(old) and timestamps.notna().all() and timestamps.max()<downloaded_at:
            return old.set_index(["event_id","bookmaker"])
    return None
