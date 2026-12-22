"""Transforme un access.log (format « combined » Apache/Nginx) en sessions.

Les définitions des variables sont déduites de data/bot_sessions.csv : sa
génération n'est pas documentée, elles sont donc à valider.

Usage : python src/extract_features.py access.log sessions.csv
"""
import re
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

LINE = re.compile(
    r'(?P<ip>\S+) \S+ \S+ \[(?P<time>[^\]]+)\] "\S+ (?P<url>\S+)[^"]*" '
    r'(?P<status>\d{3}) \S+(?: "[^"]*" "(?P<agent>[^"]*)")?'
)
STATIC = (".css", ".js", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico",
          ".webp", ".woff", ".woff2", ".ttf")
TIMEOUT = timedelta(minutes=30)


def parse_log(lines) -> pd.DataFrame:
    rows = []
    for line in lines:
        m = LINE.match(line)
        if m:
            rows.append({
                "ip": m["ip"],
                "agent": m["agent"] or "",
                "time": datetime.strptime(m["time"], "%d/%b/%Y:%H:%M:%S %z"),
                "path": m["url"].split("?")[0],
                "status": int(m["status"]),
            })
    return pd.DataFrame(rows)


def session_features(s: pd.DataFrame) -> dict:
    n = len(s)
    p = s["path"].value_counts(normalize=True).to_numpy()
    gaps = s["time"].diff().dt.total_seconds().dropna().to_numpy()
    seconds = max(gaps.sum(), 1.0)
    depths = s["path"].map(lambda x: len([part for part in x.split("/") if part]))
    return {
        "request_count": n,
        "distinct_paths": s["path"].nunique(),
        "path_entropy": float(-(p * np.log2(p)).sum()) + 0.0,
        "static_asset_ratio": s["path"].str.lower().str.endswith(STATIC).mean(),
        "error_rate": (s["status"] >= 400).mean(),
        "not_found_rate": (s["status"] == 404).mean(),
        "auth_failure_rate": s["status"].isin([401, 403]).mean(),
        "requests_per_minute": n * 60 / seconds,
        "interval_cv": gaps.std() / gaps.mean() if gaps.sum() > 0 else 0.0,
        "max_depth": depths.max(),
        "distinct_depths": depths.nunique(),
    }


def extract_sessions(lines, min_requests: int = 3) -> pd.DataFrame:
    """Une session = même IP et user-agent, coupée après 30 min d'inactivité."""
    log = parse_log(lines)
    if log.empty:
        return pd.DataFrame()
    log = log.sort_values(["ip", "agent", "time"])
    new = log.groupby(["ip", "agent"])["time"].diff().gt(TIMEOUT)
    log["session"] = new.cumsum()
    rows = []
    for (ip, agent, _), s in log.groupby(["ip", "agent", "session"]):
        if len(s) >= min_requests:
            rows.append({"ip": ip, "user_agent": agent, **session_features(s)})
    return pd.DataFrame(rows)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
        out = extract_sessions(f)
    out.to_csv(sys.argv[2], index=False)
    print(f"{len(out)} sessions écrites dans {sys.argv[2]}")


if __name__ == "__main__":
    main()
