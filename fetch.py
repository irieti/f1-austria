import time
import requests
import pandas as pd
from pathlib import Path

BASE = "https://api.openf1.org/v1"
DATA = Path("data")
DATA.mkdir(exist_ok=True)


SEASONS = [2023, 2024, 2025, 2026]


def get(url, params=None):
    time.sleep(2)
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            if r.status_code == 404:
                return []
            r.raise_for_status()
            data = r.json()
            if isinstance(data, dict) and "detail" in data:
                return []
            return data
        except requests.RequestException as e:
            if attempt == 2:
                raise
            time.sleep(4 ** attempt)
    return []


def fetch_driver_map(session_key):
    drivers = get(f"{BASE}/drivers", {"session_key": session_key})
    mapping = {}
    for d in drivers:
        num  = d["driver_number"]
        slug = d["last_name"].lower().replace(" ", "_")
        team = d["team_name"].lower().replace(" ", "_")
        mapping[num] = {"driver_id": slug, "constructor_id": team}
    return mapping


def fetch_all_race_results(years):
    rows = []
    for year in years:
        meetings = get(f"{BASE}/meetings", {"year": year})
        gp_meetings = [m for m in meetings if "Grand Prix" in m.get("meeting_name", "")]

        for meeting in gp_meetings:
            mkey    = meeting["meeting_key"]
            circuit = meeting["circuit_short_name"].lower().replace(" ", "_")

            sessions = get(f"{BASE}/sessions", {"meeting_key": mkey, "session_name": "Race"})
            if not sessions:
                continue
            skey = sessions[0]["session_key"]

            driver_map = fetch_driver_map(skey)
            results    = get(f"{BASE}/session_result", {"session_key": skey})


            q_sessions = get(f"{BASE}/sessions", {"meeting_key": mkey, "session_name": "Qualifying"})
            grid_map   = {}
            if q_sessions:
                qkey    = q_sessions[0]["session_key"]
                q_results = get(f"{BASE}/session_result", {"session_key": qkey})
                for q in q_results:
                    grid_map[q["driver_number"]] = q["position"]

            for r in results:
                num = r["driver_number"]
                if num not in driver_map:
                    continue
                info = driver_map[num]
                rows.append({
                    "year":           year,
                    "round":          mkey,
                    "circuit_id":     circuit,
                    "driver_id":      info["driver_id"],
                    "constructor_id": info["constructor_id"],
                    "grid":           grid_map.get(num, r["position"]),
                    "finish":         r["position"],
                    "points":         r.get("points", 0.0),
                    "status":         "DNF" if r.get("dnf") else "Finished",
                })

        time.sleep(0.3)
    return pd.DataFrame(rows)


def fetch_current_standings():
    from datetime import datetime, timezone
    sessions = get(f"{BASE}/sessions", {"year": 2026, "session_name": "Race"})
    if not sessions:
        print("  No 2026 race sessions found")
        return pd.DataFrame()

    now = datetime.now(timezone.utc)
    past = [s for s in sessions if s["date_start"] < now.isoformat()]
    if not past:
        return pd.DataFrame()
    latest = sorted(past, key=lambda s: s["date_start"])[-1]
    skey   = latest["session_key"]

    standings  = get(f"{BASE}/championship_drivers", {"session_key": skey})
    driver_map = fetch_driver_map(skey)

    rows = []
    for entry in standings:
        num = entry["driver_number"]
        if num not in driver_map:
            continue
        info = driver_map[num]
        rows.append({
            "driver_id":      info["driver_id"],
            "constructor_id": info["constructor_id"],
            "champ_pos":      entry.get("position_current"),
            "champ_pts":      float(entry.get("points_current", 0)),
        })
    return pd.DataFrame(rows)


def fetch_austria_qualifying_2026():
    sessions = get(f"{BASE}/sessions", {"year": 2026, "country_name": "Austria", "session_name": "Qualifying"})
    if not sessions:
        print("  2026 Austrian GP qualifying not available yet")
        return pd.DataFrame()

    skey = sessions[0]["session_key"]
    driver_map = fetch_driver_map(skey)
    results = get(f"{BASE}/session_result", {"session_key": skey})

    rows = []
    for r in results:
        num = r["driver_number"]
        if num not in driver_map:
            continue
        rows.append({
            "driver_id":      driver_map[num]["driver_id"],
            "quali_position": r["position"],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Fetching all race results 2023-2026 from OpenF1")
    results = fetch_all_race_results(SEASONS)
    results.to_parquet(DATA / "all_race_results.parquet", index=False)
    print(f"  Saved {len(results)} rows\n")

    print("Fetching current 2026 standings")
    standings = fetch_current_standings()
    standings.to_parquet(DATA / "standings_2026.parquet", index=False)
    print(f"  Saved {len(standings)} rows\n")

    print("Fetching 2026 Austrian GP qualifying")
    quali = fetch_austria_qualifying_2026()
    quali.to_parquet(DATA / "qualifying_2026.parquet", index=False)
    print(f"  Saved {len(quali)} rows\n")

