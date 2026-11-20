"""SQLite data model + business logic for the Smart Maritime Operations Assistant.

Tables: vessels, ports, route_segments, maintenance_alerts, supplier_quotes, actions, meta.
Vessel positions are *derived* from (lane_id, progress_nm), so simulated ships can only ever
sit on pre-validated water-only sea lanes (see geo.py / scripts/generate_sea_lanes.py).
"""
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

import geo

DB_PATH = os.environ.get("MARITIME_DB", "maritime_routes.db")
SEED_FILE = Path(__file__).parent / "mock_data.json"

# Business-value assumptions (synthetic demo values, documented in the README)
FUEL_PRICE_EUR_PER_T = 600.0
CO2_T_PER_T_FUEL = 3.151  # IMO emission factor for VLSFO

TABLES = {"vessels", "ports", "route_segments", "maintenance_alerts", "supplier_quotes", "actions", "custom_lanes"}
ROUTE_MIN_SAVING_PCT = 5.0
ROUTE_MIN_SAVING_EUR = 10_000.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS vessels (
    vessel_id TEXT PRIMARY KEY, name TEXT, region TEXT,
    lat REAL, lon REAL, speed_knots REAL, destination TEXT, last_updated TEXT,
    lane_id TEXT, progress_nm REAL, direction INTEGER, heading REAL, s0 REAL, ref_speed REAL
);
CREATE TABLE IF NOT EXISTS ports (
    name TEXT PRIMARY KEY, lat REAL, lon REAL, berth_status TEXT, avg_wait_h REAL
);
CREATE TABLE IF NOT EXISTS route_segments (
    segment_id INTEGER PRIMARY KEY AUTOINCREMENT, vessel_id TEXT, lane_id TEXT, route_name TEXT,
    weather_forecast TEXT, fuel_consumption_tons_day REAL, emissions_rating TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS maintenance_alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT, vessel_id TEXT, equipment_name TEXT,
    health_status TEXT, recommended_action TEXT, spare_part_ordered TEXT, source TEXT DEFAULT 'seed'
);
CREATE TABLE IF NOT EXISTS supplier_quotes (
    quote_id INTEGER PRIMARY KEY AUTOINCREMENT, supplier TEXT, port TEXT, item TEXT,
    quantity REAL, unit TEXT, unit_price_eur REAL, delivery_date TEXT, vessel_id TEXT,
    status TEXT, source TEXT
);
CREATE TABLE IF NOT EXISTS actions (
    action_id INTEGER PRIMARY KEY AUTOINCREMENT, vessel_id TEXT, category TEXT, title TEXT,
    rationale TEXT, est_saving_eur REAL, status TEXT DEFAULT 'Pending', payload TEXT,
    created_at TEXT, decided_at TEXT
);
CREATE TABLE IF NOT EXISTS custom_lanes (
    lane_id TEXT PRIMARY KEY, name TEXT, origin TEXT, destination TEXT, path_json TEXT
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


@contextmanager
def _db():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _now():
    return datetime.now().strftime("%H:%M:%S")


# --------------------------------------------------------------------------- setup
def init_db():
    with _db() as c:
        c.executescript(SCHEMA)
        for lane in c.execute("SELECT * FROM custom_lanes").fetchall():
            geo.register_lane(lane["lane_id"], lane["name"], lane["origin"], lane["destination"],
                              json.loads(lane["path_json"]))
        if c.execute("SELECT COUNT(*) FROM vessels").fetchone()[0] == 0:
            _seed(c)


def reset_demo():
    with _db() as c:
        for t in TABLES | {"meta"}:
            c.execute(f"DROP TABLE IF EXISTS {t}")
    init_db()


def _seed(c):
    data = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    for v in data["vessels"]:
        lane = geo.lanes()[v["lane_id"]]
        prog = v["progress"] * lane["length_nm"]
        lat, lon, hdg = geo.position_at(v["lane_id"], prog)
        dest = lane["destination"] if v["direction"] > 0 else lane["origin"]
        s0 = prog if v["direction"] > 0 else 2 * lane["length_nm"] - prog  # unfolded ping-pong coordinate
        c.execute(
            "INSERT INTO vessels VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (v["vessel_id"], v["name"], v["region"], lat, lon, v["speed_knots"], dest, _now(),
             v["lane_id"], prog, v["direction"], hdg, s0, v["speed_knots"]),
        )
    for p in data["ports"]:
        pos = geo.ports()[p["name"]]
        c.execute("INSERT INTO ports VALUES (?,?,?,?,?)", (p["name"], pos["lat"], pos["lon"], p["berth_status"], p["avg_wait_h"]))
    for r in data["routes"]:
        c.execute(
            "INSERT INTO route_segments (vessel_id,lane_id,route_name,weather_forecast,fuel_consumption_tons_day,emissions_rating,status) VALUES (?,?,?,?,?,?,?)",
            (r["vessel_id"], r["lane_id"], r["route_name"], r["weather_forecast"], r["fuel_consumption_tons_day"], r["emissions_rating"], r["status"]),
        )
    for m in data["maintenance"]:
        c.execute(
            "INSERT INTO maintenance_alerts (vessel_id,equipment_name,health_status,recommended_action,spare_part_ordered) VALUES (?,?,?,?,?)",
            (m["vessel_id"], m["equipment_name"], m["health_status"], m["recommended_action"], m["spare_part_ordered"]),
        )
    for q in data["quotes"]:
        c.execute(
            "INSERT INTO supplier_quotes (supplier,port,item,quantity,unit,unit_price_eur,delivery_date,vessel_id,status,source) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (q["supplier"], q["port"], q["item"], q["quantity"], q["unit"], q["unit_price_eur"], q["delivery_date"], q["vessel_id"], q["status"], q["source"]),
        )
    c.execute("INSERT OR REPLACE INTO meta VALUES ('clock', ?)", (json.dumps({"sim0": 0.0, "t0": time.time(), "speedup": 120, "running": 1}),))
    _seed_actions(c)


# --------------------------------------------------------------------------- reads
def get_table_data(table):
    if table not in TABLES:
        raise ValueError(f"Unknown table {table}")
    with _db() as c:
        return pd.read_sql(f"SELECT * FROM {table}", c)


def get_vessels():
    """Vessels enriched with voyage, progress and ETA."""
    sync_positions()
    df = get_table_data("vessels")
    lanes = geo.lanes()
    rows = []
    for _, v in df.iterrows():
        lane = lanes[v.lane_id]
        remaining = (lane["length_nm"] - v.progress_nm) if v.direction > 0 else v.progress_nm
        origin, dest = (lane["origin"], lane["destination"]) if v.direction > 0 else (lane["destination"], lane["origin"])
        rows.append({
            **v.to_dict(),
            "voyage": f"{origin} → {dest}",
            "progress_pct": round(100 * (1 - remaining / lane["length_nm"]), 0),
            "eta_h": round(remaining / max(v.speed_knots, 1), 1),
            "remaining_nm": round(remaining, 0),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- simulation
# Positions are a pure function of (vessel anchor s0, speed, simulation clock). The browser map evaluates the
# same function in JavaScript, so ships move smoothly without the map ever being re-rendered by the server.
def _clock(c):
    return json.loads(c.execute("SELECT value FROM meta WHERE key='clock'").fetchone()[0])


def _sim_elapsed(clk, now):
    return clk["sim0"] + ((now - clk["t0"]) * clk["speedup"] if clk["running"] else 0.0)


def get_clock():
    with _db() as c:
        return _clock(c)


def set_clock(speedup=None, running=None, now=None):
    """Change simulation speed / pause. Writes only on a real change, so the map HTML stays identical otherwise."""
    with _db() as c:
        clk = _clock(c)
        new_speed = clk["speedup"] if speedup is None else speedup
        new_run = clk["running"] if running is None else int(running)
        if new_speed == clk["speedup"] and new_run == clk["running"]:
            return
        now = now or time.time()
        c.execute("INSERT OR REPLACE INTO meta VALUES ('clock', ?)",
                  (json.dumps({"sim0": _sim_elapsed(clk, now), "t0": now, "speedup": new_speed, "running": new_run}),))


def _fold(s, length):
    """Unfolded distance -> (progress along lane, direction). Ships turn around at each end."""
    m = s % (2 * length)
    return (m, 1) if m <= length else (2 * length - m, -1)


def sync_positions(now=None):
    """Write the current simulated position of every vessel to the database."""
    now = now or time.time()
    with _db() as c:
        sim = _sim_elapsed(_clock(c), now)
        for v in c.execute("SELECT * FROM vessels").fetchall():
            lane = geo.lanes()[v["lane_id"]]
            prog, direction = _fold(v["s0"] + v["speed_knots"] * sim / 3600.0, lane["length_nm"])
            lat, lon, hdg = geo.position_at(v["lane_id"], prog)
            c.execute(
                "UPDATE vessels SET lat=?, lon=?, destination=?, last_updated=?, progress_nm=?, direction=?, heading=? WHERE vessel_id=?",
                (round(lat, 5), round(lon, 5), lane["destination"] if direction > 0 else lane["origin"], _now(),
                 prog, direction, (hdg + (0 if direction > 0 else 180)) % 360, v["vessel_id"]),
            )


# --------------------------------------------------------------------------- route economics
def route_options():
    """Every route option with distance, voyage fuel, CO2 and cost, computed from lane geometry."""
    with _db() as c:
        routes = c.execute(
            "SELECT r.*, v.name AS vessel_name, v.speed_knots, v.ref_speed FROM route_segments r JOIN vessels v USING(vessel_id)"
        ).fetchall()
    rows = []
    for r in routes:
        dist = geo.lane_length_nm(r["lane_id"])
        hours = dist / r["speed_knots"]
        burn = r["fuel_consumption_tons_day"] * (r["speed_knots"] / r["ref_speed"]) ** 3  # cube law
        fuel = hours / 24 * burn
        rows.append({
            "segment_id": r["segment_id"], "vessel_id": r["vessel_id"], "vessel": r["vessel_name"],
            "speed_knots": r["speed_knots"],
            "route": r["route_name"], "lane_id": r["lane_id"], "status": r["status"],
            "weather": r["weather_forecast"], "cii": r["emissions_rating"],
            "distance_nm": round(dist, 0), "hours": round(hours, 1),
            "burn_t_day": round(burn, 1), "voyage_fuel_t": round(fuel, 1),
            "voyage_co2_t": round(fuel * CO2_T_PER_T_FUEL, 1),
            "voyage_cost_eur": round(fuel * FUEL_PRICE_EUR_PER_T, 0),
        })
    return pd.DataFrame(rows)


def route_saving(vessel_id):
    """Compare the active route with the AI-recommended alternative for one vessel (or None)."""
    df = route_options()
    df = df[df.vessel_id == vessel_id]
    active, alt = df[df.status == "Active"], df[df.status.str.startswith("Recommended")]
    if active.empty or alt.empty:
        return None
    a, b = active.iloc[0], alt.iloc[0]
    fuel = a.voyage_fuel_t - b.voyage_fuel_t
    return {
        "vessel_id": vessel_id, "active": a.route, "alternative": b.route, "segment_id": int(b.segment_id),
        "fuel_saved_t": round(fuel, 1), "fuel_saved_pct": round(100 * fuel / a.voyage_fuel_t, 0),
        "co2_saved_t": round(fuel * CO2_T_PER_T_FUEL, 1), "eur_saved": round(fuel * FUEL_PRICE_EUR_PER_T, 0),
        "extra_nm": round(b.distance_nm - a.distance_nm, 0), "extra_h": round(b.hours - a.hours, 1),
        "cii_from": a.cii, "cii_to": b.cii, "weather_active": a.weather, "weather_alt": b.weather,
    }


def optimize_routes(vessel_id, fuel_weight=40.0, eta_weight=25.0, weather_weight=25.0, emissions_weight=10.0):
    """Rank route candidates with a transparent deterministic multi-objective score."""
    df = route_options()
    df = df[(df.vessel_id == vessel_id) & (df.status != "Superseded")].copy()
    if df.empty:
        return pd.DataFrame()

    active = df[df.status == "Active"]
    if active.empty:
        active = df.iloc[[0]]
    active_row = active.iloc[0]
    vessel_name = active_row["vessel"]
    vessel_speed = float(active_row["speed_knots"])
    active_lane = geo.lanes()[active_row["lane_id"]]
    origin = active_lane["origin"]
    destination = active_lane["destination"]

    existing_lane_ids = set(df["lane_id"])
    generated_count = 0
    for candidate in geo.alternative_lane_paths(origin, destination, limit=4):
        candidate_lane_ids = tuple(candidate["lane_ids"])
        if active_row["lane_id"] in candidate_lane_ids:
            continue
        lane_id = "OPT-" + vessel_id + "-" + "-".join(candidate_lane_ids)
        if lane_id in existing_lane_ids:
            continue
        geo.register_lane(
            lane_id,
            "Optimized via " + " -> ".join(candidate_lane_ids),
            origin,
            destination,
            candidate["path"],
        )
        distance = geo.lane_length_nm(lane_id)
        hours = distance / vessel_speed
        burn = float(active_row["burn_t_day"])
        fuel = hours / 24 * burn
        df = pd.concat([df, pd.DataFrame([{
            "segment_id": None,
            "vessel_id": vessel_id,
            "vessel": vessel_name,
            "speed_knots": vessel_speed,
            "route": "Optimized via " + " -> ".join(candidate_lane_ids),
            "lane_id": lane_id,
            "status": "Optimized candidate",
            "weather": active_row["weather"],
            "cii": active_row["cii"],
            "distance_nm": round(distance, 0),
            "hours": round(hours, 1),
            "burn_t_day": round(burn, 1),
            "voyage_fuel_t": round(fuel, 1),
            "voyage_co2_t": round(fuel * CO2_T_PER_T_FUEL, 1),
            "voyage_cost_eur": round(fuel * FUEL_PRICE_EUR_PER_T, 0),
        }])], ignore_index=True)
        generated_count += 1

    if generated_count == 0:
        base_path = active_lane["path"]
        for label, latitude_shift in (("Northern", 1.5), ("Southern", -1.5)):
            lane_id = f"OPT-{vessel_id}-{active_row['lane_id']}-{label.upper()}"
            adjusted_path = [
                (max(-85.0, min(85.0, lat + latitude_shift)), lon)
                for lat, lon in base_path
            ]
            geo.register_lane(lane_id, label + " " + active_row["route"], origin, destination, adjusted_path)
            distance = geo.lane_length_nm(lane_id)
            hours = distance / vessel_speed
            burn = float(active_row["burn_t_day"])
            fuel = hours / 24 * burn
            df = pd.concat([df, pd.DataFrame([{
                "segment_id": None,
                "vessel_id": vessel_id,
                "vessel": vessel_name,
                "speed_knots": vessel_speed,
                "route": label + " " + active_row["route"],
                "lane_id": lane_id,
                "status": "Optimized candidate",
                "weather": active_row["weather"],
                "cii": active_row["cii"],
                "distance_nm": round(distance, 0),
                "hours": round(hours, 1),
                "burn_t_day": round(burn, 1),
                "voyage_fuel_t": round(fuel, 1),
                "voyage_co2_t": round(fuel * CO2_T_PER_T_FUEL, 1),
                "voyage_cost_eur": round(fuel * FUEL_PRICE_EUR_PER_T, 0),
            }])], ignore_index=True)

    def normalized(values):
        lo, hi = float(values.min()), float(values.max())
        if hi <= lo:
            return pd.Series(0.0, index=values.index)
        return (values.astype(float) - lo) / (hi - lo)

    def weather_risk(text):
        m = re.search(r"\bForce\s*(\d)", str(text), re.I)
        return float(m.group(1)) if m else 5.0

    def cii_risk(rating):
        letter = str(rating).strip().upper()[:1]
        return {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "E": 5.0}.get(letter, 3.0)

    total_weight = max(1.0, fuel_weight + eta_weight + weather_weight + emissions_weight)
    metrics = pd.DataFrame(index=df.index)
    metrics["fuel"] = normalized(df["voyage_fuel_t"])
    metrics["eta"] = normalized(df["hours"])
    metrics["weather"] = normalized(df["weather"].map(weather_risk))
    metrics["emissions"] = normalized(df["cii"].map(cii_risk))
    df["score"] = (
        100.0
        - 100.0 * (
            fuel_weight / total_weight * metrics["fuel"]
            + eta_weight / total_weight * metrics["eta"]
            + weather_weight / total_weight * metrics["weather"]
            + emissions_weight / total_weight * metrics["emissions"]
        )
    ).round(1)

    active = df[df.status == "Active"]
    if not active.empty:
        active_row = active.iloc[0]
        df["vs_active_fuel_t"] = (df["voyage_fuel_t"] - active_row["voyage_fuel_t"]).round(1)
        df["vs_active_hours"] = (df["hours"] - active_row["hours"]).round(1)

    return df.sort_values(["score", "voyage_cost_eur"], ascending=[False, True]).reset_index(drop=True)



# --------------------------------------------------------------------------- speed advisor (just-in-time arrival)
MIN_SPEED_KN = 10.0  # operational floor (demo assumption)


def speed_plan(vessel_id, peak_wave_24h_m=None):
    """Recommend a slower speed for the rest of the current leg, or None.

    Model: fuel burn per day follows the cube law around the service speed, so the fuel for a leg scales with speed squared.
    Target = arrive when the berth is actually free (service-speed ETA + typical port wait) instead of arriving early and
    waiting at anchor. Respects open maintenance limits and reduces speed in forecast severe seas.
    """
    v = get_vessels().set_index("vessel_id")
    if vessel_id not in v.index:
        return None
    r = v.loc[vessel_id]
    length = geo.lane_length_nm(r.lane_id)
    remaining = (length - r.progress_nm) if r.direction > 0 else r.progress_nm
    if remaining < 10:
        return None
    with _db() as c:
        route = c.execute("SELECT fuel_consumption_tons_day FROM route_segments WHERE vessel_id=? AND status='Active'", (vessel_id,)).fetchone()
        port = c.execute("SELECT * FROM ports WHERE name=?", (r.destination,)).fetchone()
        alerts = c.execute("SELECT recommended_action FROM maintenance_alerts WHERE vessel_id=?", (vessel_id,)).fetchall()
    if not route:
        return None
    wait = float(port["avg_wait_h"]) if port else 0.0
    cap = None
    for (txt,) in alerts:
        m = re.search(r"speed to (\d+(?:\.\d+)?)\s*(?:knots|kn)", txt or "", re.I)
        if m:
            cap = min(cap or 99.0, float(m.group(1)))
    v0, ref = float(r.speed_knots), float(r.ref_speed)
    k = route["fuel_consumption_tons_day"] / ref ** 3

    def fuel(speed):
        return remaining / 24 * k * speed ** 2

    v_jit = remaining / (remaining / ref + wait)
    weather_limit = max(MIN_SPEED_KN, v0 * 0.85) if peak_wave_24h_m is not None and peak_wave_24h_m >= 4.0 else None
    limits = [v_jit, cap, weather_limit]
    target = min(limit for limit in limits if limit is not None)
    v_rec = round(max(MIN_SPEED_KN, min(target, v0)), 1)
    if v_rec > v0 - 0.5:
        return None
    if weather_limit is not None and weather_limit < v_jit and (cap is None or weather_limit < cap):
        reason = f"reduce speed for forecast severe seas ({peak_wave_24h_m:.1f} m peak waves in the next 24 h at the current position)"
    elif cap and cap <= v_jit + 0.05:
        reason = f"open maintenance alert limits speed to {cap:g} kn"
    else:
        reason = f"arrive when the berth is free ({port['berth_status'].lower()}, about {wait:g} h wait) instead of waiting at anchor"
    saved = fuel(v0) - fuel(v_rec)
    slot_h = remaining / ref + wait
    return {
        "vessel_id": vessel_id, "name": r["name"], "destination": r.destination, "remaining_nm": round(remaining, 0),
        "v_now": v0, "v_rec": v_rec, "reason": reason, "cap": cap, "wait_h": wait,
        "fuel_saved_t": round(saved, 1), "co2_saved_t": round(saved * CO2_T_PER_T_FUEL, 1), "eur_saved": round(saved * FUEL_PRICE_EUR_PER_T, 0),
        "eta_now_h": round(remaining / v0, 1), "eta_rec_h": round(remaining / v_rec, 1),
        "delay_h": round(max(0.0, remaining / v_rec - slot_h), 1),
    }


def queue_speed_action(vessel_id, peak_wave_24h_m=None):
    """Create a pending speed action from the current plan. Returns 'created', 'exists' or 'none'."""
    plan = speed_plan(vessel_id, peak_wave_24h_m=peak_wave_24h_m)
    if not plan:
        return "none"
    with _db() as c:
        if c.execute("SELECT 1 FROM actions WHERE vessel_id=? AND category='Speed' AND status='Pending'", (vessel_id,)).fetchone():
            return "exists"
        timing = (f"{plan['delay_h']} h later than the berth slot" if plan["delay_h"] > 0.05 else "still on time for the berth slot")
        create_action(
            c, vessel_id, "Speed", f"Set {vessel_id} speed to {plan['v_rec']} kn",
            f"Slow from {plan['v_now']} to {plan['v_rec']} kn for the last {int(plan['remaining_nm'])} nm to {plan['destination']}: {plan['reason']}. "
            f"Saves {plan['fuel_saved_t']} t fuel and {plan['co2_saved_t']} t CO2; ETA {plan['eta_now_h']} to {plan['eta_rec_h']} h, {timing}.",
            plan["eur_saved"], {"type": "speed", "vessel_id": vessel_id, "speed": plan["v_rec"]},
        )
    return "created"


def queue_route_action(vessel_id, segment_id=None, lane_id=None):
    """Queue the selected optimized route for approval; never execute it immediately."""
    optimized = optimize_routes(vessel_id)
    if lane_id is not None:
        selected = optimized[optimized.lane_id == lane_id]
    else:
        selected = optimized[optimized.segment_id == segment_id]
    if selected.empty:
        return "none"
    route = selected.iloc[0]
    active = optimized[optimized.status == "Active"]
    if active.empty:
        return "none"
    with _db() as c:
        if c.execute(
            "SELECT 1 FROM actions WHERE vessel_id=? AND category='Route' AND status='Pending'",
            (vessel_id,),
        ).fetchone():
            return "exists"
        active_route = active.iloc[0]
        fuel_saved = round(active_route["voyage_fuel_t"] - route["voyage_fuel_t"], 1)
        fuel_saved_pct = 100.0 * fuel_saved / max(float(active_route["voyage_fuel_t"]), 0.001)
        eur_saved = round(fuel_saved * FUEL_PRICE_EUR_PER_T, 0)
        if fuel_saved_pct < ROUTE_MIN_SAVING_PCT and eur_saved < ROUTE_MIN_SAVING_EUR:
            return "below_threshold"
        co2_saved = round(fuel_saved * CO2_T_PER_T_FUEL, 1)
        create_action(
            c, vessel_id, "Route", f"Switch {vessel_id} to {route['route']}",
            f"Optimized score {route['score']:.1f}/100. "
            f"{active_route['weather']} -> {route['weather']}; "
            f"{fuel_saved:+.1f} t voyage fuel, {route['vs_active_hours']:+.1f} h ETA, "
            f"{route['distance_nm'] - active_route['distance_nm']:+.0f} nm.",
            eur_saved if eur_saved > 0 else None,
            _route_action_payload(route),
        )
    return "created"


def _route_action_payload(route):
    if pd.notna(route["segment_id"]):
        return {"type": "route", "segment_id": int(route["segment_id"])}
    lane = geo.lanes()[route["lane_id"]]
    return {
        "type": "route",
        "lane_id": route["lane_id"],
        "route_name": route["route"],
        "weather": route["weather"],
        "cii": route["cii"],
        "fuel_t_day": route["burn_t_day"],
        "origin": lane["origin"],
        "destination": lane["destination"],
        "path": lane["path"],
    }


# --------------------------------------------------------------------------- actions (human approval queue)
def create_action(c, vessel_id, category, title, rationale, est_saving, payload):
    c.execute(
        "INSERT INTO actions (vessel_id,category,title,rationale,est_saving_eur,status,payload,created_at) VALUES (?,?,?,?,?,'Pending',?,?)",
        (vessel_id, category, title, rationale, est_saving, json.dumps(payload), datetime.now().strftime("%Y-%m-%d %H:%M")),
    )


def _seed_actions(c):
    c.commit()
    for vid in [r[0] for r in c.execute("SELECT DISTINCT vessel_id FROM route_segments").fetchall()]:
        ranked = optimize_routes(vid)
        active = ranked[ranked.status == "Active"] if not ranked.empty else ranked
        candidates = ranked[ranked.status != "Active"] if not ranked.empty else ranked
        if not active.empty and not candidates.empty:
            best = candidates.iloc[0]
            a = active.iloc[0]
            fuel_saved = round(a["voyage_fuel_t"] - best["voyage_fuel_t"], 1)
            fuel_saved_pct = 100.0 * fuel_saved / max(float(a["voyage_fuel_t"]), 0.001)
            eur_saved = fuel_saved * FUEL_PRICE_EUR_PER_T
            if fuel_saved_pct < ROUTE_MIN_SAVING_PCT and eur_saved < ROUTE_MIN_SAVING_EUR:
                continue
            payload = _route_action_payload(best)
            create_action(
                c, vid, "Route", f"Switch {vid} to {best['route']}",
                f"Best deterministic optimization score {best['score']:.1f}/100. "
                f"{a['weather']} -> {best['weather']}; "
                f"{fuel_saved:+.1f} t voyage fuel and {best['vs_active_hours']:+.1f} h ETA "
                f"for {best['distance_nm'] - a['distance_nm']:+.0f} nm.",
                round(fuel_saved * FUEL_PRICE_EUR_PER_T, 0) if fuel_saved > 0 else None,
                payload,
            )
    for a in c.execute("SELECT * FROM maintenance_alerts WHERE spare_part_ordered='Pending Approval'").fetchall():
        create_action(
            c, a["vessel_id"], "Maintenance", f"Order spare part: {a['equipment_name']} ({a['vessel_id']})",
            f"{a['health_status']}. {a['recommended_action']}.", None, {"type": "maintenance", "alert_id": a["alert_id"]},
        )


def list_actions(status=None):
    with _db() as c:
        q = "SELECT * FROM actions" + (" WHERE status=?" if status else "") + " ORDER BY action_id DESC"
        return pd.read_sql(q, c, params=(status,) if status else None)


def approve_action(action_id):
    """Execute an approved action against the data model. Returns a human-readable result."""
    with _db() as c:
        a = c.execute("SELECT * FROM actions WHERE action_id=? AND status='Pending'", (action_id,)).fetchone()
        if not a:
            return "Action is no longer pending."
        p, msg = json.loads(a["payload"]), "Approved."
        if p["type"] == "route":
            c.commit()
            sync_positions()
            seg = None
            if "segment_id" in p:
                seg = c.execute("SELECT * FROM route_segments WHERE segment_id=?", (p["segment_id"],)).fetchone()
            else:
                lane_id = p["lane_id"]
                lane = geo.lanes().get(lane_id)
                if lane is None and p.get("path"):
                    lane = geo.register_lane(
                        lane_id, p["route_name"], p["origin"], p["destination"], p["path"]
                    )
                if lane is None:
                    candidates = optimize_routes(a["vessel_id"])
                    candidate = candidates[candidates.lane_id == lane_id]
                    if candidate.empty:
                        raise ValueError(f"Unable to reconstruct optimized lane '{lane_id}'.")
                    lane = geo.lanes()[lane_id]
                c.execute(
                    "INSERT OR REPLACE INTO custom_lanes (lane_id,name,origin,destination,path_json) VALUES (?,?,?,?,?)",
                    (lane_id, lane["name"], lane["origin"], lane["destination"],
                     json.dumps(lane["path"])),
                )
                c.execute(
                    "INSERT INTO route_segments (vessel_id,lane_id,route_name,weather_forecast,fuel_consumption_tons_day,emissions_rating,status) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (a["vessel_id"], lane_id, p["route_name"], p["weather"], p["fuel_t_day"], p["cii"], "Candidate"),
                )
                seg = c.execute(
                    "SELECT * FROM route_segments WHERE vessel_id=? AND lane_id=? ORDER BY segment_id DESC LIMIT 1",
                    (a["vessel_id"], lane_id),
                ).fetchone()
            v = c.execute("SELECT * FROM vessels WHERE vessel_id=?", (seg["vessel_id"],)).fetchone()
            prog = geo.nearest_progress(seg["lane_id"], v["lat"], v["lon"])
            new_len = geo.lane_length_nm(seg["lane_id"])
            target = prog if v["direction"] > 0 else 2 * new_len - prog
            s0 = target - v["speed_knots"] * _sim_elapsed(_clock(c), time.time()) / 3600.0
            c.execute("UPDATE route_segments SET status='Superseded' WHERE vessel_id=? AND status='Active'", (seg["vessel_id"],))
            c.execute("UPDATE route_segments SET status='Active' WHERE segment_id=?", (seg["segment_id"],))
            c.execute("UPDATE vessels SET lane_id=?, progress_nm=?, s0=? WHERE vessel_id=?", (seg["lane_id"], prog, s0, seg["vessel_id"]))
            msg = f"{seg['vessel_id']} re-routed via {seg['route_name']}. The map now shows the new lane."
        elif p["type"] == "speed":
            c.commit()
            sync_positions()
            v = c.execute("SELECT * FROM vessels WHERE vessel_id=?", (p["vessel_id"],)).fetchone()
            sim = _sim_elapsed(_clock(c), time.time())
            s_now = v["s0"] + v["speed_knots"] * sim / 3600.0  # keep the position continuous across the speed change
            c.execute("UPDATE vessels SET speed_knots=?, s0=? WHERE vessel_id=?", (p["speed"], s_now - p["speed"] * sim / 3600.0, p["vessel_id"]))
            msg = f"{p['vessel_id']} speed set to {p['speed']} kn. ETA and fuel burn updated across the app."
        elif p["type"] == "maintenance":
            c.execute("UPDATE maintenance_alerts SET spare_part_ordered='Approved - order placed' WHERE alert_id=?", (p["alert_id"],))
            msg = "Spare-part order approved and logged."
        elif p["type"] == "quote":
            q = c.execute("SELECT * FROM supplier_quotes WHERE quote_id=?", (p["quote_id"],)).fetchone()
            c.execute("UPDATE supplier_quotes SET status='Approved' WHERE quote_id=?", (q["quote_id"],))
            c.execute(
                "UPDATE maintenance_alerts SET spare_part_ordered=? WHERE vessel_id=? AND spare_part_ordered='Pending Approval'",
                (f"Ordered - {q['supplier']}", q["vessel_id"]),
            )
            c.execute(
                "UPDATE actions SET status='Resolved', decided_at=? WHERE vessel_id=? AND category='Maintenance' AND status='Pending'",
                (datetime.now().strftime("%Y-%m-%d %H:%M"), q["vessel_id"]),
            )
            total = (q["quantity"] or 0) * (q["unit_price_eur"] or 0)
            msg = (f"Purchase order drafted: {q['quantity']:g} {q['unit']} {q['item']} from {q['supplier']} for "
                   f"{q['port']} on {q['delivery_date']} - total EUR {total:,.0f}. Linked maintenance alert marked as ordered.")
        c.execute("UPDATE actions SET status='Approved', decided_at=? WHERE action_id=?", (datetime.now().strftime("%Y-%m-%d %H:%M"), action_id))
        return msg


def reject_action(action_id):
    with _db() as c:
        c.execute("UPDATE actions SET status='Rejected', decided_at=? WHERE action_id=? AND status='Pending'",
                  (datetime.now().strftime("%Y-%m-%d %H:%M"), action_id))


# --------------------------------------------------------------------------- writes from document extraction
def add_quote(rec):
    """Store an extracted supplier quote and queue it for approval. Returns quote_id."""
    with _db() as c:
        cur = c.execute(
            "INSERT INTO supplier_quotes (supplier,port,item,quantity,unit,unit_price_eur,delivery_date,vessel_id,status,source) VALUES (?,?,?,?,?,?,?,?,'Pending Approval','email')",
            (rec["supplier"], rec["port"], rec["item"], rec["quantity"], rec.get("unit") or "pcs", rec["unit_price_eur"], rec["delivery_date"], rec["vessel_id"]),
        )
        qid = cur.lastrowid
        total = (rec["quantity"] or 0) * (rec["unit_price_eur"] or 0)
        rationale = f"{rec['quantity']:g} x {rec['item']} at EUR {rec['unit_price_eur']:,.2f} = EUR {total:,.0f}, delivery to {rec['port']} on {rec['delivery_date']}."
        alert = c.execute("SELECT * FROM maintenance_alerts WHERE vessel_id=? AND spare_part_ordered='Pending Approval'", (rec["vessel_id"],)).fetchone()
        if alert:
            rationale += f" Covers open alert: {alert['equipment_name']} ({alert['health_status']})."
        create_action(c, rec["vessel_id"], "Supply", f"Approve quote: {rec['supplier']} - {rec['item']} ({rec['port']})", rationale, None,
                      {"type": "quote", "quote_id": qid})
        return qid


def add_maintenance_alert(rec):
    with _db() as c:
        cur = c.execute(
            "INSERT INTO maintenance_alerts (vessel_id,equipment_name,health_status,recommended_action,spare_part_ordered,source) VALUES (?,?,?,?,?,'document')",
            (rec["vessel_id"], rec["equipment"], rec["status"], rec["action"], "Pending Approval"),
        )
        create_action(c, rec["vessel_id"], "Maintenance", f"Review incident: {rec['equipment']} ({rec['vessel_id']})",
                      f"{rec['status']}. {rec['action']}.", None, {"type": "maintenance", "alert_id": cur.lastrowid})
        return cur.lastrowid


# --------------------------------------------------------------------------- KPIs
def fleet_kpis():
    ro = route_options()
    active = ro[ro.status == "Active"]
    pending = list_actions("Pending")
    return {
        "vessels": len(get_table_data("vessels")),
        "burn_t_day": round(float(active.burn_t_day.sum()), 1),
        "pending": len(pending),
        "pending_saving_eur": float(pending.est_saving_eur.fillna(0).sum()) if len(pending) else 0.0,
    }
