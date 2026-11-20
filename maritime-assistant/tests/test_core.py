"""Unit tests. Run:  python -m pytest -q   (pip install pytest; global-land-mask is optional)"""
import os
import tempfile
import time

import pandas as pd

os.environ["MARITIME_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["LLM_PROVIDER"] = "offline"

import pytest  # noqa: E402

import ai  # noqa: E402
import database as db  # noqa: E402
import feeds  # noqa: E402
import geo  # noqa: E402


@pytest.fixture(autouse=True)
def fresh():
    db.reset_demo()


def test_weather_bypass_stays_off_land_away_from_port_approach():
    gl = pytest.importorskip("global_land_mask")
    import numpy as np
    lane_id = "RTM-NYC-SOUTH"
    lane = geo.lanes()[lane_id]
    for p in np.linspace(0, lane["length_nm"] - 10, 600):
        lat, lon, _ = geo.position_at(lane_id, p)
        lon = (lon + 180) % 360 - 180
        assert not gl.globe.is_land(lat, lon), f"{lane_id} on land at {lat},{lon}"


def test_demo_seed_has_32_vessels_and_global_routes():
    import json
    from pathlib import Path

    seed = json.loads(Path("mock_data.json").read_text(encoding="utf-8"))
    assert len(seed["vessels"]) == 32
    assert len(seed["ports"]) >= 20
    assert {v["lane_id"] for v in seed["vessels"]} <= set(geo.lanes())
    assert {route["lane_id"] for route in seed["routes"]} <= set(geo.lanes())


def test_vessels_stay_on_their_lane_while_simulating():
    db.set_clock(speedup=5000, running=True)
    for k in range(1, 40):
        db.sync_positions(now=time.time() + k * 600)
    for v in db.get_vessels().itertuples():
        lat, lon, _ = geo.position_at(v.lane_id, v.progress_nm)
        assert abs(lat - v.lat) < 1e-3 and abs(lon - v.lon) < 1e-3


def test_route_saving_is_computed_not_hardcoded():
    s = db.route_saving("GR-003")
    assert s["fuel_saved_t"] > 0 and s["eur_saved"] == round(s["fuel_saved_t"] * db.FUEL_PRICE_EUR_PER_T, 0)


def test_route_optimizer_ranks_candidates_and_is_transparent():
    ranked = db.optimize_routes("GR-003")
    assert len(ranked) >= 3
    assert {"score", "vs_active_fuel_t", "vs_active_hours", "weather"} <= set(ranked.columns)
    assert ranked.iloc[0]["score"] >= ranked.iloc[-1]["score"]


def test_route_optimizer_action_is_queued_not_applied():
    ranked = db.optimize_routes("GR-003")
    best = ranked.iloc[0]
    before = db.get_vessels().set_index("vessel_id").loc["GR-003", "lane_id"]
    assert db.queue_route_action(
        "GR-003",
        segment_id=int(best["segment_id"]) if not pd.isna(best["segment_id"]) else None,
        lane_id=best["lane_id"] if pd.isna(best["segment_id"]) else None,
    ) in ("created", "exists")
    after = db.get_vessels().set_index("vessel_id").loc["GR-003", "lane_id"]
    assert after == before


def test_route_optimization_can_be_repeated_after_decision():
    pending = db.list_actions("Pending").query("category == 'Route' and vessel_id == 'GR-003'").iloc[0]
    db.reject_action(int(pending.action_id))

    ranked = db.optimize_routes("GR-003")
    candidate = ranked[ranked.status != "Active"].iloc[0]
    result = db.queue_route_action(
        "GR-003",
        segment_id=int(candidate["segment_id"]) if not pd.isna(candidate["segment_id"]) else None,
        lane_id=candidate["lane_id"] if pd.isna(candidate["segment_id"]) else None,
    )
    assert result == "created"


def test_rerun_compares_against_new_active_route():
    pending = db.list_actions("Pending").query("category == 'Route' and vessel_id == 'GR-003'").iloc[0]
    db.approve_action(int(pending.action_id))
    active_lane = db.get_vessels().set_index("vessel_id").loc["GR-003", "lane_id"]

    rerun = db.optimize_routes("GR-003")
    active = rerun[rerun.status == "Active"].iloc[0]
    assert active["lane_id"] == active_lane
    assert active["vs_active_fuel_t"] == 0
    assert active["vs_active_hours"] == 0


def test_current_route_is_not_queued_as_a_new_optimization():
    pending = db.list_actions("Pending").query("category == 'Route' and vessel_id == 'GR-003'").iloc[0]
    db.reject_action(int(pending.action_id))
    active = db.optimize_routes("GR-003")
    current = active[active.status == "Active"].iloc[0]
    assert db.queue_route_action("GR-003", segment_id=int(current["segment_id"])) == "below_threshold"


def test_custom_optimized_lane_survives_database_reinitialization():
    ranked = db.optimize_routes("GR-001")
    candidate = ranked[ranked.status == "Optimized candidate"].iloc[0]
    payload = db._route_action_payload(candidate)
    with db._db() as conn:
        db.create_action(conn, "GR-001", "Route", "Test optimized lane", "Test", None, payload)
        action_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

    db.approve_action(action_id)
    lane_id = candidate["lane_id"]
    assert lane_id in geo.lanes()
    geo.lanes().pop(lane_id)
    db.init_db()
    assert lane_id in geo.lanes()


def test_route_optimizer_is_available_for_any_vessel():
    for vessel in db.get_table_data("vessels").itertuples():
        ranked = db.optimize_routes(vessel.vessel_id)
        assert not ranked.empty
        assert "score" in ranked.columns


def test_approving_route_switches_lane():
    act = db.list_actions("Pending").query("category == 'Route' and vessel_id == 'GR-003'").iloc[0]
    db.approve_action(int(act.action_id))
    assert db.get_vessels().set_index("vessel_id").loc["GR-003", "lane_id"] == "RTM-NYC-SOUTH"


def test_quote_end_to_end_links_maintenance():
    text = open("sample_data/quote_email_turbocharger_gasket.txt", encoding="utf-8").read()
    rec = ai.extract_record(text, "quote")
    assert not rec["warnings"] and rec["record"]["unit_price_eur"] == 1850.0
    db.add_quote(rec["record"])
    qa = db.list_actions("Pending").query("category == 'Supply'").iloc[0]
    db.approve_action(int(qa.action_id))
    alerts = db.get_table_data("maintenance_alerts")
    assert alerts.iloc[0].spare_part_ordered.startswith("Ordered")


def test_worst_emissions_question_is_grounded():
    out = ai.answer_question("Which vessel has the worst fuel emissions right now?")
    assert out["focus"] == ["GR-003"] and any("GR-003" in f["fact"] for f in out["facts"])


def test_ais_parser():
    msg = {"MessageType": "PositionReport", "MetaData": {"MMSI": 237000000, "ShipName": "TEST ", "latitude": 37.9, "longitude": 23.6},
           "Message": {"PositionReport": {"Sog": 12.3}}}
    assert feeds.parse_position_report(msg)["sog"] == 12.3
    assert feeds.parse_position_report({"MessageType": "Other"}) is None


def test_speed_plan_respects_maintenance_cap_and_cube_law():
    p = db.speed_plan("GR-001")
    assert p["v_rec"] == 15.0 and "maintenance" in p["reason"]
    assert p["fuel_saved_t"] > 0 and abs(p["eur_saved"] - p["fuel_saved_t"] * db.FUEL_PRICE_EUR_PER_T) <= 0.05 * db.FUEL_PRICE_EUR_PER_T


def test_speed_plan_accounts_for_severe_wave_forecast():
    plan = db.speed_plan("GR-004", peak_wave_24h_m=4.5)
    assert plan["v_rec"] < plan["v_now"]
    assert "forecast severe seas" in plan["reason"]


def test_marine_forecast_summary_uses_peak_24_hour_waves():
    forecast = feeds._marine_forecast_summary({
        "current": {"wave_height": 1.2},
        "hourly": {
            "wave_height": [1.0, 3.2, 4.1, None],
            "wind_wave_height": [0.8, 2.4, 3.0, None],
            "swell_wave_height": [0.5, 1.2, 1.8, None],
        },
    })
    assert forecast["current_wave_m"] == 1.2
    assert forecast["peak_wave_24h_m"] == 4.1
    assert forecast["risk"] == "Severe"


def test_marine_weather_requests_normalize_dateline_longitudes(monkeypatch):
    class FakeResponse:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    requests = []

    def fake_get(_url, params, timeout):
        requests.append(params)
        if "hourly" in params:
            data = [{"current": {"wave_height": 1.0}, "hourly": {"wave_height": [1.0]}}] * 2
        else:
            data = [{"current": {"wave_height": 1.0}}] * 2
        return FakeResponse(data)

    monkeypatch.setattr(feeds.requests, "get", fake_get)
    points = {"east": (0.0, 180.5), "west": (0.0, -180.5)}

    feeds.fetch_marine_forecasts(points)
    assert requests[-1]["longitude"] == "-179.500,179.500"
    feeds.fetch_wave_heights(points)
    assert requests[-1]["longitude"] == "-179.500,179.500"


def test_speed_action_is_idempotent_and_keeps_position_continuous():
    before = db.get_vessels().set_index("vessel_id").loc["GR-001"]
    assert db.queue_speed_action("GR-001") == "created" and db.queue_speed_action("GR-001") == "exists"
    act = db.list_actions("Pending").query("category == 'Speed'").iloc[0]
    db.approve_action(int(act.action_id))
    after = db.get_vessels().set_index("vessel_id").loc["GR-001"]
    assert after.speed_knots == 15.0 and abs(after.lat - before.lat) + abs(after.lon - before.lon) < 0.01
    assert db.speed_plan("GR-001") is None  # no repeat recommendation


def test_injection_text_is_flagged_not_obeyed():
    text = open("tests/eval_docs/11_prompt_injection.txt", encoding="utf-8").read()
    out = ai.extract_record(text, "quote")
    assert out["record"]["unit_price_eur"] == 1850.0
    assert any("instruction-like" in w for w in out["warnings"])


def test_extraction_accuracy_regression():
    from tests import eval_extraction
    c, t, _, gok, gt = eval_extraction.run(verbose=False)
    assert c / t >= 0.95 and gok == gt


def test_qa_retrieval_accuracy_regression():
    from tests import eval_qa
    ok, n = eval_qa.run(verbose=False)
    assert ok == n
