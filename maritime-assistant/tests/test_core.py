"""Unit tests. Run:  python -m pytest -q   (pip install pytest; global-land-mask is optional)"""
import os
import tempfile
import time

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


def test_lanes_never_cross_land():
    gl = pytest.importorskip("global_land_mask")
    import numpy as np
    for lane_id, lane in geo.lanes().items():
        for p in np.linspace(0, lane["length_nm"], 600):
            lat, lon, _ = geo.position_at(lane_id, p)
            assert not gl.globe.is_land(lat, lon), f"{lane_id} on land at {lat},{lon}"


def test_vessels_stay_on_their_lane_while_simulating():
    db.set_clock(speedup=5000, running=True)
    for k in range(1, 40):
        db.sync_positions(now=time.time() + k * 600)
    for v in db.get_vessels().itertuples():
        lat, lon, _ = geo.position_at(v.lane_id, v.progress_nm)
        assert abs(lat - v.lat) < 1e-3 and abs(lon - v.lon) < 1e-3


def test_route_saving_is_computed_not_hardcoded():
    s = db.route_saving("GR-001")
    assert s["fuel_saved_t"] > 0 and s["eur_saved"] == round(s["fuel_saved_t"] * db.FUEL_PRICE_EUR_PER_T, 0)


def test_approving_route_switches_lane():
    act = db.list_actions("Pending").query("category == 'Route'").iloc[0]
    db.approve_action(int(act.action_id))
    assert db.get_vessels().set_index("vessel_id").loc["GR-001", "lane_id"] == "PIR-HER-LEE"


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
    assert out["focus"] == ["GR-001"] and any("GR-001" in f["fact"] for f in out["facts"])


def test_ais_parser():
    msg = {"MessageType": "PositionReport", "MetaData": {"MMSI": 237000000, "ShipName": "TEST ", "latitude": 37.9, "longitude": 23.6},
           "Message": {"PositionReport": {"Sog": 12.3}}}
    assert feeds.parse_position_report(msg)["sog"] == 12.3
    assert feeds.parse_position_report({"MessageType": "Other"}) is None
