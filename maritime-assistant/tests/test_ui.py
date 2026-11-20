"""Headless UI tests with Streamlit's AppTest: navigation persistence, approvals and the email-to-approval flow.
Run:  python -m pytest -q tests/test_ui.py
"""
import os
import tempfile

os.environ["MARITIME_DB"] = os.path.join(tempfile.mkdtemp(), "ui.db")
os.environ["LLM_PROVIDER"] = "offline"

import pytest  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import database as db  # noqa: E402


@pytest.fixture()
def app():
    db.reset_demo()
    return AppTest.from_file("app.py", default_timeout=60).run()


def go(at, page):
    at.radio(key="page").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]


def buttons(at, label):
    return [b for b in at.button if b.label == label]


def test_page_does_not_reset_after_approve_or_reject(app):
    go(app, "Approvals")
    buttons(app, "Approve")[0].click().run()
    assert app.radio(key="page").value == "Approvals" and not app.exception
    buttons(app, "Reject")[0].click().run()
    assert app.radio(key="page").value == "Approvals" and not app.exception


def test_ask_page_actions_disappear_once_decided(app):
    go(app, "Ask the assistant")
    buttons(app, "Ask")[0].click().run()
    n = len(buttons(app, "Approve"))
    assert n >= 1
    buttons(app, "Approve")[0].click().run()
    assert len(buttons(app, "Approve")) == n - 1
    assert app.radio(key="page").value == "Ask the assistant"
    while buttons(app, "Reject"):
        buttons(app, "Reject")[0].click().run()
    assert not buttons(app, "Approve") and db.list_actions("Pending").query("vessel_id == 'GR-003'").empty


def test_email_to_approved_order_end_to_end(app):
    go(app, "Inbox")
    [s for s in app.selectbox if s.label == "Load a sample"][0].select("quote_email_turbocharger_gasket.txt").run()
    buttons(app, "Extract fields")[0].click().run()
    assert not app.warning and not app.exception
    buttons(app, "Save and send for approval")[0].click().run()
    assert len(db.list_actions("Pending").query("category == 'Supply'")) == 1
    go(app, "Approvals")
    titles = list(db.list_actions("Pending").title)
    buttons(app, "Approve")[titles.index(next(t for t in titles if t.startswith("Approve quote")))].click().run()
    assert db.get_table_data("maintenance_alerts").iloc[0].spare_part_ordered.startswith("Ordered")
    assert app.radio(key="page").value == "Approvals"


def test_speed_advisor_button_queues_an_action(app):
    buttons(app, "Send to approvals")[0].click().run()
    assert len(db.list_actions("Pending").query("category == 'Speed'")) == 1 and not app.exception


def test_route_optimizer_can_be_re_run_for_any_fleet_vessel(app):
    optimizer = next(s for s in app.selectbox if s.label == "Vessel to optimize")
    assert len(optimizer.options) == 32
    buttons(app, "Re-optimize against current active route")[0].click().run()
    assert not app.exception
    assert any("Last run:" in caption.value for caption in app.caption)
