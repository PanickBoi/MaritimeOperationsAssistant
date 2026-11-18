import email
import json
from pathlib import Path

import pandas as pd
import pymupdf
import streamlit as st
import streamlit.components.v1 as components

import ai
import database as db
import feeds
import geo

st.set_page_config(page_title="Fleet Operations Assistant · Greece", page_icon="⚓", layout="wide")
db.init_db()

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1500px;}
      h1 {font-size: 1.7rem !important; letter-spacing: -0.01em;}
      [data-testid="stMetricValue"] {font-size: 1.5rem;}
      .stTabs [data-baseweb="tab"] {font-size: 1rem; padding: 0.4rem 1rem;}
      .pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.8rem; background:rgba(128,128,128,0.22); color:inherit;}
    </style>
    """,
    unsafe_allow_html=True,
)

RISK_COLOR = {"A": "#2e9e6b", "B": "#2e9e6b", "C": "#e0a100", "D": "#d6453d", "E": "#d6453d"}
SAMPLES = {p.name: p for p in sorted(Path("sample_data").glob("*.txt"))}


# ------------------------------------------------------------------ cached external feeds
@st.cache_resource
def get_ais_feed():
    key = feeds.ais_key()
    return feeds.AISFeed(key) if key else None


@st.cache_data(ttl=600, show_spinner=False)
def get_waves(points_json):
    import json
    return feeds.fetch_wave_heights({k: tuple(v) for k, v in json.loads(points_json).items()})


def current_waves():
    import json
    v = db.get_vessels()
    return get_waves(json.dumps({r.vessel_id: [round(r.lat, 1), round(r.lon, 1)] for r in v.itertuples()}))


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Fleet Operations")
live_mode = st.sidebar.toggle("Live simulation", value=True, help="Moves the fleet along its sea lanes every 5 seconds.")
speedup = st.sidebar.select_slider("Simulation speed", options=[1, 30, 60, 120, 300], value=120, format_func=lambda x: f"{x}× real time")
show_ais = st.sidebar.toggle("Show real AIS traffic", value=bool(feeds.ais_key()), disabled=not feeds.ais_key(),
                             help="Needs AISSTREAM_API_KEY (free at aisstream.io). See README.")

refresh_ais = st.sidebar.button("Refresh AIS traffic") if show_ais else False

st.sidebar.divider()
st.sidebar.caption("Data sources")
st.sidebar.markdown(
    f"**AI engine:** {ai.provider_label()}  \n"
    f"**Fleet:** synthetic demo fleet  \n"
    f"**Sea state:** Open-Meteo Marine (live)  \n"
    f"**AIS traffic:** {'AISStream (live)' if feeds.ais_key() else 'off – no API key'}"
)
if ai.provider() == "offline":
    st.sidebar.info("No LLM configured. Everything works with rule-based extraction and answers. Add `OPENAI_API_KEY` for full natural language.")
st.sidebar.divider()
if st.sidebar.button("Reset demo data", help="Restores the starting fleet, quotes and approval queue."):
    db.reset_demo()
    for k in ("extracted", "answer", "flash"):
        st.session_state.pop(k, None)
    st.rerun()

# ------------------------------------------------------------------ header + KPIs
st.title("Greek Fleet Operations Assistant")
st.caption("Routes, fuel, maintenance and supplier quotes in one place. The assistant recommends, you approve.")

k = db.fleet_kpis()
c1, c2, c3, c4 = st.columns(4)
with c1.container(border=True):
    st.metric("Vessels at sea", k["vessels"])
with c2.container(border=True):
    st.metric("Fleet fuel burn", f"{k['burn_t_day']} t/day")
with c3.container(border=True):
    st.metric("Waiting for your approval", k["pending"])
with c4.container(border=True):
    st.metric("Savings in the queue", f"€{k['pending_saving_eur']:,.0f}", help="Per voyage, from pending route changes.")

if st.session_state.get("flash"):
    st.success(st.session_state.pop("flash"))


# ------------------------------------------------------------------ helpers
MAP_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.css"/>
<style>
 html,body,#map{height:100%;margin:0;font-family:system-ui,-apple-system,Segoe UI,sans-serif}
 .lbl{background:rgba(255,255,255,.85);border:0;box-shadow:none;font-weight:600;font-size:12px;color:#10263a;padding:1px 5px}
 .port{background:transparent;border:0;box-shadow:none;font-size:11px;color:#10263a;font-weight:500}
 .legend{background:rgba(255,255,255,.92);padding:6px 10px;border-radius:6px;font-size:12px;line-height:1.5;color:#10263a}
 .sw{display:inline-block;width:18px;height:4px;margin-right:6px;vertical-align:middle}
 .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:middle}
</style></head><body><div id="map"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.js"></script>
<script>
const D = __DATA__;
const KEY = "fleet-map-view";
let saved = null;
try { saved = JSON.parse(sessionStorage.getItem(KEY)); } catch (e) {}
const map = L.map("map", {scrollWheelZoom: true}).setView(saved ? saved.c : [38.0, 23.9], saved ? saved.z : 6);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {maxZoom: 12, attribution: "&copy; OpenStreetMap contributors"}).addTo(map);
map.on("moveend", () => { try { sessionStorage.setItem(KEY, JSON.stringify({c: [map.getCenter().lat, map.getCenter().lng], z: map.getZoom()})); } catch (e) {} });

for (const [id, l] of Object.entries(D.lanes)) {
  if (!l.kind) continue;
  L.polyline(l.path, {color: l.kind === "recommended" ? "#2e9e6b" : "#0b6e8a", weight: 4, opacity: 0.85})
    .bindTooltip(l.name + (l.kind === "recommended" ? " (recommended)" : ""), {sticky: true}).addTo(map);
}
for (const p of D.ports) {
  L.circleMarker([p.lat, p.lon], {radius: 4, color: "#10263a", fillColor: "#10263a", fillOpacity: 1, weight: 1})
    .bindTooltip(p.name, {permanent: true, direction: "bottom", className: "port", offset: [0, 4]}).addTo(map);
}
for (const a of D.ais) {
  L.circleMarker([a.lat, a.lon], {radius: 3, color: "#7a8a99", fillOpacity: 0.8, weight: 1}).bindTooltip(a.name + " · " + a.sog.toFixed(1) + " kn").addTo(map);
}

function laneAt(lane, d) {
  const l = D.lanes[lane], c = l.cum;
  let i = 0; while (i < c.length - 2 && c[i + 1] < d) i++;
  const t = (d - c[i]) / ((c[i + 1] - c[i]) || 1e-9);
  return [l.path[i][0] + (l.path[i + 1][0] - l.path[i][0]) * t, l.path[i][1] + (l.path[i + 1][1] - l.path[i][1]) * t];
}
function simNow() {
  const k = D.clock;
  return k.running ? k.sim0 + (Date.now() / 1000 - k.t0) * k.speedup : k.sim0;
}
const markers = D.vessels.map(v => {
  const m = L.circleMarker([0, 0], {radius: 9, color: "#ffffff", weight: 2, fillColor: v.color, fillOpacity: 1})
    .bindTooltip(v.name, {permanent: true, direction: "right", offset: [10, 0], className: "lbl"}).bindPopup("").addTo(map);
  return {v, m};
});
function update() {
  const sim = simNow();
  for (const {v, m} of markers) {
    const L2 = D.lanes[v.lane].cum[D.lanes[v.lane].cum.length - 1];
    const s = v.s0 + v.speed * sim / 3600, mod = ((s % (2 * L2)) + 2 * L2) % (2 * L2);
    const dir = mod <= L2 ? 1 : -1, prog = dir > 0 ? mod : 2 * L2 - mod;
    m.setLatLng(laneAt(v.lane, prog));
    const lane = D.lanes[v.lane], to = dir > 0 ? lane.destination : lane.origin, from = dir > 0 ? lane.origin : lane.destination;
    const rem = dir > 0 ? L2 - prog : prog;
    m.setPopupContent("<b>" + v.name + "</b> (" + v.id + ")<br>" + from + " → " + to + "<br>" + v.speed.toFixed(1) + " kn · ETA " + (rem / v.speed).toFixed(1) + " h");
  }
}
update(); setInterval(update, 250);

const lg = L.control({position: "bottomleft"});
lg.onAdd = () => { const d = L.DomUtil.create("div", "legend");
  d.innerHTML = '<span class="sw" style="background:#0b6e8a"></span>Current route<br><span class="sw" style="background:#2e9e6b"></span>Recommended alternative<br>' +
   '<span class="dot" style="background:#2e9e6b"></span>A/B <span class="dot" style="background:#e0a100"></span>C <span class="dot" style="background:#d6453d"></span>D/E (CII)';
  return d; };
lg.addTo(map);
</script></body></html>"""


def build_map_html(vessels, routes, ais):
    """Self-contained map. Its HTML only changes on a re-route, a speed/pause change or an AIS refresh,
    so the browser keeps the user's pan and zoom. Ship motion is animated client-side."""
    kinds = {}
    for r in routes.itertuples():
        if r.status == "Active":
            kinds[r.lane_id] = "active"
        elif r.status.startswith("Recommended"):
            kinds.setdefault(r.lane_id, "recommended")
    cii = routes[routes.status == "Active"].set_index("vessel_id").cii.str[0].to_dict()
    needed = set(kinds) | set(vessels.lane_id)
    p = db.get_table_data("ports")
    data = {
        "clock": db.get_clock(),
        "ports": [{"name": r.name, "lat": r.lat, "lon": r.lon} for r in p.itertuples()],
        "lanes": {
            lid: {"path": [[round(a, 4), round(b, 4)] for a, b in lane["path"]], "cum": [round(x, 3) for x in lane["cum"]],
                  "origin": lane["origin"], "destination": lane["destination"], "name": lane["name"], "kind": kinds.get(lid)}
            for lid, lane in geo.lanes().items() if lid in needed
        },
        "vessels": [{"id": v.vessel_id, "name": v["name"], "lane": v.lane_id, "s0": round(float(v.s0), 4), "speed": float(v.speed_knots),
                     "color": RISK_COLOR.get(cii.get(v.vessel_id), "#0b6e8a")} for _, v in vessels.iterrows()],
        "ais": ais,
    }
    return MAP_TEMPLATE.replace("__DATA__", json.dumps(data, sort_keys=True))


def action_card(a, key_prefix):
    with st.container(border=True):
        top, btns = st.columns([4, 1.3])
        top.markdown(f"**{a.title}**  \n<span class='pill'>{a.category}</span> <span class='pill'>{a.vessel_id}</span>", unsafe_allow_html=True)
        top.write(a.rationale)
        if pd.notna(a.est_saving_eur):
            top.caption(f"Estimated saving: €{a.est_saving_eur:,.0f} per voyage")
        if btns.button("Approve", key=f"{key_prefix}_ok_{a.action_id}", type="primary", use_container_width=True):
            st.session_state["flash"] = db.approve_action(int(a.action_id))
            st.rerun()
        if btns.button("Reject", key=f"{key_prefix}_no_{a.action_id}", use_container_width=True):
            db.reject_action(int(a.action_id))
            st.rerun()


def read_upload(f):
    name = f.name.lower()
    data = f.read()
    if name.endswith(".pdf"):
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return "\n".join(p.get_text() for p in doc)
    if name.endswith(".eml"):
        msg = email.message_from_bytes(data)
        body = msg.get_body(preferencelist=("plain", "html"))
        head = f"From: {msg['From']}\nSubject: {msg['Subject']}\nDate: {msg['Date']}\n\n"
        return head + (body.get_content() if body else "")
    return data.decode("utf-8", errors="replace")


tab_fleet, tab_ask, tab_inbox, tab_approve, tab_data = st.tabs(
    ["Fleet", "Ask the assistant", "Inbox", f"Approvals ({k['pending']})", "Data"]
)

# ------------------------------------------------------------------ FLEET
with tab_fleet:
    db.set_clock(speedup=speedup, running=live_mode)
    vessels0, routes0 = db.get_vessels(), db.route_options()
    ais = []
    if show_ais and get_ais_feed():
        if refresh_ais or "ais_snap" not in st.session_state:
            st.session_state["ais_snap"] = [{"name": a["name"], "lat": round(a["lat"], 3), "lon": round(a["lon"], 3), "sog": a["sog"]}
                                            for a in get_ais_feed().snapshot()]
        ais = st.session_state["ais_snap"]

    left, right = st.columns([2.1, 1.2])
    with left:
        components.html(build_map_html(vessels0, routes0, ais), height=540)
        st.caption("Vessels move only along validated sea lanes. The map is not redrawn by the refresh, so your pan and zoom stay put.")
    with right:
        @st.fragment(run_every=5 if live_mode else None)
        def status_table():
            vessels = db.get_vessels()
            waves = current_waves()
            st.subheader("Fleet status")
            t = vessels.assign(waves=vessels.vessel_id.map(waves))[["name", "voyage", "speed_knots", "progress_pct", "eta_h", "waves"]]
            st.dataframe(
                t, hide_index=True, use_container_width=True,
                column_config={
                    "name": "Vessel", "voyage": "Voyage",
                    "speed_knots": st.column_config.NumberColumn("Speed", format="%.1f kn"),
                    "progress_pct": st.column_config.ProgressColumn("Progress", format="%d%%", min_value=0, max_value=100),
                    "eta_h": st.column_config.NumberColumn("ETA", format="%.1f h"),
                    "waves": st.column_config.NumberColumn("Waves", format="%.1f m", help="Live, Open-Meteo Marine API"),
                },
            )

        status_table()
        if show_ais:
            feed = get_ais_feed()
            st.caption(f"AIS snapshot: {len(ais)} real vessels. Use 'Refresh AIS traffic' in the sidebar to update." if ais
                       else "No AIS data yet. Wait a minute, then press 'Refresh AIS traffic'." + (f" ({feed.error})" if feed and feed.error else ""))

    st.subheader("Route options")
    ro = db.route_options()
    st.dataframe(
        ro[ro.status != "Superseded"][["vessel", "route", "status", "cii", "distance_nm", "hours", "burn_t_day", "voyage_fuel_t", "voyage_co2_t", "voyage_cost_eur", "weather"]],
        hide_index=True, use_container_width=True,
        column_config={
            "vessel": "Vessel", "route": "Route", "status": "Status", "cii": "CII rating",
            "distance_nm": st.column_config.NumberColumn("Distance", format="%d nm"),
            "hours": st.column_config.NumberColumn("Duration", format="%.1f h"),
            "burn_t_day": st.column_config.NumberColumn("Burn", format="%.1f t/day"),
            "voyage_fuel_t": st.column_config.NumberColumn("Voyage fuel", format="%.1f t"),
            "voyage_co2_t": st.column_config.NumberColumn("Voyage CO₂", format="%.1f t"),
            "voyage_cost_eur": st.column_config.NumberColumn("Fuel cost", format="€%d"),
            "weather": "Forecast",
        },
    )
    s = db.route_saving("GR-001")
    if s:
        with st.container(border=True):
            st.markdown("**Business value of the recommended re-route (GR-001)**")
            voyages = st.number_input("Assumption: voyages per year on this route", 20, 600, 150, step=10)
            a, b, c = st.columns(3)
            a.metric("Fuel saved per voyage", f"{s['fuel_saved_t']} t", f"-{int(s['fuel_saved_pct'])}%", delta_color="inverse")
            b.metric("CO₂ avoided per voyage", f"{s['co2_saved_t']} t")
            c.metric("Saved per year", f"€{s['eur_saved'] * voyages:,.0f}", f"{s['co2_saved_t'] * voyages:,.0f} t CO₂")
            st.caption(f"Fuel at €{db.FUEL_PRICE_EUR_PER_T:.0f}/t and {db.CO2_T_PER_T_FUEL} t CO₂ per t of VLSFO. Demo assumptions, change them in database.py.")

# ------------------------------------------------------------------ ASK
with tab_ask:
    st.subheader("Ask in plain language")
    st.caption("Every answer shows the database facts it is built from. Nothing is executed until you approve it.")
    examples = [
        "Which vessel has the worst fuel emissions right now, what route should it take instead, and are there any maintenance warnings for it?",
        "Where should GR-001 refuel, and what are the cheapest bunker quotes?",
        "Which vessels will arrive first, and are any ports congested?",
        "What is the status of the turbocharger on Atalanta Spirit and is a spare part on order?",
    ]
    choice = st.selectbox("Try an example", examples)
    question = st.text_input("Your question", value=choice, key=f"q_{examples.index(choice)}")
    if st.button("Ask", type="primary"):
        with st.spinner("Collecting facts and drafting an answer…"):
            st.session_state["answer"] = ai.answer_question(question, current_waves())
    res = st.session_state.get("answer")
    if res:
        st.markdown("#### Answer")
        st.markdown(res["answer"])
        if res.get("recommendation"):
            st.info(f"**Recommendation:** {res['recommendation']}")
        if res.get("error"):
            st.warning(res["error"])
        st.caption(f"Answered by: {res['provider']}")
        with st.expander("Facts behind this answer", expanded=True):
            st.dataframe(pd.DataFrame(res["facts"]), hide_index=True, use_container_width=True,
                         column_config={"id": "ID", "source": "Table", "fact": st.column_config.TextColumn("Fact", width="large")})
        rel = res["related_actions"]
        if len(rel):
            st.markdown("#### Actions you can approve now")
            for a in rel.head(3).itertuples():
                action_card(a, "ask")

# ------------------------------------------------------------------ INBOX
with tab_inbox:
    st.subheader("Turn emails and reports into records")
    st.caption("Drop in a supplier quote or an incident report. The assistant extracts the fields, you check them, then save.")
    doc_type = st.radio("Document type", ["quote", "incident"], horizontal=True,
                        format_func=lambda x: "Supplier quote" if x == "quote" else "Incident / maintenance report")
    src1, src2 = st.columns(2)
    sample = src1.selectbox("Load a sample", ["—"] + list(SAMPLES))
    upload = src2.file_uploader("…or upload a file", type=["pdf", "txt", "eml"])
    default_text = ""
    if upload is not None:
        default_text = read_upload(upload)
    elif sample != "—":
        default_text = SAMPLES[sample].read_text(encoding="utf-8")
    text = st.text_area("Document text", value=default_text, height=200, key=f"doc_{sample}_{getattr(upload, 'name', '')}",
                        placeholder="Paste an email or report here.")
    if st.button("Extract fields", type="primary", disabled=not text.strip()):
        with st.spinner("Extracting…"):
            st.session_state["extracted"] = {**ai.extract_record(text, doc_type), "doc_type": doc_type}
    ex = st.session_state.get("extracted")
    if ex and ex["doc_type"] == doc_type:
        st.markdown("#### Review extracted record")
        st.caption(f"Extracted by: {ex['method']}")
        for w in ex["warnings"]:
            st.warning(w)
        edited = st.data_editor(pd.DataFrame([ex["record"]]), hide_index=True, use_container_width=True, key="review_editor")
        rec = edited.iloc[0].where(edited.iloc[0].notna(), None).to_dict()
        if st.button("Save and send for approval", type="primary"):
            missing = ai.missing_required(rec)
            if missing:
                st.error(f"Fill in: {', '.join(missing)}")
            else:
                rec["vessel_id"] = str(rec["vessel_id"]).strip().upper()
                if rec["vessel_id"] not in set(db.get_table_data("vessels").vessel_id):
                    st.error(f"{rec['vessel_id']} is not a vessel in the fleet.")
                else:
                    if doc_type == "quote":
                        rec = {**rec, "quantity": float(rec["quantity"]), "unit_price_eur": float(rec["unit_price_eur"])}
                        db.add_quote(rec)
                    else:
                        db.add_maintenance_alert(rec)
                    st.session_state.pop("extracted", None)
                    st.session_state["flash"] = "Saved. The record is in the database and a new action is waiting in the Approvals tab."
                    st.rerun()

# ------------------------------------------------------------------ APPROVALS
with tab_approve:
    pending = db.list_actions("Pending")
    st.subheader("Waiting for your decision")
    if pending.empty:
        st.success("Nothing to approve. Extract a supplier email in the Inbox tab to create a new action.")
    for a in pending.itertuples():
        action_card(a, "q")
    done = db.list_actions()
    done = done[done.status != "Pending"]
    if len(done):
        st.subheader("History")
        st.dataframe(done[["action_id", "vessel_id", "category", "title", "status", "decided_at"]], hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ DATA
with tab_data:
    st.subheader("Data model")
    st.caption("The live SQLite tables the assistant works from.")
    names = ["vessels", "route_segments", "maintenance_alerts", "supplier_quotes", "ports", "actions"]
    for tab, name in zip(st.tabs(names), names):
        with tab:
            st.dataframe(db.get_table_data(name), hide_index=True, use_container_width=True)
