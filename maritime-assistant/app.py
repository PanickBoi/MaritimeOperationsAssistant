import email
import json
import os
import time
from pathlib import Path

import pandas as pd
import pymupdf
import streamlit as st
import streamlit.components.v1 as components

import ai
import database as db
import feeds
import geo

st.set_page_config(page_title="Global Fleet Operations Assistant", page_icon="⚓", layout="wide")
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


@st.cache_data(ttl=600, show_spinner=False)
def get_marine_forecasts(points_json):
    import json
    return feeds.fetch_marine_forecasts({k: tuple(v) for k, v in json.loads(points_json).items()})


def current_waves():
    import json
    v = db.get_vessels()
    return get_waves(json.dumps({r.vessel_id: [round(r.lat, 1), round(r.lon, 1)] for r in v.itertuples()}))


def current_marine_forecasts():
    cached = st.session_state.get("marine_forecast_cache")
    if cached and time.time() - cached["fetched_at"] < 600:
        return cached["forecasts"]
    v = db.get_vessels()
    forecasts = get_marine_forecasts(json.dumps({r.vessel_id: [round(r.lat, 1), round(r.lon, 1)] for r in v.itertuples()}))
    st.session_state["marine_forecast_cache"] = {"fetched_at": time.time(), "forecasts": forecasts}
    return forecasts


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Fleet Operations")
live_mode = st.sidebar.toggle("Live simulation", value=True, help="Moves the fleet along its sea lanes every 5 seconds.")
speedup = st.sidebar.select_slider("Simulation speed", options=[1,2,5,10, 30, 60, 120, 300,600,1200,2400,3600   ], value=120, format_func=lambda x: f"{x}× real time")
show_ais = st.sidebar.toggle("Show real AIS traffic", value=bool(feeds.ais_key()), disabled=not feeds.ais_key(),
                             help="Needs AISSTREAM_API_KEY (free at aisstream.io). See README.")

refresh_ais = st.sidebar.button("Refresh AIS traffic") if show_ais else False
if st.sidebar.button("Refresh marine forecasts"):
    st.session_state.pop("marine_forecast_cache", None)
    get_marine_forecasts.clear()
    current_marine_forecasts()

st.sidebar.divider()
st.sidebar.caption("Data sources")
st.sidebar.markdown(
    f"**AI engine:** {ai.provider_label()}  \n"
    f"**Fleet:** 32 synthetic vessels · global routes  \n"
    f"**Sea state:** Open-Meteo Marine · 24 h forecast  \n"
    f"**AIS traffic:** {'AISStream (live)' if feeds.ais_key() else 'off – no API key'}"
)
if os.getenv("LLM_PROVIDER", "auto").lower() in ("auto", "ollama") and not os.getenv("OPENAI_API_KEY"):
    ok, models, err = ai.ollama_status(force=st.sidebar.button("Check Ollama connection"))
    if ok:
        st.sidebar.success(f"Ollama connected. Models: {', '.join(models) or 'none installed'}")
    else:
        st.sidebar.warning(f"Ollama not reachable at {ai._ollama_url()}\n\n{err}")
if ai.provider() == "offline":
    st.sidebar.info("No LLM configured. Everything works with rule-based extraction and answers. Add `OPENAI_API_KEY` for full natural language.")
st.sidebar.divider()
if st.sidebar.button("Reset demo data", help="Restores the starting fleet, quotes and approval queue."):
    db.reset_demo()
    for k in ("extracted", "answer", "flash", "marine_forecast_cache"):
        st.session_state.pop(k, None)
    st.rerun()

# ------------------------------------------------------------------ header + KPIs
st.title("Global Maritime Operations Assistant")
st.caption("A 32-vessel fleet across global sea lanes. Optimize routes, fuel, weather and maintenance—with human approval.")

k = db.fleet_kpis()
c1, c2, c3, c4 = st.columns(4)
with c1.container(border=True):
    st.metric("Vessels at sea", k["vessels"])
with c2.container(border=True):
    st.metric("Fleet fuel burn", f"{k['burn_t_day']} t/day")
with c3.container(border=True):
    st.metric("Waiting for your approval", k["pending"])
with c4.container(border=True):
    st.metric("Savings in the queue", f"€{k['pending_saving_eur']:,.0f}", help="Estimated fuel savings from the actions waiting for approval.")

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
const KEY = "fleet-map-view-v2";
let saved = null;
try { saved = JSON.parse(sessionStorage.getItem(KEY)); } catch (e) {}
const map = L.map("map", {scrollWheelZoom: true}).setView(saved ? saved.c : [18, 0], saved ? saved.z : 2);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {maxZoom: 12, attribution: "&copy; OpenStreetMap contributors"}).addTo(map);
map.on("moveend", () => { try { sessionStorage.setItem(KEY, JSON.stringify({c: [map.getCenter().lat, map.getCenter().lng], z: map.getZoom()})); } catch (e) {} });

function wrapLon(lon) { return ((lon + 180) % 360 + 360) % 360 - 180; }
function splitAtDateLine(path) {
  if (!path.length) return [];
  const parts = [[[path[0][0], wrapLon(path[0][1])]]];
  for (let i = 1; i < path.length; i++) {
    const [lat1, lon1] = path[i - 1], [lat2, lon2] = path[i];
    const west1 = wrapLon(lon1), west2 = wrapLon(lon2);
    if (Math.abs(west2 - west1) > 180) {
      const zone = Math.floor((lon1 + 180) / 360);
      const boundary = lon2 > lon1 ? zone * 360 + 180 : zone * 360 - 180;
      const t = (boundary - lon1) / (lon2 - lon1);
      const lat = lat1 + (lat2 - lat1) * t;
      const edge = lon2 > lon1 ? 180 : -180;
      parts[parts.length - 1].push([lat, edge]);
      parts.push([[lat, -edge], [lat2, west2]]);
    } else {
      parts[parts.length - 1].push([lat2, west2]);
    }
  }
  return parts;
}
for (const [id, l] of Object.entries(D.lanes)) {
  const color = l.kind === "recommended" ? "#2e9e6b" : l.kind === "active" ? "#0b6e8a" : "#8093a3";
  const isRoute = l.kind === "active" || l.kind === "recommended";
  for (const path of splitAtDateLine(l.path)) {
    L.polyline(path, {color, weight: isRoute ? 4 : 2, opacity: isRoute ? 0.85 : 0.5})
      .bindTooltip(l.name + (l.kind === "recommended" ? " (recommended)" : ""), {sticky: true}).addTo(map);
  }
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
    const pos = laneAt(v.lane, prog);
    m.setLatLng([pos[0], wrapLon(pos[1])]);
    const lane = D.lanes[v.lane], to = dir > 0 ? lane.destination : lane.origin, from = dir > 0 ? lane.origin : lane.destination;
    const rem = dir > 0 ? L2 - prog : prog;
    m.setPopupContent("<b>" + v.name + "</b> (" + v.id + ")<br>" + from + " → " + to + "<br>" + v.speed.toFixed(1) + " kn · ETA " + (rem / v.speed).toFixed(1) + " h");
  }
}
update(); setInterval(update, 250);

const lg = L.control({position: "bottomleft"});
lg.onAdd = () => { const d = L.DomUtil.create("div", "legend");
  d.innerHTML = '<span class="sw" style="background:#0b6e8a"></span>Current route<br><span class="sw" style="background:#2e9e6b"></span>Recommended alternative<br>' +
   '<span class="sw" style="background:#8093a3"></span>Other sea lane<br>' +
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
    p = db.get_table_data("ports")
    data = {
        "clock": db.get_clock(),
        "ports": [{"name": r.name, "lat": r.lat, "lon": r.lon} for r in p.itertuples()],
        "lanes": {
            lid: {"path": [[round(a, 4), round(b, 4)] for a, b in lane["path"]], "cum": [round(x, 3) for x in lane["cum"]],
                  "origin": lane["origin"], "destination": lane["destination"], "name": lane["name"], "kind": kinds.get(lid, "network")}
            for lid, lane in geo.lanes().items()
        },
        "vessels": [{"id": v.vessel_id, "name": v["name"], "lane": v.lane_id, "s0": round(float(v.s0), 4), "speed": float(v.speed_knots),
                     "color": RISK_COLOR.get(cii.get(v.vessel_id), "#0b6e8a")} for _, v in vessels.iterrows()],
        "ais": ais,
    }
    return MAP_TEMPLATE.replace("__DATA__", json.dumps(data, sort_keys=True))


def _approve(action_id):
    st.session_state["flash"] = db.approve_action(int(action_id))


def _reject(action_id):
    db.reject_action(int(action_id))
    st.session_state["flash"] = "Action rejected."


def _queue_speed(vessel_id):
    forecast_wave = current_marine_forecasts().get(vessel_id, {}).get("peak_wave_24h_m")
    res = db.queue_speed_action(vessel_id, peak_wave_24h_m=forecast_wave)
    st.session_state["flash"] = ("Speed change sent to the Approvals page." if res == "created"
                                 else "A speed change for this vessel is already waiting in Approvals.")


def _queue_route(vessel_id, segment_id=None, lane_id=None):
    res = db.queue_route_action(
        vessel_id,
        segment_id=int(segment_id) if segment_id is not None else None,
        lane_id=lane_id,
    )
    st.session_state["flash"] = (
        "Optimized route sent to the Approvals page." if res == "created"
        else "No new route was selected." if res == "none"
        else "The improvement does not meet the minimum of 5% fuel savings or €10,000 estimated savings."
        if res == "below_threshold"
        else "A route change for this vessel is already waiting in Approvals."
    )


def action_card(a, key_prefix):
    """Callbacks run before the page is drawn, so the card disappears in the same pass, with no st.rerun needed."""
    with st.container(border=True):
        top, btns = st.columns([4, 1.3])
        top.markdown(f"**{a.title}**  \n<span class='pill'>{a.category}</span> <span class='pill'>{a.vessel_id}</span>", unsafe_allow_html=True)
        top.write(a.rationale)
        if pd.notna(a.est_saving_eur):
            top.caption(f"Estimated fuel saving: €{a.est_saving_eur:,.0f}")
        btns.button("Approve", key=f"{key_prefix}_ok_{a.action_id}", type="primary", use_container_width=True,
                    on_click=_approve, args=(a.action_id,))
        btns.button("Reject", key=f"{key_prefix}_no_{a.action_id}", use_container_width=True,
                    on_click=_reject, args=(a.action_id,))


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


PAGES = ["Fleet", "Ask the assistant", "Inbox", "Approvals", "Data"]
# Navigation lives in session_state (not st.tabs), so the page never jumps back to the first one after an approval.
# Labels must stay constant: if they change between runs (e.g. a pending count), Streamlit resets the widget to page 1.
page = st.radio("Navigation", PAGES, horizontal=True, key="page", label_visibility="collapsed")
st.divider()

# ------------------------------------------------------------------ FLEET
if page == "Fleet":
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
            forecasts = current_marine_forecasts()
            st.subheader("Fleet status")
            weather = pd.DataFrame.from_dict(forecasts, orient="index")
            weather.index.name = "vessel_id"
            weather = weather.reset_index()
            t = vessels.merge(weather, on="vessel_id", how="left")
            t = t[["name", "voyage", "speed_knots", "progress_pct", "eta_h", "current_wave_m", "peak_wave_24h_m", "peak_swell_24h_m", "risk"]]
            st.dataframe(
                t, hide_index=True, use_container_width=True,
                column_config={
                    "name": "Vessel", "voyage": "Voyage",
                    "speed_knots": st.column_config.NumberColumn("Speed", format="%.1f kn"),
                    "progress_pct": st.column_config.ProgressColumn("Progress", format="%d%%", min_value=0, max_value=100),
                    "eta_h": st.column_config.NumberColumn("ETA", format="%.1f h"),
                    "current_wave_m": st.column_config.NumberColumn("Current waves", format="%.1f m", help="Current wave height at the vessel's position."),
                    "peak_wave_24h_m": st.column_config.NumberColumn("Peak waves · 24 h", format="%.1f m", help="Forecast maximum at the vessel's current position."),
                    "peak_swell_24h_m": st.column_config.NumberColumn("Peak swell · 24 h", format="%.1f m"),
                    "risk": st.column_config.TextColumn("Weather risk"),
                },
            )
            severe = t[t.risk.isin(["High", "Severe"])]
            if len(severe):
                st.warning(f"Weather watch: {len(severe)} vessel(s) have a high or severe wave forecast at their current position in the next 24 hours.")
            errors = weather.error.dropna() if "error" in weather else pd.Series(dtype=str)
            if len(errors):
                st.caption(f"Marine forecast unavailable for some or all vessels: {errors.iloc[0]}")
            elif len(t) and t.peak_wave_24h_m.isna().all():
                st.caption("Live marine forecasts are unavailable. Weather-based speed adjustments are skipped.")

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
            "weather": st.column_config.TextColumn("Route scenario", help="Seeded route conditions; live 24-hour forecasts are shown in Fleet status."),
        },
    )
    optimization_rows = ro[ro.status != "Superseded"][["vessel_id", "vessel"]].drop_duplicates()
    if not optimization_rows.empty:
        vessel_options = {
            f"{row.vessel_id} - {row.vessel}": row.vessel_id
            for row in optimization_rows.itertuples()
        }
        vessel_label = st.selectbox("Vessel to optimize", list(vessel_options), key="route_optimizer_vessel")
        vessel_code = vessel_options[vessel_label]
        with st.container(border=True):
            st.markdown(f"**Multi-objective route optimization ({vessel_code})**")
            st.caption("Ranked by fuel, ETA, seeded route-weather scenarios and CII. Live weather is sampled at current positions, not along full candidate routes.")
            w1, w2, w3, w4 = st.columns(4)
            fuel_weight = w1.slider("Fuel", 0, 100, 40, key="route_fuel_weight")
            eta_weight = w2.slider("ETA", 0, 100, 25, key="route_eta_weight")
            weather_weight = w3.slider("Weather", 0, 100, 25, key="route_weather_weight")
            emissions_weight = w4.slider("CII / CO₂", 0, 100, 10, key="route_emissions_weight")
            weights = (fuel_weight, eta_weight, weather_weight, emissions_weight)
            active_route = ro[(ro.vessel_id == vessel_code) & (ro.status == "Active")].iloc[0]
            cache = st.session_state.setdefault("route_optimization_cache", {})
            snapshot = cache.get(vessel_code)
            rerun = st.button("Re-optimize against current active route", key=f"rerun_optimizer_{vessel_code}")
            if (
                rerun
                or snapshot is None
                or snapshot["weights"] != weights
                or snapshot["active_lane_id"] != active_route.lane_id
            ):
                ranked = db.optimize_routes(vessel_code, *weights)
                snapshot = {
                    "ranked": ranked,
                    "weights": weights,
                    "active_lane_id": active_route.lane_id,
                    "ran_at": time.strftime("%H:%M:%S"),
                }
                cache[vessel_code] = snapshot
            else:
                ranked = snapshot["ranked"]
            st.caption(f"Compared with the current active route. Last run: {snapshot['ran_at']}.")
            if not ranked.empty:
                st.dataframe(
                    ranked[["route", "status", "score", "distance_nm", "hours", "voyage_fuel_t", "voyage_co2_t",
                            "voyage_cost_eur", "vs_active_fuel_t", "vs_active_hours", "weather", "cii"]],
                    hide_index=True, use_container_width=True,
                    column_config={
                        "route": "Candidate", "status": "Status", "score": st.column_config.NumberColumn("Score", format="%.1f"),
                        "distance_nm": st.column_config.NumberColumn("Distance", format="%d nm"),
                        "hours": st.column_config.NumberColumn("ETA", format="%.1f h"),
                        "voyage_fuel_t": st.column_config.NumberColumn("Fuel", format="%.1f t"),
                        "voyage_co2_t": st.column_config.NumberColumn("CO₂", format="%.1f t"),
                        "voyage_cost_eur": st.column_config.NumberColumn("Cost", format="€%d"),
                        "vs_active_fuel_t": st.column_config.NumberColumn("vs active fuel", format="%+.1f t"),
                        "vs_active_hours": st.column_config.NumberColumn("vs active ETA", format="%+.1f h"),
                        "weather": "Weather scenario", "cii": "CII",
                    },
                )
                best = ranked.iloc[0]
                active = ranked[ranked.status == "Active"].iloc[0]
                fuel_saved = active["voyage_fuel_t"] - best["voyage_fuel_t"]
                eur_saved = fuel_saved * db.FUEL_PRICE_EUR_PER_T
                saving_pct = 100.0 * fuel_saved / max(active["voyage_fuel_t"], 0.001)
                material_improvement = (
                    saving_pct >= db.ROUTE_MIN_SAVING_PCT or eur_saved >= db.ROUTE_MIN_SAVING_EUR
                )
                if best.status == "Active":
                    st.info(f"Current route remains the best-ranked option ({best['score']:.1f}/100).")
                elif material_improvement:
                    st.success(
                        f"Recommended: **{best['route']}** ({best['score']:.1f}/100). "
                        f"{best['vs_active_fuel_t']:+.1f} t fuel and {best['vs_active_hours']:+.1f} h versus the active route."
                    )
                else:
                    st.info("No alternative clears the minimum improvement threshold; keep the current route.")
                st.caption(
                    f"Active: {active['route']} — {active['weather']}. "
                    f"Selected: {best['route']} — {best['weather']}. "
                    f"Fuel at €{db.FUEL_PRICE_EUR_PER_T:.0f}/t; {db.CO2_T_PER_T_FUEL} t CO₂/t fuel."
                )
                if best.status != "Active" and material_improvement:
                    st.button(
                        "Send best route to approvals",
                        key="send_best_route",
                        type="primary",
                        use_container_width=True,
                        on_click=_queue_route,
                        args=(vessel_code, None if pd.isna(best["segment_id"]) else int(best["segment_id"]),
                              None if pd.notna(best["segment_id"]) else best["lane_id"]),
                    )


    st.subheader("Speed advisor")
    st.caption("Balances berth arrival, maintenance speed limits and severe 24-hour wave forecasts at each vessel's current position. "
               "Fuel burn follows speed cubed.")
    forecast_by_vessel = current_marine_forecasts()
    plans = [
        p for p in (
            db.speed_plan(v, peak_wave_24h_m=forecast_by_vessel.get(v, {}).get("peak_wave_24h_m"))
            for v in db.get_table_data("vessels").vessel_id
        ) if p
    ]
    if not plans:
        st.info("No speed changes recommended right now.")
    for p in plans:
        with st.container(border=True):
            txt, btn = st.columns([4, 1.3])
            txt.markdown(f"**{p['name']}** ({p['vessel_id']}) to {p['destination']}: {p['v_now']:.1f} → **{p['v_rec']:.1f} kn** for the last {int(p['remaining_nm'])} nm")
            txt.caption(f"{p['reason'].capitalize()}. Saves {p['fuel_saved_t']} t fuel, {p['co2_saved_t']} t CO₂, €{p['eur_saved']:,.0f}. "
                        f"ETA {p['eta_now_h']} → {p['eta_rec_h']} h"
                        + (f" ({p['delay_h']} h after the berth slot)." if p["delay_h"] > 0.05 else ", still on time for the berth slot."))
            btn.button("Send to approvals", key=f"speed_{p['vessel_id']}", use_container_width=True,
                       on_click=_queue_speed, args=(p["vessel_id"],))

# ------------------------------------------------------------------ ASK
if page == "Ask the assistant":
    st.subheader("Ask in plain language")
    st.caption("Every answer shows the database facts it is built from. Nothing is executed until you approve it.")
    examples = [
        "Should GR-003 take the weather bypass instead of the North Atlantic mainline, and what are the fuel and CII trade-offs?",
        "Where should GR-001 refuel, and what are the cheapest bunker quotes?",
        "Should any vessel slow down to avoid waiting at port, and what would it save?",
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
        pending_now = db.list_actions("Pending")
        rel = pending_now[pending_now.vessel_id.isin(res["focus"])] if len(pending_now) else pending_now
        if len(rel):
            st.markdown("#### Actions you can approve now")
            for a in rel.head(3).itertuples():
                action_card(a, "ask")

# ------------------------------------------------------------------ INBOX
if page == "Inbox":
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
if page == "Approvals":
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
if page == "Data":
    st.subheader("Data model")
    st.caption("The live SQLite tables the assistant works from.")
    names = ["vessels", "route_segments", "maintenance_alerts", "supplier_quotes", "ports", "actions"]
    for tab, name in zip(st.tabs(names), names):
        with tab:
            st.dataframe(db.get_table_data(name), hide_index=True, use_container_width=True)
