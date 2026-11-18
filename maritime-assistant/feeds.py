"""External live data: Open-Meteo marine weather (keyless) and optional AISStream real AIS traffic."""
import json
import os
import threading
import time

import requests

GREECE_BBOX = [[34.6, 19.2], [41.0, 28.6]]  # lat/lon corners
AIS_URL = "wss://stream.aisstream.io/v0/stream"


def fetch_wave_heights(points):
    """points: {vessel_id: (lat, lon)} -> {vessel_id: wave_height_m or None}. Never raises."""
    ids = list(points)
    if not ids:
        return {}
    try:
        r = requests.get(
            "https://marine-api.open-meteo.com/v1/marine",
            params={"latitude": ",".join(f"{points[i][0]:.3f}" for i in ids),
                    "longitude": ",".join(f"{points[i][1]:.3f}" for i in ids),
                    "current": "wave_height"},
            timeout=6,
        )
        r.raise_for_status()
        data = r.json()
        data = data if isinstance(data, list) else [data]
        return {i: (d.get("current") or {}).get("wave_height") for i, d in zip(ids, data)}
    except Exception:
        return {i: None for i in ids}


# --------------------------------------------------------------------------- optional real AIS (AISStream.io)
def parse_position_report(raw):
    """Parse one AISStream message -> dict or None. Pure function (unit-tested)."""
    try:
        msg = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
        if msg.get("MessageType") != "PositionReport":
            return None
        meta, rep = msg["MetaData"], msg["Message"]["PositionReport"]
        return {"mmsi": int(meta["MMSI"]), "name": (meta.get("ShipName") or "").strip() or str(meta["MMSI"]),
                "lat": float(meta["latitude"]), "lon": float(meta["longitude"]),
                "sog": float(rep.get("Sog", 0.0)), "seen": time.time()}
    except (KeyError, TypeError, ValueError):
        return None


class AISFeed:
    """Background websocket client keeping the latest position per MMSI in Greek waters."""

    def __init__(self, api_key):
        self.api_key, self.vessels, self.error, self.connected = api_key, {}, None, False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        import websocket  # websocket-client
        while True:
            try:
                ws = websocket.create_connection(AIS_URL, timeout=30)
                ws.send(json.dumps({"APIKey": self.api_key, "BoundingBoxes": [GREECE_BBOX], "FilterMessageTypes": ["PositionReport"]}))
                self.connected, self.error = True, None
                while True:
                    rec = parse_position_report(ws.recv())
                    if rec:
                        self.vessels[rec["mmsi"]] = rec
                        if len(self.vessels) > 800:  # keep memory bounded
                            oldest = min(self.vessels.values(), key=lambda v: v["seen"])
                            self.vessels.pop(oldest["mmsi"], None)
            except Exception as e:
                self.connected, self.error = False, f"{type(e).__name__}: {e}"
                time.sleep(15)

    def snapshot(self, max_age_s=900):
        now = time.time()
        return [v for v in list(self.vessels.values()) if now - v["seen"] < max_age_s]


def ais_key():
    return os.getenv("AISSTREAM_API_KEY", "").strip()
