"""Sea-lane geometry: distances, position-along-lane interpolation, projection."""
import json
import math
from collections import deque
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

EARTH_RADIUS_NM = 3440.065


def haversine_nm(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_NM * math.asin(math.sqrt(a))


@lru_cache(maxsize=1)
def _raw():
    return json.loads((Path(__file__).parent / "sea_lanes.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def lanes():
    """lane_id -> {name, origin, destination, path[(lat, lon)], cum[nm], length_nm}"""
    out = {}
    for lane_id, lane in _raw()["lanes"].items():
        path = [tuple(p) for p in lane["path"]]
        cum = [0.0]
        for a, b in zip(path, path[1:]):
            cum.append(cum[-1] + haversine_nm(*a, *b))
        out[lane_id] = {**lane, "path": path, "cum": cum, "length_nm": cum[-1]}
    return out


def register_lane(lane_id, name, origin, destination, path):
    """Register a runtime-composed lane in the geometry cache."""
    lane_map = lanes()
    lane_map[lane_id] = {
        "name": name,
        "origin": origin,
        "destination": destination,
        "path": [tuple(p) for p in path],
    }
    cum = [0.0]
    for a, b in zip(lane_map[lane_id]["path"], lane_map[lane_id]["path"][1:]):
        cum.append(cum[-1] + haversine_nm(*a, *b))
    lane_map[lane_id]["cum"] = cum
    lane_map[lane_id]["length_nm"] = cum[-1]
    return lane_map[lane_id]


def alternative_lane_paths(origin, destination, limit=3):
    """Find simple alternate routes through the seeded lane network."""
    adjacency = {}
    lane_map = lanes()
    for lane_id, lane in lane_map.items():
        if lane_id.startswith("OPT-"):
            continue
        a, b = lane["origin"], lane["destination"]
        adjacency.setdefault(a, []).append((b, lane_id, False))
        adjacency.setdefault(b, []).append((a, lane_id, True))

    queue = deque([[origin]])
    paths = []
    while queue and len(paths) < limit:
        ports = queue.popleft()
        current = ports[-1]
        if current == destination:
            paths.append(ports)
            continue
        for nxt, lane_id, reversed_lane in adjacency.get(current, []):
            if nxt not in ports:
                queue.append(ports + [nxt])

    lane_paths = []
    seen = set()
    for port_path in paths:
        lane_ids = []
        for a, b in zip(port_path, port_path[1:]):
            matches = [
                (lane_id, reverse)
                for lane_id, lane in lane_map.items()
                if not lane_id.startswith("OPT-")
                and (
                    (lane["origin"] == a and lane["destination"] == b)
                    or (lane["origin"] == b and lane["destination"] == a)
                )
                for reverse in [lane["origin"] == b]
            ]
            if not matches:
                break
            lane_ids.append(matches[0])
        if len(lane_ids) != len(port_path) - 1:
            continue
        key = tuple(lane_id for lane_id, _ in lane_ids)
        if key in seen:
            continue
        seen.add(key)

        combined = []
        for lane_id, reversed_lane in lane_ids:
            lane_path = lane_map[lane_id]["path"]
            if reversed_lane:
                lane_path = list(reversed(lane_path))
            for point in lane_path:
                if not combined or point != combined[-1]:
                    combined.append(point)
        lane_paths.append({"lane_ids": list(key), "path": combined})
    return lane_paths


def ports():
    return _raw()["ports"]


def lane_length_nm(lane_id):
    return lanes()[lane_id]["length_nm"]


def position_at(lane_id, progress_nm):
    """(lat, lon, heading_deg) after travelling progress_nm along the lane."""
    lane = lanes()[lane_id]
    d = min(max(progress_nm, 0.0), lane["length_nm"])
    i = min(bisect_right(lane["cum"], d) - 1, len(lane["path"]) - 2)
    seg = lane["cum"][i + 1] - lane["cum"][i] or 1e-9
    t = (d - lane["cum"][i]) / seg
    (la1, lo1), (la2, lo2) = lane["path"][i], lane["path"][i + 1]
    lat, lon = la1 + (la2 - la1) * t, lo1 + (lo2 - lo1) * t
    heading = math.degrees(math.atan2((lo2 - lo1) * math.cos(math.radians(la1)), la2 - la1)) % 360
    return lat, lon, heading


def nearest_progress(lane_id, lat, lon):
    """Project a position onto a lane and return the distance (nm) along it."""
    lane, best = lanes()[lane_id], (1e18, 0.0)
    k = math.cos(math.radians(lat))
    for i, ((la1, lo1), (la2, lo2)) in enumerate(zip(lane["path"], lane["path"][1:])):
        ax, ay, bx, by, px, py = lo1 * k, la1, lo2 * k, la2, lon * k, lat
        dx, dy = bx - ax, by - ay
        t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
        dist = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
        if dist < best[0]:
            best = (dist, lane["cum"][i] + t * (lane["cum"][i + 1] - lane["cum"][i]))
    return best[1]
