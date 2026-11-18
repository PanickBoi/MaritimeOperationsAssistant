"""Generate water-only sea lanes between Greek ports (run once, output is committed).

Uses a 1 km land mask (global-land-mask) + A* over a buffered water grid, so a lane can
never cross land. Dev-only dependencies: pip install global-land-mask scipy numpy
Usage: python scripts/generate_sea_lanes.py
"""
import heapq, json, math
import numpy as np
from scipy.ndimage import binary_dilation
from global_land_mask import globe

LAT0, LAT1, LON0, LON1, STEP = 34.6, 40.9, 19.2, 28.6, 0.01
lats = np.arange(LAT0, LAT1, STEP)
lons = np.arange(LON0, LON1, STEP)
LON_G, LAT_G = np.meshgrid(lons, lats)
LAND = globe.is_land(LAT_G, LON_G)
BUFFER = 2  # cells (~2 km) kept clear of land
SAFE = ~binary_dilation(LAND, iterations=BUFFER)

# name: (port_lat, port_lon, approach_lat, approach_lon) - approach = an offshore point near the port
PORTS = {
    "Piraeus":       (37.942, 23.626, 37.915, 23.600),
    "Heraklion":     (35.346, 25.143, 35.375, 25.140),
    "Mykonos":       (37.447, 25.327, 37.450, 25.290),
    "Patras":        (38.236, 21.731, 38.225, 21.690),
    "Corfu":         (39.623, 19.925, 39.610, 19.960),
    "Thessaloniki":  (40.633, 22.934, 40.580, 22.900),
    "Volos":         (39.357, 22.946, 39.330, 22.960),
}

def idx(lat, lon):
    return int(round((lat - LAT0) / STEP)), int(round((lon - LON0) / STEP))

def snap(lat, lon):
    i, j = idx(lat, lon)
    for r in range(0, 40):
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                if max(abs(di), abs(dj)) != r:
                    continue
                a, b = i + di, j + dj
                if 0 <= a < SAFE.shape[0] and 0 <= b < SAFE.shape[1] and SAFE[a, b]:
                    return a, b
    raise RuntimeError(f"no water near {lat},{lon}")

def astar(start, goal):
    moves = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    def h(a):
        dy, dx = abs(a[0]-goal[0]), abs(a[1]-goal[1]); return (dy+dx) + (math.sqrt(2)-2)*min(dy,dx)
    openq = [(h(start), 0, start)]; came = {}; g = {start: 0}
    while openq:
        _, cost, cur = heapq.heappop(openq)
        if cur == goal: break
        if cost > g[cur]: continue
        for dy, dx in moves:
            n = (cur[0]+dy, cur[1]+dx)
            if not (0 <= n[0] < SAFE.shape[0] and 0 <= n[1] < SAFE.shape[1]) or not SAFE[n]: continue
            c = cost + (math.sqrt(2) if dy and dx else 1)
            if c < g.get(n, 1e18):
                g[n] = c; came[n] = cur; heapq.heappush(openq, (c + h(n), c, n))
    if goal not in came and goal != start:
        raise RuntimeError("no water path")
    path = [goal]
    while path[-1] != start: path.append(came[path[-1]])
    return path[::-1]

def clear_line(a, b):
    n = int(max(abs(a[0]-b[0]), abs(a[1]-b[1])) * 2) + 1
    for t in np.linspace(0, 1, n):
        if not SAFE[int(round(a[0]+(b[0]-a[0])*t)), int(round(a[1]+(b[1]-a[1])*t))]: return False
    return True

def simplify(path):
    out = [path[0]]; i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not clear_line(path[i], path[j]): j -= 1
        out.append(path[j]); i = j
    return out

def lane(origin, dest, via=None):
    pts = [snap(*PORTS[origin][2:])]
    if via: pts.append(snap(*via))
    pts.append(snap(*PORTS[dest][2:]))
    full = []
    for a, b in zip(pts, pts[1:]):
        seg = simplify(astar(a, b)); full += seg if not full else seg[1:]
    coords = [[round(LAT0 + i*STEP, 3), round(LON0 + j*STEP, 3)] for i, j in full]
    return coords

LANES = {
    "PIR-HER":     {"name": "Direct Aegean Corridor",          "origin": "Piraeus", "destination": "Heraklion", "path": lane("Piraeus", "Heraklion")},
    "PIR-HER-LEE": {"name": "Western Cyclades Leeward Bypass", "origin": "Piraeus", "destination": "Heraklion", "path": lane("Piraeus", "Heraklion", via=(36.55, 23.75))},
    "PIR-MYK":     {"name": "Central Cyclades Direct",         "origin": "Piraeus", "destination": "Mykonos",   "path": lane("Piraeus", "Mykonos")},
    "PAT-CFU":     {"name": "Ionian Coastal Corridor",         "origin": "Patras",  "destination": "Corfu",     "path": lane("Patras", "Corfu")},
    "THE-VOL":     {"name": "Thermaic-Pagasetic Corridor",     "origin": "Thessaloniki", "destination": "Volos", "path": lane("Thessaloniki", "Volos")},
}
json.dump({"ports": {k: {"lat": v[0], "lon": v[1]} for k, v in PORTS.items()}, "lanes": LANES},
          open("sea_lanes.json", "w"), indent=1)
for k, v in LANES.items(): print(k, len(v["path"]), "waypoints")
