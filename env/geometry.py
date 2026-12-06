"""
Exports the road geometry of a scenario for the dashboard's animated map:
lane polylines, junction outlines, stop-line positions and the signal-link
index of every incoming lane.
"""
import json
import zlib
import math
from functools import lru_cache

import numpy as np
import sumolib

import config as C


def _seg_dist(px, py, segs):
    """Distance from points (px, py) to the nearest of the segments (N,4)."""
    x1, y1, x2, y2 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    dx, dy = x2 - x1, y2 - y1
    L2 = np.maximum(dx * dx + dy * dy, 1e-9)
    t = np.clip(((px[:, None] - x1) * dx + (py[:, None] - y1) * dy) / L2, 0, 1)
    qx, qy = x1 + t * dx, y1 + t * dy
    d = np.hypot(px[:, None] - qx, py[:, None] - qy)
    i = d.argmin(axis=1)
    return d[np.arange(len(px)), i], np.arctan2(dy[i], dx[i])


@lru_cache(maxsize=8)
def network_geometry(scenario: str, radius_m: float = 170.0) -> str:
    path = str(C.BASE_DIR / scenario / f"{scenario}.net.xml")
    net = sumolib.net.readNet(path, withPrograms=True, withInternal=True, withPedestrianConnections=True)
    tls = net.getTrafficLights()[0]
    veh_conns = [(a, b, i) for a, b, i in tls.getConnections()
                 if b.getEdge().getFunction() != "crossing" and a.getEdge().getFunction() not in ("walkingarea", "crossing")]
    node_ids = {a.getEdge().getToNode().getID() for a, _, _ in veh_conns}
    nodes = [net.getNode(n) for n in node_ids]
    cx = sum(n.getCoord()[0] for n in nodes) / len(nodes)
    cy = sum(n.getCoord()[1] for n in nodes) / len(nodes)
    R = radius_m * 1.7

    def near(shape):
        return any(math.hypot(x - cx, y - cy) < R for x, y in shape)

    rnd = lambda shp: [[round(x, 2), round(y, 2)] for x, y in shp]
    lanes, walks, crossings, wareas = [], [], [], []
    pairs = {(e.getFromNode().getID(), e.getToNode().getID()) for e in net.getEdges()}
    road_segs = []
    for e in net.getEdges(withInternal=True):
        fn = e.getFunction()
        for ln in e.getLanes():
            shp = ln.getShape()
            if not near(shp):
                continue
            if fn == "crossing":
                crossings.append({"id": e.getID(), "w": ln.getWidth(), "s": rnd(shp)})
            elif fn == "walkingarea":
                wareas.append({"s": rnd(shp)})
            elif ln.allows("passenger") or ln.allows("bus") or ln.allows("truck"):
                lanes.append({"id": ln.getID(), "w": ln.getWidth(), "s": rnd(shp), "internal": fn == "internal",
                              "edge": e.getID(), "idx": ln.getIndex(), "n": len(e.getLanes()),
                              "first": min((l.getIndex() for l in e.getLanes() if l.allows("passenger")), default=0),
                              "twoway": fn == "" and (e.getToNode().getID(), e.getFromNode().getID()) in pairs})
            elif ln.allows("pedestrian") and fn != "internal":
                walks.append({"w": ln.getWidth(), "s": rnd(shp)})
            for (x1, y1), (x2, y2) in zip(shp[:-1], shp[1:]):
                road_segs.append((x1, y1, x2, y2, ln.getWidth() / 2))
    juncs = []
    for n in net.getNodes():
        shp = n.getShape()
        if shp and near(shp):
            juncs.append({"s": rnd(shp), "tl": n.getID() in node_ids})
            for (x1, y1), (x2, y2) in zip(shp, shp[1:] + shp[:1]):
                road_segs.append((x1, y1, x2, y2, 0.5))

    # walk-signal link index of every signalised crossing
    for a, b, i in tls.getConnections():
        if b.getEdge().getFunction() == "crossing":
            for c in crossings:
                if c["id"] == b.getEdge().getID():
                    c["link"] = i

    # stop lines: end of each incoming lane + link indices controlled there
    stops = {}
    for in_lane, out_lane, idx in veh_conns:
        lid = in_lane.getID()
        if lid not in stops:
            shp = in_lane.getShape()
            (x1, y1), (x2, y2) = shp[-2], shp[-1]
            ang = math.atan2(y2 - y1, x2 - x1)
            stops[lid] = {"lane": lid, "edge": in_lane.getEdge().getID(), "x": x2, "y": y2, "a": ang,
                          "w": in_lane.getWidth(), "links": []}
        stops[lid]["links"].append(idx)
    yields = []
    for e in net.getEdges():
        if e.getToNode().getID() in node_ids:
            continue
        for ln in e.getLanes():
            shp = ln.getShape()
            if not near(shp) or not ln.getOutgoing() or not ln.allows("passenger"):
                continue
            if all(c.getState() in ("m", "w", "s") for c in ln.getOutgoing()):
                (x1, y1), (x2, y2) = shp[-2], shp[-1]
                yields.append({"x": x2, "y": y2, "a": math.atan2(y2 - y1, x2 - x1), "w": ln.getWidth()})

    # ---- scenery: buildings and trees placed only where there is no road or sidewalk
    rng = np.random.default_rng(zlib.crc32(scenario.encode()))
    segs = np.array([s[:4] for s in road_segs]) if road_segs else np.zeros((1, 4))
    half = np.array([s[4] for s in road_segs]) if road_segs else np.zeros(1)
    buildings, trees = [], []
    step = 26.0
    gx = np.arange(cx - R, cx + R, step)
    gy = np.arange(cy - R, cy + R, step)
    X, Y = np.meshgrid(gx, gy)
    px = X.ravel() + rng.uniform(-5, 5, X.size)
    py = Y.ravel() + rng.uniform(-5, 5, X.size)
    d, ang = _seg_dist(px, py, segs)
    # distance to the road EDGE: subtract the lane half width of the nearest segment
    _, _ = d, ang
    roofs = ["#c9b8a3", "#b7a99a", "#d8cbbb", "#9aa5b1", "#b9c2c9", "#c4a484", "#a89f91", "#d1c7b7", "#8f9aa6"]
    for x, y, dist, a in zip(px, py, d, ang):
        size = rng.uniform(13, 22)
        if dist > size * 0.75 + 9 and rng.random() < 0.82:
            w, h = size * rng.uniform(0.8, 1.25), size * rng.uniform(0.8, 1.25)
            buildings.append({"x": round(float(x), 1), "y": round(float(y), 1), "w": round(float(w), 1),
                              "h": round(float(h), 1), "a": round(float(a), 3),
                              "z": round(float(rng.uniform(8, 34)), 1), "c": roofs[int(rng.integers(len(roofs)))]})
        elif dist > 7 and rng.random() < 0.7:
            trees.append({"x": round(float(x + rng.uniform(-4, 4)), 1), "y": round(float(y + rng.uniform(-4, 4)), 1),
                          "r": round(float(rng.uniform(2.6, 4.4)), 1), "k": int(rng.integers(3))})
    # street trees along every sidewalk, on the side away from the road
    for wk in walks:
        shp = wk["s"]
        for (x1, y1), (x2, y2) in zip(shp[:-1], shp[1:]):
            L = math.hypot(x2 - x1, y2 - y1)
            if L < 1:
                continue
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            for t in np.arange(6, L - 4, 13.0):
                for side in (1, -1):
                    tx = x1 + ux * t - uy * side * (wk["w"] / 2 + 2.6)
                    ty = y1 + uy * t + ux * side * (wk["w"] / 2 + 2.6)
                    dd, _ = _seg_dist(np.array([tx]), np.array([ty]), segs)
                    if dd[0] > 3.2 and math.hypot(tx - cx, ty - cy) > 28:
                        trees.append({"x": round(tx, 1), "y": round(ty, 1), "r": round(float(rng.uniform(2.4, 3.4)), 1),
                                      "k": int(rng.integers(3))})
                        break
    approaches = sorted({s["edge"] for s in stops.values()})
    names = approach_names(scenario)
    return json.dumps({"center": [cx, cy], "radius": radius_m, "lanes": lanes, "walks": walks,
                       "crossings": crossings, "wareas": wareas, "junctions": juncs,
                       "stops": list(stops.values()), "approaches": approaches, "yields": yields,
                       "names": [names[a] for a in approaches], "buildings": buildings, "trees": trees})


@lru_cache(maxsize=8)
def approach_names(scenario: str) -> dict:
    """Human-readable compass names for each incoming approach, e.g. 'North'."""
    net = sumolib.net.readNet(str(C.BASE_DIR / scenario / f"{scenario}.net.xml"), withPrograms=True)
    tls = net.getTrafficLights()[0]
    conns = tls.getConnections()
    cx = sum(c[0].getShape()[-1][0] for c in conns) / len(conns)
    cy = sum(c[0].getShape()[-1][1] for c in conns) / len(conns)
    dirs = ["East", "North-East", "North", "North-West", "West", "South-West", "South", "South-East"]
    out, used = {}, {}
    for in_lane, _, _ in conns:
        e = in_lane.getEdge().getID()
        if e in out:
            continue
        x, y = in_lane.getShape()[0]          # where the approach comes FROM
        a = math.degrees(math.atan2(y - cy, x - cx)) % 360
        name = dirs[int(((a + 22.5) % 360) // 45)]
        used[name] = used.get(name, 0) + 1
        out[e] = name if used[name] == 1 else f"{name} {used[name]}"
    return out
