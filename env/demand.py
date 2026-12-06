"""
Builds mixed-traffic route files from the RESCO scenarios.

RESCO ships one-hour demand with plain passenger cars. We keep its
origin–destination pattern and timing, then:
  * scale the number of vehicles for low / normal / high demand,
  * add a 15-minute surge on one approach for the "surge" level,
  * assign each vehicle a type (car, motorbike, truck, bus, van),
  * add ambulances (emergency vehicles) at random times,
  * shuffle with a seed so every seed is a different but repeatable day.
"""
from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

from functools import lru_cache

import sumolib

import config as C


@lru_cache(maxsize=8)
def ped_edges(scenario: str):
    """Road edges touching the signalised junction that have a sidewalk: people
    walk from one of them to another, which makes them use the signal's crossings."""
    net = sumolib.net.readNet(str(C.BASE_DIR / scenario / f"{scenario}.net.xml"), withPrograms=True)
    tls = net.getTrafficLights()[0]
    edges = set()
    for a, b, _ in tls.getConnections():
        edges.add(a.getEdge())
        edges.add(b.getEdge())
    out = []
    for e in edges:
        if e.getFunction() == "" and any(l.allows("pedestrian") for l in e.getLanes()):
            out.append((e.getID(), e.getLength()))
    return sorted(out)

# SUMO vehicle types. guiShape is only for sumo-gui; our dashboard draws its own.
VTYPES = {
    "car": dict(vClass="passenger", length="4.5", minGap="2.0", maxSpeed="15", accel="2.6", decel="4.5", speedDev="0.1"),
    "motorbike": dict(vClass="motorcycle", length="2.2", minGap="1.0", maxSpeed="16", accel="3.5", decel="6", speedDev="0.15", width="0.9", latAlignment="arbitrary"),
    "truck": dict(vClass="truck", length="9.5", minGap="2.5", maxSpeed="12", accel="1.2", decel="4", speedDev="0.05", width="2.5"),
    "bus": dict(vClass="bus", length="12", minGap="2.5", maxSpeed="12", accel="1.2", decel="4", speedDev="0.05", width="2.5"),
    "van": dict(vClass="delivery", length="5.5", minGap="2.0", maxSpeed="14", accel="2.0", decel="4.5", speedDev="0.1", width="2.1"),
    "ambulance": dict(vClass="emergency", length="6.0", minGap="2.0", maxSpeed="20", accel="3.0", decel="6", speedDev="0", width="2.1", speedFactor="1.3"),
}


def _read_base(scenario: str):
    path = C.BASE_DIR / scenario / f"{scenario}.rou.xml"
    tree = ET.parse(path)
    root = tree.getroot()
    vehicles = [el for el in root if el.tag in ("trip", "vehicle")]
    return root, vehicles


def _origin(el):
    if el.tag == "trip":
        return el.get("from")
    r = el.find("route")
    return r.get("edges").split()[0] if r is not None else None


def build_routes(scenario: str, demand: str, seed: int, out_dir: Path = C.GEN_DIR,
                 demo_ambulance_every_s: int | None = None) -> Path:
    """Create (or reuse) a route file and return its path.

    demo_ambulance_every_s: for short dashboard demos, send an ambulance at a
    regular interval instead of the default random ones.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_amb{demo_ambulance_every_s}" if demo_ambulance_every_s else ""
    out = out_dir / f"{scenario}_{demand}_s{seed}{tag}.rou.xml"
    if out.exists():
        return out

    rng = random.Random(f"{scenario}-{demand}-{seed}")
    _, base = _read_base(scenario)
    begin, end = C.SCENARIOS[scenario]["begin"], C.SCENARIOS[scenario]["end"]
    factor = C.DEMAND_LEVELS[demand]

    # 1) scale demand: keep each vehicle with prob=factor (fractional part),
    #    duplicating with time jitter when factor > 1
    chosen = []
    for el in base:
        n = int(factor) + (1 if rng.random() < factor - int(factor) else 0)
        for _ in range(n):
            chosen.append(deepcopy(el))

    # 2) surge: double one busy approach for 15 minutes
    if demand == "surge":
        origins = sorted({_origin(e) for e in base if _origin(e)})
        surge_origin = rng.choice(origins)
        s0 = rng.uniform(begin + 600, end - C.SURGE_DURATION_S - 300)
        for el in base:
            dep = float(el.get("depart"))
            if _origin(el) == surge_origin and s0 <= dep <= s0 + C.SURGE_DURATION_S:
                for _ in range(int(C.SURGE_FACTOR) - 1):
                    chosen.append(deepcopy(el))

    # 3) jitter departure times (+-10 s) so seeds differ, assign types
    types, weights = zip(*C.VEHICLE_MIX.items())
    for i, el in enumerate(chosen):
        dep = float(el.get("depart")) + rng.uniform(-10, 10)
        el.set("depart", f"{min(max(dep, begin), end - 1):.2f}")
        el.set("type", rng.choices(types, weights)[0])
        el.set("id", f"{el.get('type')}_{i}")
        el.set("departLane", "best")
        el.set("departSpeed", "max")

    # 4) ambulances: copy random O-D pairs at random times
    if demo_ambulance_every_s:
        times = [begin + 60 + k * demo_ambulance_every_s + rng.uniform(-15, 15)
                 for k in range(int((end - begin - 120) // demo_ambulance_every_s) + 1)]
    else:
        n_amb = max(1, round(C.AMBULANCES_PER_HOUR * (end - begin) / 3600))
        times = [rng.uniform(begin + 120, end - 300) for _ in range(n_amb)]
    for k, dep in enumerate(times):
        el = deepcopy(rng.choice(base))
        el.set("type", "ambulance")
        el.set("id", f"ambulance_{k}")
        el.set("depart", f"{dep:.2f}")
        el.set("departLane", "best")
        el.set("departSpeed", "max")
        chosen.append(el)

    # 5) pedestrians walking between the arms of the junction
    peds = C.SCENARIOS[scenario].get("peds_per_hour", 0) * C.DEMAND_LEVELS[demand] * (end - begin) / 3600
    pe = ped_edges(scenario)
    if len(pe) >= 2:
        for k in range(int(peds)):
            (a, la), (b, lb) = rng.sample(pe, 2)
            p = ET.Element("person", id=f"ped_{k}", depart=f"{rng.uniform(begin, end - 60):.2f}",
                           departPos=f"{rng.uniform(0.3, 0.9) * la:.1f}")
            ET.SubElement(p, "walk", attrib={"from": a, "to": b, "arrivalPos": f"{rng.uniform(0.2, 0.8) * lb:.1f}"})
            chosen.append(p)

    chosen.sort(key=lambda e: float(e.get("depart")))

    root = ET.Element("routes")
    for name, attrs in VTYPES.items():
        # Ambulances obey signals here on purpose (no blue-light device), so
        # the signal controller itself must give them priority.
        ET.SubElement(root, "vType", id=name, **attrs)
    for el in chosen:
        root.append(el)
    ET.indent(root)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


if __name__ == "__main__":
    import sys
    p = build_routes(sys.argv[1] if len(sys.argv) > 1 else "cologne1", "normal", 1)
    print(p)
