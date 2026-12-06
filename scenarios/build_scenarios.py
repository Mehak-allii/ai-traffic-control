"""
Builds every scenario used by the project.

  * RESCO real-world junctions (cologne1, ingolstadt1): sidewalks and zebra
    crossings are added with netconvert so pedestrians can be simulated. The
    original vehicle-only network is kept as <name>.vehicle_only.net.xml.
  * Four synthetic layouts where traffic signals are typically placed:
        city4way  – 4-way crossroads, two lanes each way
        tjunction – 3-way T-junction (main road + side street)
        oneway    – one-way street crossing a two-way road
        midblock  – two-way road with a signalised pedestrian crossing
    Each gets a one-hour vehicle demand file (<name>.rou.xml, trips only –
    vehicle types, pedestrians and ambulances are added by env/demand.py).

    python -m scenarios.build_scenarios
"""
from __future__ import annotations

import random
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import config as C

ARM = 260.0          # metres from the junction to the edge of the map
SPEED = 13.89        # 50 km/h

# name -> nodes {id: (x, y, type)}, edges [(from, to, lanes)], arm demand veh/h (origin -> volume)
LAYOUTS = {
    "city4way": {
        "nodes": {"C": (0, 0, "traffic_light"), "N": (0, ARM, "dead_end"), "S": (0, -ARM, "dead_end"),
                  "E": (ARM, 0, "dead_end"), "W": (-ARM, 0, "dead_end")},
        "edges": [(a, b, 2) for a, b in [("N", "C"), ("C", "N"), ("S", "C"), ("C", "S"),
                                         ("E", "C"), ("C", "E"), ("W", "C"), ("C", "W")]],
        "demand": {"N": 520, "S": 480, "E": 380, "W": 420},
    },
    "tjunction": {
        "nodes": {"C": (0, 0, "traffic_light"), "E": (ARM, 0, "dead_end"), "W": (-ARM, 0, "dead_end"),
                  "S": (0, -ARM, "dead_end")},
        "edges": [("W", "C", 2), ("C", "W", 2), ("E", "C", 2), ("C", "E", 2), ("S", "C", 1), ("C", "S", 1)],
        "demand": {"W": 620, "E": 580, "S": 330},
    },
    "oneway": {
        "nodes": {"C": (0, 0, "traffic_light"), "N": (0, ARM, "dead_end"), "S": (0, -ARM, "dead_end"),
                  "E": (ARM, 0, "dead_end"), "W": (-ARM, 0, "dead_end")},
        # north-south street is ONE-WAY southbound (3 lanes); east-west is two-way
        "edges": [("N", "C", 3), ("C", "S", 3), ("E", "C", 2), ("C", "E", 2), ("W", "C", 2), ("C", "W", 2)],
        "demand": {"N": 900, "E": 450, "W": 480},
    },
    "midblock": {
        "nodes": {"C": (0, 0, "traffic_light"), "E": (ARM, 0, "dead_end"), "W": (-ARM, 0, "dead_end")},
        "edges": [("W", "C", 2), ("C", "W", 2), ("E", "C", 2), ("C", "E", 2)],
        "demand": {"W": 950, "E": 900},
    },
}


def _netconvert(out_dir: Path, name: str, layout: dict):
    nod = ET.Element("nodes")
    for nid, (x, y, t) in layout["nodes"].items():
        ET.SubElement(nod, "node", id=nid, x=str(x), y=str(y), type=t)
    edg = ET.Element("edges")
    for a, b, lanes in layout["edges"]:
        ET.SubElement(edg, "edge", id=f"{a}2{b}", attrib={"from": a, "to": b, "numLanes": str(lanes),
                                                          "speed": str(SPEED), "sidewalkWidth": "3.0"})
    con = ET.Element("connections")
    if name == "midblock":   # a zebra across the road at the signal
        ET.SubElement(con, "crossing", node="C", edges="W2C C2W", priority="true", width="5")
    for root, fn in ((nod, "nod"), (edg, "edg"), (con, "con")):
        ET.indent(root)
        ET.ElementTree(root).write(out_dir / f"{name}.{fn}.xml", encoding="utf-8", xml_declaration=True)
    subprocess.run([
        "netconvert", "-n", str(out_dir / f"{name}.nod.xml"), "-e", str(out_dir / f"{name}.edg.xml"),
        "-x", str(out_dir / f"{name}.con.xml"), "-o", str(out_dir / f"{name}.net.xml"),
        "--crossings.guess", "--walkingareas", "--no-turnarounds", "--tls.default-type", "static",
        "--junctions.corner-detail", "8", "--default.junctions.radius", "8", "--no-warnings",
    ], check=True, capture_output=True)


def _demand(out_dir: Path, name: str, layout: dict, seed: int = 7):
    """One hour of trips. Destinations: any other arm (no U-turns), straight-on more likely."""
    rng = random.Random(seed)
    edges = layout["edges"]
    outs = {b: f"C2{b}" for a, b, _ in edges if a == "C"}
    opposite = {"N": "S", "S": "N", "E": "W", "W": "E"}
    root = ET.Element("routes")
    trips = []
    for origin, vph in layout["demand"].items():
        t = 0.0
        while True:
            t += rng.expovariate(vph / 3600)
            if t >= 3600:
                break
            dests = [d for d in outs if d != origin]
            w = [3.0 if opposite.get(origin) == d else 1.0 for d in dests]
            dest = rng.choices(dests, w)[0]
            trips.append((t, f"{origin}2C", outs[dest]))
    trips.sort()
    for i, (t, a, b) in enumerate(trips):
        ET.SubElement(root, "trip", id=f"t{i}", depart=f"{t:.2f}", attrib={"from": a, "to": b})
    ET.indent(root)
    ET.ElementTree(root).write(out_dir / f"{name}.rou.xml", encoding="utf-8", xml_declaration=True)
    return len(trips)


def build_synthetic():
    for name, layout in LAYOUTS.items():
        d = C.BASE_DIR / name
        d.mkdir(parents=True, exist_ok=True)
        _netconvert(d, name, layout)
        n = _demand(d, name, layout)
        print(f"{name}: network + {n} trips/hour")


def add_pedestrians_to_resco():
    """Sidewalks everywhere, zebra crossings ONLY at the signalised junction (crossings
    guessed at small unsignalled junctions would give walkers priority and stall traffic)."""
    for name in ("cologne1", "ingolstadt1"):
        d = C.BASE_DIR / name
        orig = d / f"{name}.vehicle_only.net.xml"
        if not orig.exists():
            shutil.copy(d / f"{name}.net.xml", orig)
        tmp = d / f"{name}.guess.net.xml"
        subprocess.run(["netconvert", "-s", str(orig), "--sidewalks.guess", "--crossings.guess",
                        "--walkingareas", "-o", str(tmp), "--no-warnings"], check=True, capture_output=True)
        root = ET.parse(tmp).getroot()
        tls_nodes = {j.get("id") for j in root.iter("junction") if j.get("type") == "traffic_light"}
        con = ET.Element("connections")
        for e in root.iter("edge"):
            if e.get("function") != "crossing":
                continue
            node = e.get("id")[1:].rsplit("_c", 1)[0]
            if node in tls_nodes:
                ET.SubElement(con, "crossing", node=node, edges=e.get("crossingEdges"), priority="false",
                              width="4")
        ET.ElementTree(con).write(d / f"{name}.crossings.con.xml", encoding="utf-8", xml_declaration=True)
        subprocess.run(["netconvert", "-s", str(orig), "--sidewalks.guess", "-x", str(d / f"{name}.crossings.con.xml"),
                        "--walkingareas", "-o", str(d / f"{name}.net.xml"), "--no-warnings"],
                       check=True, capture_output=True)
        tmp.unlink()
        print(f"{name}: sidewalks + {len(con)} crossings at the signal")


if __name__ == "__main__":
    import sys
    if "--resco-only" not in sys.argv:
        build_synthetic()
    add_pedestrians_to_resco()
