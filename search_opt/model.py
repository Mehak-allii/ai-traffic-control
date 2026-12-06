"""
Fast queue model of one intersection, used by the classic AI modules
(search, hill climbing, genetic algorithm, CSP).

SUMO is accurate but slow; searching thousands of plans needs a model that
runs in microseconds. Each approach is a queue:
    arrivals  : lambda_a vehicles / second (measured from the scenario's demand)
    departures: while a phase is green, every approach it serves discharges at
                SAT_FLOW vehicles / second per lane.
Switching phase costs LOST_S seconds (yellow + all-red) with no departures.
Plans found with this model can then be tested for real in SUMO.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache

import sumolib

import config as C
from env.geometry import approach_names

SAT_FLOW = 0.5                       # vehicles / second / lane (≈1800 veh/h)
STARTUP_S = 2                        # start-up lost time: first cars need time to accelerate
LOST_S = C.YELLOW_S + C.ALL_RED_S + STARTUP_S   # time lost at every switch


@dataclass(frozen=True)
class Junction:
    scenario: str
    approaches: tuple        # approach edge ids
    names: tuple             # readable names (East, West, ...)
    lanes: tuple             # lanes per approach
    arrival: tuple           # vehicles / second per approach (normal demand)
    phase_serves: tuple      # per phase: tuple of approach indices it gives green to
    phase_rate: tuple        # per phase: discharge rate (veh/s) of every approach
    n_phases: int


@lru_cache(maxsize=4)
def load_junction(scenario: str) -> Junction:
    from env.traffic_env import TrafficEnv
    env = TrafficEnv(scenario)                 # static network only, SUMO not started
    aps = env.approaches
    net = sumolib.net.readNet(str(C.BASE_DIR / scenario / f"{scenario}.net.xml"))
    # count how many vehicles of the RESCO demand pass each approach
    root = ET.parse(C.BASE_DIR / scenario / f"{scenario}.rou.xml").getroot()
    counts = [0] * len(aps)
    for el in root:
        if el.tag == "trip":
            path, _ = net.getShortestPath(net.getEdge(el.get("from")), net.getEdge(el.get("to")))
            edges = [e.getID() for e in path] if path else []
        elif el.tag == "vehicle" and el.find("route") is not None:
            edges = el.find("route").get("edges").split()
        else:
            continue
        for i, ap in enumerate(aps):
            if ap in edges:
                counts[i] += 1
                break
    sc = C.SCENARIOS[scenario]
    hours = (sc["end"] - sc["begin"]) / 3600
    arrival = tuple(c / hours / 3600 for c in counts)
    lanes = tuple(len(env._ap_lanes[ap]) if hasattr(env, "_ap_lanes") else
                  len([l for l in env.in_lanes if l.rsplit("_", 1)[0] == ap]) for ap in aps)
    serves = tuple(tuple(aps.index(a) for a in pa) for pa in env.phase_approaches)
    # discharge rate = saturation flow x lanes x share of the approach's movements that are green
    rates = []
    for st in env.green_states:
        r = []
        for i, ap in enumerate(aps):
            idx = [k for k, (a, _) in env.links.items() if a.rsplit("_", 1)[0] == ap]
            share = sum(1 for k in idx if st[k] == "G") + 0.5 * sum(1 for k in idx if st[k] == "g")
            r.append(SAT_FLOW * lanes[i] * share / max(1, len(idx)))
        rates.append(tuple(r))
    names = approach_names(scenario)
    return Junction(scenario, tuple(aps), tuple(names[a] for a in aps), lanes, arrival, serves,
                    tuple(rates), env.n_phases)


def serve(j: Junction, queues: tuple, phase: int, green_s: float, demand: float = 1.0, switched: bool = True):
    """Advance the model: optional lost time, then `green_s` seconds of `phase`.
    Returns (new queues, vehicle-seconds of waiting accumulated)."""
    q = list(queues)
    cost = 0.0
    lost = LOST_S if switched else 0
    for i in range(len(q)):                         # lost time: everyone waits, arrivals continue
        add = j.arrival[i] * demand * lost
        cost += (q[i] + add / 2) * lost
        q[i] += add
    for i in range(len(q)):
        lam = j.arrival[i] * demand
        out = j.phase_rate[phase][i]
        net_rate = lam - out
        if net_rate >= 0 or q[i] + net_rate * green_s >= 0:
            end = q[i] + net_rate * green_s
            cost += (q[i] + end) / 2 * green_s
            q[i] = end
        else:                                        # queue empties part-way through the green
            t0 = q[i] / -net_rate
            cost += q[i] / 2 * t0
            q[i] = 0.0
    return tuple(q), cost


def evaluate_plan(j: Junction, greens, demand: float = 1.0, horizon_s: int = 3600):
    """Average waiting (s/vehicle) of a fixed-time plan cycling through all phases."""
    q = tuple(0.0 for _ in j.approaches)
    total, t, p = 0.0, 0.0, 0
    while t < horizon_s:
        q, c = serve(j, q, p, greens[p], demand, switched=True)
        total += c
        t += greens[p] + LOST_S
        p = (p + 1) % j.n_phases
    vehicles = sum(j.arrival) * demand * horizon_s
    return total / max(1.0, vehicles)
