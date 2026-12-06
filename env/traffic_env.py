"""
TrafficEnv – our own TraCI wrapper around a single SUMO intersection.

Responsibilities
  * start / step / close SUMO
  * read the traffic state (per incoming lane counts, queues, speeds, waits)
  * apply a controller's chosen green phase SAFELY through the SignalGuard:
        yellow + all-red clearance, min/max green, anti-starvation (fairness)
        and ambulance priority
  * compute the reward used by the DQN
  * record metrics, step logs and (optionally) animation frames
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
import sys
import uuid
from dataclasses import dataclass, field

import numpy as np

import config as C
from env.demand import build_routes

if "SUMO_HOME" not in os.environ:
    try:
        import sumo  # pip package eclipse-sumo

        os.environ["SUMO_HOME"] = sumo.SUMO_HOME
    except ImportError:
        pass
import sumolib  # noqa: E402


def sumo_diagnosis(binary: str) -> str:
    """Run `sumo --version` and return what went wrong, for a readable error in the app."""
    import subprocess
    try:
        r = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=20)
    except FileNotFoundError:
        return f"SUMO binary not found at {binary}. Install it with: pip install eclipse-sumo"
    except Exception as e:  # noqa: BLE001
        return f"Running {binary} failed: {e}"
    if r.returncode == 0:
        return "SUMO itself runs, so check the network/route files."
    err = (r.stderr or r.stdout or "").strip().splitlines()
    hint = " On Linux/Streamlit Cloud add packages.txt (libgl1, libx11-6, libxext6, libxrender1)." if "lib" in " ".join(err) else ""
    return "SUMO error: " + (err[-1] if err else f"exit code {r.returncode}") + hint
import traci  # noqa: E402
import traci.constants as tc  # noqa: E402

VEH_VARS = [
    tc.VAR_POSITION,
    tc.VAR_ANGLE,
    tc.VAR_SPEED,
    tc.VAR_LANE_ID,
    tc.VAR_WAITING_TIME,
    tc.VAR_TYPE,
    tc.VAR_LANEPOSITION,
]
PED_VARS = [tc.VAR_POSITION, tc.VAR_ANGLE, tc.VAR_SPEED, tc.VAR_ROAD_ID]
LANE_VARS = [tc.LAST_STEP_VEHICLE_NUMBER, tc.LAST_STEP_VEHICLE_HALTING_NUMBER, tc.LAST_STEP_MEAN_SPEED]

TYPE_CODES = {"car": 0, "motorbike": 1, "truck": 2, "bus": 3, "van": 4, "ambulance": 5}


@dataclass
class Decision:
    """What happened at one decision point (shown in the dashboard)."""
    requested: int
    applied: int
    reason: str  # "controller" | "min-green" | "max-green" | "fairness" | "ambulance"


@dataclass
class EpisodeMetrics:
    total_halted_s: float = 0.0          # vehicle-seconds stopped on approaches
    arrived: int = 0
    travel_times: list = field(default_factory=list)
    max_wait_per_vehicle: dict = field(default_factory=dict)
    amb_wait: dict = field(default_factory=dict)       # ambulance id -> stopped seconds
    amb_travel: list = field(default_factory=list)
    overrides: dict = field(default_factory=lambda: {"fairness": 0, "ambulance": 0, "max-green": 0, "unblock": 0,
                                                     "pedestrian": 0})
    ped_wait: dict = field(default_factory=dict)          # person id -> seconds waited at the kerb
    peds_arrived: int = 0
    switches: int = 0
    clearance_s: list = field(default_factory=list)

    def summary(self) -> dict:
        waits = np.array(list(self.max_wait_per_vehicle.values()) or [0.0])
        tt = np.array(self.travel_times or [0.0])
        return {
            "vehicles_served": self.arrived,
            "avg_travel_time_s": float(tt.mean()),
            "avg_wait_s": float(self.total_halted_s / max(1, len(self.max_wait_per_vehicle))),
            "p95_wait_s": float(np.percentile(waits, 95)),
            "max_wait_s": float(waits.max()),
            "amb_avg_stopped_s": float(np.mean(list(self.amb_wait.values()))) if self.amb_wait else 0.0,
            "amb_avg_travel_s": float(np.mean(self.amb_travel)) if self.amb_travel else 0.0,
            "fairness_overrides": self.overrides["fairness"],
            "ambulance_overrides": self.overrides["ambulance"],
            "unblock_overrides": self.overrides["unblock"],
            "pedestrian_overrides": self.overrides["pedestrian"],
            "peds_served": self.peds_arrived,
            "ped_avg_wait_s": float(np.mean(list(self.ped_wait.values()))) if self.ped_wait else 0.0,
            "ped_max_wait_s": float(max(self.ped_wait.values())) if self.ped_wait else 0.0,
            "phase_switches": self.switches,
            "avg_all_red_s": float(np.mean(self.clearance_s)) if self.clearance_s else 0.0,
        }


class TrafficEnv:
    def __init__(
        self,
        scenario: str = "cologne1",
        demand: str = "normal",
        seed: int = 1,
        fairness: bool = True,
        ambulance_priority: bool = True,
        duration_s: int | None = None,
        record_frames: bool = False,
        log_steps: bool = False,
        gui: bool = False,
        demo_ambulance_every_s: int | None = None,
        warmup_s: int = 0,
        protected_turns: bool | None = None,
    ):
        self.protected_turns = C.PROTECTED_TURNS_ONLY if protected_turns is None else protected_turns
        self.warmup_s = warmup_s
        self.demo_ambulance_every_s = demo_ambulance_every_s
        self.scenario, self.demand, self.seed = scenario, demand, seed
        self.fairness, self.ambulance_priority = fairness, ambulance_priority
        self.record_frames, self.log_steps, self.gui = record_frames, log_steps, gui
        sc = C.SCENARIOS[scenario]
        self.begin = sc["begin"]
        self.end = sc["end"] if duration_s is None else min(sc["end"], sc["begin"] + duration_s + warmup_s)
        self.net_file = str(C.BASE_DIR / scenario / f"{scenario}.net.xml")
        self.label = f"{scenario}-{uuid.uuid4().hex[:8]}"
        self.conn = None
        self._read_static_network()

    # ------------------------------------------------------------------ setup
    def _read_static_network(self):
        """Read the traffic-light program and lane topology once with sumolib."""
        net = sumolib.net.readNet(self.net_file, withPrograms=True, withPedestrianConnections=True,
                                  withInternal=True)
        tls = net.getTrafficLights()
        assert len(tls) == 1, "This environment controls exactly one intersection"
        self.tls = tls[0]
        self.tls_id = self.tls.getID()
        program = list(self.tls.getPrograms().values())[0]

        # link index -> (incoming lane, outgoing lane) for VEHICLES; crossing links separately
        crossing_edges = {}
        for e in ET.parse(self.net_file).getroot().iter("edge"):
            if e.get("function") == "crossing":
                crossing_edges[e.get("id")] = set(e.get("crossingEdges", "").split())
        self.links, self.cross_links, self.link_dir = {}, {}, {}
        for in_lane, out_lane, idx in self.tls.getConnections():
            oe, ie = out_lane.getEdge(), in_lane.getEdge()
            if oe.getFunction() == "crossing":
                self.cross_links[idx] = oe.getID()
            elif ie.getFunction() in ("walkingarea", "crossing") or not in_lane.allows("passenger") and \
                    not in_lane.allows("bus"):
                continue
            else:
                self.links[idx] = (in_lane.getID(), out_lane.getID())
                d = [c.getDirection() for c in in_lane.getOutgoing() if c.getToLane().getID() == out_lane.getID()]
                self.link_dir[idx] = d[0] if d else "s"
        self.crossings = sorted(set(self.cross_links.values()))
        self.crossing_edges = {c: crossing_edges.get(c, set()) for c in self.crossings}
        self.crossing_width = {c: net.getEdge(c).getLanes()[0].getWidth() for c in self.crossings}
        # walking area a pedestrian waits on before stepping onto each crossing
        self.cross_from_wa = {}
        for in_lane, out_lane, idx in self.tls.getConnections():
            if idx in self.cross_links:
                self.cross_from_wa.setdefault(in_lane.getEdge().getID(), set()).add(out_lane.getEdge().getID())
        n_links = max(list(self.links) + list(self.cross_links)) + 1

        # Green phases = vehicle states of the program (no yellow, at least one green),
        # then walk signals are added by our own rule (see _with_pedestrians)
        raw = []
        for ph in program.getPhases():
            st = list(ph.state.ljust(n_links, "r"))
            for i in range(len(st)):
                if i not in self.links:
                    st[i] = "r"
            s = "".join(st).replace("s", "r")   # 'stop-then-go' links are treated as red
            if "y" not in s.lower() and any(ch in "Gg" for ch in s) and s not in raw:
                raw.append(s)
        if self.protected_turns:
            # protected LEFT turns: a left turn never waits inside the junction for a gap in
            # oncoming traffic; where no phase already protects it, it gets its own arrow phase
            left = {i for i, d in self.link_dir.items() if d in ("l", "L", "t")}
            base = ["".join("r" if (ch == "g" and i in left) else ch for i, ch in enumerate(s)) for s in raw]
            extra = []
            for s in raw:
                unc = [i for i, ch in enumerate(s) if ch == "g" and i in left
                       and not any(b[i] == "G" for b in base + extra)]
                if unc:
                    extra.append("".join("G" if i in unc else "r" for i in range(n_links)))
            raw = []
            for s in base + extra:
                if any(ch in "Gg" for ch in s) and s not in raw:
                    raw.append(s)
        veh_states = raw
        self.green_states = [self._with_pedestrians(s) for s in veh_states]
        # a crossing that no vehicle phase can serve gets an exclusive pedestrian phase
        if self.crossings and any(all(gs[i] != "G" for gs in self.green_states) for i in self.cross_links):
            self.green_states.append(self._with_pedestrians("r" * n_links))
        self.n_phases = len(self.green_states)
        self.phase_crossings = [[self.cross_links[i] for i in self.cross_links if gs[i] == "G"]
                                for gs in self.green_states]
        self.in_lanes = sorted({v[0] for v in self.links.values()})
        self.out_lanes = sorted({v[1] for v in self.links.values()})
        self.lane_len = {l: net.getLane(l).getLength() for l in self.in_lanes}
        self.lane_speed = {l: net.getLane(l).getSpeed() for l in self.in_lanes}

        # which incoming lanes / links does each green phase serve?
        self.phase_lanes = []
        self.phase_links = []
        for s in self.green_states:
            idxs = [i for i, ch in enumerate(s) if ch in "Gg" and i in self.links]
            self.phase_links.append(idxs)
            self.phase_lanes.append(sorted({self.links[i][0] for i in idxs}))

        # for each incoming lane: phases that give it a PROTECTED green ('G'),
        # and phases that let it move at all ('G' or permissive 'g')
        self.lane_protected = {l: [] for l in self.in_lanes}
        self.lane_any = {l: [] for l in self.in_lanes}
        for p, st in enumerate(self.green_states):
            for i, (a, _) in self.links.items():
                if st[i] == "G" and p not in self.lane_protected[a]:
                    self.lane_protected[a].append(p)
                if st[i] in "Gg" and p not in self.lane_any[a]:
                    self.lane_any[a].append(p)

        # group incoming lanes into approaches (edges) for fairness reporting
        self.approaches = sorted({l.rsplit("_", 1)[0] for l in self.in_lanes})

        # Detection zone: like a real 150 m road sensor, each approach is watched
        # from the stop line back DETECTION_M metres – across road-segment joins –
        # so a queue that spills past a short segment is still counted.
        # zone[lane] = (approach, offset-to-stop-line, own in-lane or None, lane length)
        self.zone = {}
        for l in self.in_lanes:
            self.zone[l] = (l.rsplit("_", 1)[0], 0.0, l, net.getLane(l).getLength())
        blocked = set(self.out_lanes)
        for ap in self.approaches:
            frontier = [(net.getEdge(ap), 0.0)]
            seen = {ap}
            while frontier:
                edge, off = frontier.pop()
                noff = off + edge.getLength()
                if noff >= C.DETECTION_M:
                    continue
                for prev in edge.getIncoming():
                    if prev.getID() in seen or prev.getFunction() == "internal":
                        continue
                    seen.add(prev.getID())
                    for ln in prev.getLanes():
                        if ln.getID() not in self.zone and ln.getID() not in blocked:
                            self.zone[ln.getID()] = (ap, noff, None, ln.getLength())
                    frontier.append((prev, noff))
        self.phase_approaches = [sorted({l.rsplit("_", 1)[0] for l in lanes}) for lanes in self.phase_lanes]
        self.n_state = (len(self.in_lanes) * 4 + len(self.approaches) * 2 + self.n_phases * 5 + 3
                        + len(self.crossings) * 2)

    def _with_pedestrians(self, s: str) -> str:
        """Walk-signal rule: a crossing is green when no vehicle entering from the road it
        crosses has green. Vehicles turning INTO that road then get a yielding green ('g'),
        so they must give way to people on the crossing – as at real signals. Straight-on
        traffic keeps its priority (a 'g' would also make it yield to other vehicles)."""
        st = list(s)
        edge = lambda lane: lane.rsplit("_", 1)[0]
        for idx, cid in self.cross_links.items():
            E = self.crossing_edges[cid]
            # blocked by traffic entering FROM the crossed road, or driving straight INTO it
            # (straight-on traffic keeps priority, so walkers must wait for it)
            blocked = any(st[i] in "Gg" and (edge(a) in E or (edge(b) in E and self.link_dir.get(i, "s") == "s"))
                          for i, (a, b) in self.links.items())
            st[idx] = "r" if blocked or not E else "G"
        for idx, cid in self.cross_links.items():
            if st[idx] == "G":
                E = self.crossing_edges[cid]
                for i, (_, b) in self.links.items():
                    if st[i] == "G" and edge(b) in E and self.link_dir.get(i, "s") != "s":
                        st[i] = "g"          # turning traffic yields to people on the crossing
        return "".join(st)

    def _yellow_state(self, a: str, b: str) -> str:
        out = []
        for i, (ca, cb) in enumerate(zip(a, b)):
            if ca in "Gg" and cb not in "Gg":
                out.append("r" if i in self.cross_links else "y")   # walk signal goes straight to red
            else:
                out.append(ca)
        return "".join(out)

    def _allred_state(self, a: str, b: str) -> str:
        return "".join(ca if (ca in "Gg" and cb in "Gg") else "r" for ca, cb in zip(a, b))

    # ------------------------------------------------------------------ run
    def reset(self):
        self.close()
        routes = build_routes(self.scenario, self.demand, self.seed,
                              demo_ambulance_every_s=self.demo_ambulance_every_s)
        binary = sumolib.checkBinary("sumo-gui" if self.gui else "sumo")
        cmd = [
            binary, "-n", self.net_file, "-r", str(routes),
            "-b", str(self.begin), "-e", str(self.end + 1),
            "--seed", str(self.seed), "--no-step-log", "true", "--no-warnings", "true",
            "--time-to-teleport", "300", "--waiting-time-memory", "1000",
            "--collision.action", "warn", "--ignore-route-errors", "true",
        ]
        try:
            traci.start(cmd, label=self.label, verbose=False)
        except Exception as e:
            raise RuntimeError(f"SUMO did not start ({e}). {sumo_diagnosis(binary)}") from None
        self.conn = traci.getConnection(self.label)
        for l in self.in_lanes + self.out_lanes:
            self.conn.lane.subscribe(l, LANE_VARS)
        # internal "via" lanes inside the junction box, per signal link
        self.link_via = {}
        for idx, links in enumerate(self.conn.trafficlight.getControlledLinks(self.tls_id)):
            self.link_via[idx] = [v for _, _, v in links if v]
        self._via_set = {v for vs in self.link_via.values() for v in vs}

        self.t = self.begin
        self.cur = 0
        self.green_target = float(C.MIN_GREEN_S)                      # index of current green phase
        self.green_elapsed = 0
        self.phase_last_served = [self.begin] * self.n_phases
        self.conn.trafficlight.setRedYellowGreenState(self.tls_id, self.green_states[0])
        self.metrics = EpisodeMetrics()
        self.depart_time = {}
        self.veh = {}
        self.frames = []
        self.step_log = []
        self.events = []                  # ambulance / fairness events for the UI
        self.decisions = []
        self.last_reason = "controller"
        self._vid_map = {}
        self._amb_seen = set()
        self._amb_first = {}
        self._ap_lanes = {ap: [l for l in self.in_lanes if l.rsplit("_", 1)[0] == ap] for ap in self.approaches}
        self._stuck = {l: 0 for l in self.in_lanes}     # seconds the front car has not moved on green
        self._zone_dist = {}
        self._routes = {}
        self.ped = {}
        self._ped_next = {}                   # (person, walking area) -> crossing it waits for
        self._ped_wait_now = {}               # person -> consecutive seconds waiting at the kerb
        self._cross_stats = {c: [0, 0.0] for c in self.crossings}   # waiting count, oldest wait
        self._advance(1)
        return self.observe()

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def done(self) -> bool:
        return self.t >= self.end

    # ------------------------------------------------------------- sim step
    def _advance(self, seconds: int, state: str | None = None):
        if state is not None:
            self.conn.trafficlight.setRedYellowGreenState(self.tls_id, state)
        for _ in range(seconds):
            if self.t >= self.end:
                break
            self.conn.simulationStep()
            self.t = int(round(self.conn.simulation.getTime()))
            for vid in self.conn.simulation.getDepartedIDList():
                self.conn.vehicle.subscribe(vid, VEH_VARS)
                self.depart_time[vid] = self.t
                self._routes[vid] = set(self.conn.vehicle.getRoute(vid))
            for vid in self.conn.simulation.getArrivedIDList():
                if vid in self.depart_time:
                    tt = self.t - self.depart_time.pop(vid)
                    self.metrics.arrived += 1
                    self.metrics.travel_times.append(tt)
                    if vid.startswith("ambulance"):
                        self.metrics.amb_travel.append(tt)
            if self.crossings:
                for pid in self.conn.simulation.getDepartedPersonIDList():
                    self.conn.person.subscribe(pid, PED_VARS)
                self.metrics.peds_arrived += len(self.conn.simulation.getArrivedPersonIDList())
                self.ped = self.conn.person.getAllSubscriptionResults()
                self._collect_peds()
            self.veh = self.conn.vehicle.getAllSubscriptionResults()
            self.lane = self.conn.lane.getAllSubscriptionResults()
            self._collect_step()

    def _collect_step(self):
        """Per simulated second: detection-zone statistics, metrics and blocked-lane check."""
        st = {l: {"count": 0, "halted": 0, "speed_sum": 0.0, "max_wait": 0.0, "head": None, "flowing": 0}
              for l in self.in_lanes}
        up = {ap: {"count": 0, "halted": 0, "max_wait": 0.0} for ap in self.approaches}
        halted = 0
        dist_of = {}
        for vid, v in self.veh.items():
            z = self.zone.get(v[tc.VAR_LANE_ID])
            if z is None:
                continue
            ap, off, inl, ln_len = z
            dist = off + ln_len - v[tc.VAR_LANEPOSITION]
            if dist > C.DETECTION_M:
                continue
            if inl is None and ap not in self._routes.get(vid, (ap,)):
                continue          # on a feeder road but not heading to this junction
            dist_of[vid] = (ap, dist)
            stopped = v[tc.VAR_SPEED] < 0.1
            w = v[tc.VAR_WAITING_TIME]
            if inl is not None:
                d = st[inl]
                d["count"] += 1
                d["speed_sum"] += v[tc.VAR_SPEED]
                d["max_wait"] = max(d["max_wait"], w)
                if stopped:
                    d["halted"] += 1
                elif dist < 40 and v[tc.VAR_SPEED] > 1.5:
                    d["flowing"] += 1             # vehicles discharging over the stop line
                if d["head"] is None or v[tc.VAR_LANEPOSITION] > self.veh[d["head"]][tc.VAR_LANEPOSITION]:
                    d["head"] = vid
            else:
                u = up[ap]
                u["count"] += 1
                u["max_wait"] = max(u["max_wait"], w)
                if stopped:
                    u["halted"] += 1
            if stopped:
                halted += 1
                if vid.startswith("ambulance"):
                    self.metrics.amb_wait[vid] = self.metrics.amb_wait.get(vid, 0) + 1
            self.metrics.max_wait_per_vehicle[vid] = max(self.metrics.max_wait_per_vehicle.get(vid, 0.0), w)
        for l, d in st.items():
            d["speed"] = d["speed_sum"] / d["count"] if d["count"] else self.lane_speed[l]
        self._stats, self._up, self._zone_dist = st, up, dist_of
        self.metrics.total_halted_s += halted

        # blocked-lane check: front car stopped at the stop line although the lane has green
        cur_state = self.green_states[self.cur] if not getattr(self, "_clearing", False) else ""
        for l, d in st.items():
            h = d["head"]
            green = cur_state and any(cur_state[i] in "Gg" for i, (a, _) in self.links.items() if a == l)
            if green and h is not None and self.veh[h][tc.VAR_SPEED] < 0.1 \
                    and self.zone[l][3] - self.veh[h][tc.VAR_LANEPOSITION] < 6:
                self._stuck[l] += 1
            else:
                self._stuck[l] = 0

        if self.record_frames and self.t - self.begin >= self.warmup_s:
            self.frames.append(self._frame())

    def _collect_peds(self):
        cs = {c: [0, 0.0] for c in self.crossings}
        now = {}
        for pid, p in self.ped.items():
            road = p[tc.VAR_ROAD_ID]
            if road in self.cross_from_wa and p[tc.VAR_SPEED] < 0.1:
                key = (pid, road)
                if key not in self._ped_next:
                    try:
                        self._ped_next[key] = self.conn.person.getNextEdge(pid)
                    except Exception:
                        self._ped_next[key] = ""
                cid = self._ped_next[key]
                if cid in cs:
                    w = self._ped_wait_now.get(pid, 0) + 1
                    now[pid] = w
                    cs[cid][0] += 1
                    cs[cid][1] = max(cs[cid][1], w)
                    self.metrics.ped_wait[pid] = self.metrics.ped_wait.get(pid, 0) + 1
        self._ped_wait_now = now
        self._cross_stats = cs

    def peds_waiting(self):
        return sum(n for n, _ in self._cross_stats.values())

    def _vid_num(self, vid):
        if not hasattr(self, "_vid_map"):
            self._vid_map = {}
        return self._vid_map.setdefault(vid, len(self._vid_map))

    def _frame(self):
        state = self.conn.trafficlight.getRedYellowGreenState(self.tls_id)
        vs = []
        for vid, v in self.veh.items():
            x, y = v[tc.VAR_POSITION]
            vs.append([
                self._vid_num(vid),
                round(x, 1), round(y, 1), round(v[tc.VAR_ANGLE], 0),
                TYPE_CODES.get(v[tc.VAR_TYPE], 0),
                (2 if v[tc.VAR_LANE_ID] in self._via_set else 1) if v[tc.VAR_SPEED] < 0.1 else 0,
            ])
        q = [sum(self._stats[l]["halted"] for l in lanes) + self._up[ap]["halted"]
             for ap, lanes in self._ap_lanes.items()]
        ps = [[self._vid_num("p_" + pid), round(p[tc.VAR_POSITION][0], 1), round(p[tc.VAR_POSITION][1], 1),
               round(p[tc.VAR_ANGLE], 0), 1 if p[tc.VAR_SPEED] < 0.1 else 0] for pid, p in self.ped.items()]
        return {"t": self.t - self.begin, "s": state, "v": vs, "q": q, "r": self.last_reason, "p": self.cur,
                "c": 1 if getattr(self, "_clearing", False) else 0, "w": ps,
                "pw": self.peds_waiting()}

    # ---------------------------------------------------------- perception
    def lane_stats(self):
        """Per incoming lane, within the detection zone: count, halted, mean speed, oldest wait."""
        return self._stats

    def approach_halted(self, ap):
        """Stopped vehicles on a whole approach: its lanes plus the upstream part of the zone."""
        return sum(self._stats[l]["halted"] for l in self._ap_lanes[ap]) + self._up[ap]["halted"]

    def phase_wait(self, stats=None):
        """Oldest wait among the lanes each phase serves."""
        stats = stats or self.lane_stats()
        return [max([stats[l]["max_wait"] for l in lanes] or [0.0]) for lanes in self.phase_lanes]

    def phase_pressure(self):
        """Max-Pressure: queue on incoming minus queue on outgoing, per phase."""
        q = {l: self.lane.get(l, {}).get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0) for l in self.out_lanes}
        q.update({l: self._stats[l]["halted"] for l in self.in_lanes})
        pres = []
        for p, idxs in enumerate(self.phase_links):
            val = sum(q[self.links[i][0]] - q[self.links[i][1]] for i in idxs)
            val += sum(self._up[ap]["halted"] for ap in self.phase_approaches[p])   # queue spilling upstream
            val += C.PED_WEIGHT * sum(self._cross_stats[c][0] for c in self.phase_crossings[p])  # people waiting
            pres.append(val)
        return pres

    def emergency_request(self):
        """Return (phase index, vehicle id, distance) for the nearest ambulance approaching."""
        best = None
        for vid, v in self.veh.items():
            if v[tc.VAR_TYPE] != "ambulance":
                continue
            if vid not in self._zone_dist:
                continue
            ap, dist = self._zone_dist[vid]
            if dist > C.EMERGENCY_DETECT_M:
                continue
            # priority is capped per ambulance: if it is still waiting after
            # EMERGENCY_MAX_PRIORITY_S (e.g. physically blocked), normal control resumes
            first = self._amb_first.setdefault(vid, self.t)
            if self.t - first > C.EMERGENCY_MAX_PRIORITY_S:
                continue
            # find the link that continues on the ambulance's route
            route = list(self.conn.vehicle.getRoute(vid))
            nxt = route[route.index(ap) + 1] if ap in route and route.index(ap) + 1 < len(route) else None
            cand = [i for i, (a, b) in self.links.items() if a.rsplit("_", 1)[0] == ap and b.rsplit("_", 1)[0] == nxt]
            if not cand:
                cand = [i for i, (a, _) in self.links.items() if a.rsplit("_", 1)[0] == ap]
            # prefer phases where the ambulance's movement is PROTECTED ('G'), not just
            # permitted ('g' = must give way to oncoming traffic, which could block it)
            protected = [p for p, st in enumerate(self.green_states) if any(st[i] == "G" for i in cand)]
            permitted = [p for p, idxs in enumerate(self.phase_links) if any(i in idxs for i in cand)]
            phases = protected or permitted
            if not phases:
                continue
            # prefer staying in the current phase if it already serves the ambulance
            ph = self.cur if self.cur in phases else phases[0]
            if best is None or dist < best[2]:
                best = (ph, vid, dist)
        return best

    def _movement_phases(self, lane):
        """Phases that let the FIRST vehicle in the queue on `lane` (the one everyone
        behind it is waiting for) make its movement – protected ('G') if possible,
        because a permissive left ('g') must give way and can starve forever."""
        vid = max((v for v, d in self.veh.items() if d[tc.VAR_LANE_ID] == lane),
                  key=lambda v: self.veh[v][tc.VAR_LANEPOSITION], default=None)
        cand = []
        if vid is not None:
            route = self.conn.vehicle.getRoute(vid)
            ri = self.conn.vehicle.getRouteIndex(vid)
            nxt = route[ri + 1] if ri + 1 < len(route) else None
            cand = [i for i, (a, b) in self.links.items() if a == lane and b.rsplit("_", 1)[0] == nxt]
        if not cand:
            return self.lane_protected[lane] or self.lane_any[lane]
        prot = [p for p, st in enumerate(self.green_states) if any(st[i] == "G" for i in cand)]
        anyp = [p for p, st in enumerate(self.green_states) if any(st[i] in "Gg" for i in cand)]
        return prot or anyp or self.lane_any[lane]

    def observe(self) -> np.ndarray:
        stats = self.lane_stats()
        f = []
        for l in self.in_lanes:
            s = stats[l]
            cap = max(1.0, min(self.lane_len[l], C.DETECTION_M) / 7.5)
            f += [s["count"] / cap, s["halted"] / cap, s["speed"] / max(1.0, self.lane_speed[l]),
                  min(1.5, s["max_wait"] / C.MAX_WAIT_S)]
        for ap in self.approaches:                       # queue spilling past the last road segment
            f += [self._up[ap]["count"] / 20.0, self._up[ap]["halted"] / 20.0]
        onehot = [0.0] * self.n_phases
        onehot[self.cur] = 1.0
        emerg = [0.0] * self.n_phases
        req = self.emergency_request()
        if req:
            emerg[req[0]] = 1.0
        pres = self.phase_pressure()
        pw = self.phase_wait(stats)
        f += [p / 20.0 for p in pres]                              # pressure of every phase
        f += [sum(self._cross_stats[c][0] for c in self.phase_crossings[p]) / 10.0 for p in range(self.n_phases)]
        for c in self.crossings:                                   # pedestrians at each crossing
            n, w = self._cross_stats[c]
            f += [n / 10.0, min(1.5, w / C.MAX_PED_WAIT_S)]
        f += [min(1.5, w / C.MAX_WAIT_S) for w in pw]               # oldest wait each phase would serve
        f += onehot + emerg + [min(1.0, self.green_elapsed / C.MAX_GREEN_S),
                               max(0.0, self.green_target - self.green_elapsed) / C.QUEUE_GREEN_MAX_S,  # queue-clear time left
                               1.0 if self.protected_turns else 0.0]                                    # turn mode
        self._last_stats = stats
        return np.asarray(f, dtype=np.float32)

    # ------------------------------------------------------------- guard
    def guard(self, requested: int) -> Decision:
        """SignalGuard: turns a controller's wish into a safe, fair action."""
        stats = self._last_stats if hasattr(self, "_last_stats") else self.lane_stats()
        cur, el = self.cur, self.green_elapsed

        # 1. ambulance priority (highest)
        if self.ambulance_priority:
            req = self.emergency_request()
            if req:
                ph, vid, dist = req
                if vid not in self._amb_seen:
                    self._amb_seen.add(vid)
                    self.events.append({"t": self.t - self.begin, "type": "ambulance", "veh": vid, "phase": ph,
                                        "already_green": ph == cur})
                if ph == cur and el < C.MAX_GREEN_S + 30:
                    return Decision(requested, cur, "ambulance")  # hold green for it (capped)
                if ph != cur and el >= C.EMERGENCY_MIN_GREEN_S:
                    return Decision(requested, ph, "ambulance")
                if ph == cur:
                    pass  # hold cap reached: fall through to the normal rules
                else:
                    return Decision(requested, cur, "min-green")

        # 2. minimum green
        if el < C.MIN_GREEN_S:
            return Decision(requested, cur, "min-green")

        # 3. fairness / anti-starvation: every lane whose first car has waited
        #    MAX_WAIT_S gets a phase that really lets that car go (protected if possible).
        #    Lanes are checked longest-wait first; a lane already served is skipped.
        if self.fairness:
            starving = sorted((l for l in self.in_lanes if stats[l]["max_wait"] >= C.MAX_WAIT_S),
                              key=lambda l: -stats[l]["max_wait"])
            for lane in starving:
                targets = self._movement_phases(lane)
                if not targets or cur in targets:
                    continue
                ph = requested if requested in targets else max(
                    targets, key=lambda p: sum(stats[l]["halted"] for l in self.phase_lanes[p]))
                if ph != requested:
                    ap = self.approaches.index(lane.rsplit("_", 1)[0])
                    self.events.append({"t": self.t - self.begin, "type": "fairness", "phase": ph, "ap": ap,
                                        "wait": round(stats[lane]["max_wait"])})
                return Decision(requested, ph, "fairness")

        # 3b. pedestrians: nobody waits at the kerb longer than MAX_PED_WAIT_S
        if self.fairness and self.crossings:
            for cid, (n, w) in sorted(self._cross_stats.items(), key=lambda kv: -kv[1][1]):
                if w < C.MAX_PED_WAIT_S:
                    break
                if cid in self.phase_crossings[cur]:
                    continue
                targets = [p for p in range(self.n_phases) if cid in self.phase_crossings[p]]
                if not targets:
                    continue
                ph = requested if requested in targets else max(
                    targets, key=lambda p: sum(stats[l]["halted"] for l in self.phase_lanes[p]))
                if ph != requested:
                    self.events.append({"t": self.t - self.begin, "type": "pedestrian", "phase": ph,
                                        "wait": round(w), "n": n})
                return Decision(requested, ph, "pedestrian")

        # 2b. queue-clearing green: a green that started with a long queue is kept until
        #     that queue has had time to drain (≈ HEADWAY_S per car), unless the road is
        #     already empty or traffic has stopped moving (then holding would waste time).
        if C.QUEUE_CLEARING and requested != cur and el < self.green_target and self._still_discharging(cur):
            return Decision(requested, cur, "queue-clear")

        # 4. blocked lane: the front car has not moved for BLOCKED_S although its lane is
        #    green (typically a left-turner waiting for a gap, holding up everyone behind
        #    it). Give that movement a protected arrow.
        if self.fairness:
            for lane in sorted(self.in_lanes, key=lambda l: -self._stuck[l]):
                if self._stuck[lane] < C.BLOCKED_S:
                    break
                targets = self._movement_phases(lane)
                if not targets or cur in targets:
                    continue          # already protected: blocked further downstream, switching won't help
                ph = requested if requested in targets else targets[0]
                ap = self.approaches.index(lane.rsplit("_", 1)[0])
                self.events.append({"t": self.t - self.begin, "type": "unblock", "phase": ph, "ap": ap})
                self._stuck[lane] = 0
                return Decision(requested, ph, "unblock")

        # 5. maximum green
        if el >= C.MAX_GREEN_S and requested == cur:
            pres = self.phase_pressure()
            waits = self.phase_wait(stats)
            others = [p for p in range(self.n_phases) if p != cur]
            ph = max(others, key=lambda p: (pres[p], waits[p]))
            return Decision(requested, ph, "max-green")

        return Decision(requested, requested, "controller")

    def _clear_junction(self, a: str, b: str):
        """All-red until every vehicle on a movement that is ending has left the
        junction box (min ALL_RED_S, max ALL_RED_MAX_S). Movements that stay green
        in both phases keep flowing."""
        state = self._allred_state(a, b)
        ending = [i for i, (ca, cb) in enumerate(zip(a, b)) if cb not in "Gg" and i in self.links]
        vias = sorted({v for i in ending for v in self.link_via.get(i, [])})
        walks = [self.cross_links[i] for i in self.cross_links if a[i] == "G" and b[i] != "G"]
        waited = 0
        self._clearing = True
        limit = C.PED_CLEAR_MAX_S if walks else C.ALL_RED_MAX_S
        while waited < limit and not self.done():
            self._advance(1, state)
            waited += 1
            if waited >= C.ALL_RED_S and sum(self.conn.lane.getLastStepVehicleNumber(v) for v in vias) == 0 \
                    and sum(len(self.conn.edge.getLastStepPersonIDs(c)) for c in walks) == 0:
                break
        self._clearing = False
        self.metrics.clearance_s.append(waited)

    def _queue_green_target(self, phase):
        """Green time needed to drain the queue waiting for `phase` right now:
        start-up time + one headway per queued car on the busiest served lane
        (the upstream part of the zone is shared across that road's lanes)."""
        st = self._stats
        worst = 0.0
        for l in self.phase_lanes[phase]:
            ap = l.rsplit("_", 1)[0]
            q = st[l]["halted"] + self._up[ap]["halted"] / max(1, len(self._ap_lanes[ap]))
            worst = max(worst, q)
        return float(min(C.QUEUE_GREEN_MAX_S, max(C.MIN_GREEN_S, C.STARTUP_S + C.HEADWAY_S * worst)))

    def _still_discharging(self, phase):
        st = self._stats
        lanes = self.phase_lanes[phase]
        flowing = sum(st[l]["flowing"] for l in lanes)
        waiting = sum(st[l]["halted"] for l in lanes)
        return flowing > 0 and (waiting + flowing) > 1

    # ------------------------------------------------------------- step
    def step(self, requested: int):
        """Apply a requested green phase for one decision interval."""
        dec = self.guard(int(requested))
        self.last_reason = dec.reason if (dec.applied != dec.requested or dec.reason == "ambulance") else "controller"
        if dec.reason in self.metrics.overrides and dec.applied != dec.requested:
            self.metrics.overrides[dec.reason] += 1
        halted_before = self.metrics.total_halted_s
        switched = dec.applied != self.cur
        if switched:
            a, b = self.green_states[self.cur], self.green_states[dec.applied]
            self._advance(C.YELLOW_S, self._yellow_state(a, b))
            self._clear_junction(a, b)
            self.cur = dec.applied
            self.green_elapsed = 0
            self.green_target = self._queue_green_target(self.cur)
            self.metrics.switches += 1
            self.conn.trafficlight.setRedYellowGreenState(self.tls_id, self.green_states[self.cur])
        self._advance(C.DECISION_INTERVAL_S, self.green_states[self.cur])
        self.green_elapsed += C.DECISION_INTERVAL_S
        self.phase_last_served[self.cur] = self.t
        self.decisions.append(dec)

        obs = self.observe()
        reward = self._reward(halted_before, switched)
        if self.log_steps:
            self._log(dec, reward)
        return obs, reward, self.done(), dec

    def _reward(self, halted_before, switched) -> float:
        stats = self._last_stats
        halted = sum(self.approach_halted(ap) for ap in self.approaches)
        # fairness: only waits ABOVE REWARD_WAIT_FREE_S are penalised, linearly, per road
        # (a steep penalty made the agent flip to whichever side waited longest)
        fairness_cost = 0.0
        for ap in self.approaches:
            oldest = max([stats[l]["max_wait"] for l in self._ap_lanes[ap]] + [self._up[ap]["max_wait"]])
            fairness_cost += max(0.0, oldest - C.REWARD_WAIT_FREE_S) / 10.0
        for c in self.crossings:
            fairness_cost += max(0.0, self._cross_stats[c][1] - C.REWARD_WAIT_FREE_S) / 10.0
        halted += C.PED_WEIGHT * self.peds_waiting()
        amb = sum(1 for vid in self._zone_dist if vid.startswith("ambulance")
                  and self.veh[vid][tc.VAR_SPEED] < 0.1)
        r = -(C.REWARD_ALPHA * halted + C.REWARD_BETA * fairness_cost
              + C.REWARD_GAMMA * float(switched) + C.REWARD_EMERGENCY * amb)
        return r / 10.0  # keep the scale DQN-friendly

    def _log(self, dec: Decision, reward: float):
        stats = self._last_stats
        row = {"t": self.t - self.begin, "phase": self.cur, "green_elapsed": self.green_elapsed,
               "requested": dec.requested, "applied": dec.applied, "reason": dec.reason, "reward": reward}
        for ap in self.approaches:
            lanes = [l for l in self.in_lanes if l.rsplit("_", 1)[0] == ap]
            row[f"{ap}|count"] = sum(stats[l]["count"] for l in lanes)
            row[f"{ap}|halted"] = self.approach_halted(ap)
            row[f"{ap}|speed"] = float(np.mean([stats[l]["speed"] for l in lanes]))
            row[f"{ap}|max_wait"] = max([stats[l]["max_wait"] for l in lanes] + [self._up[ap]["max_wait"]])
            row[f"{ap}|count"] += self._up[ap]["count"]
        row["total_halted"] = sum(self.approach_halted(ap) for ap in self.approaches)
        row["total_count"] = sum(row[f"{ap}|count"] for ap in self.approaches)
        row["ambulance_near"] = int(self.emergency_request() is not None)
        row["peds_waiting"] = self.peds_waiting()
        self.step_log.append(row)

    # ------------------------------------------------------------- helpers
    def run(self, controller, progress=None):
        """Run a whole episode with a controller; returns metrics summary."""
        obs = self.reset()
        controller.reset(self)
        n = 0
        total = (self.end - self.begin) / C.DECISION_INTERVAL_S
        while not self.done():
            a = controller.act(self, obs)
            obs, _, _, _ = self.step(a)
            n += 1
            if progress and n % 10 == 0:
                progress(min(1.0, n / total))
        summ = self.metrics.summary()
        self.close()
        return summ
