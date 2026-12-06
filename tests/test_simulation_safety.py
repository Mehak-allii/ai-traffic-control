"""End-to-end in SUMO: the AI runs the junction and the safety rules hold."""
import pytest

import config as C
from controllers.baselines import FixedTime
from controllers.dqn_agent import DQNAgent
from env.traffic_env import TrafficEnv

CASES = [("city4way", "high"), ("tjunction", "normal"), ("midblock", "normal"), ("cologne1", "high")]


def run(scenario, demand, controller, **kw):
    env = TrafficEnv(scenario, demand, seed=16, duration_s=300, record_frames=True, demo_ambulance_every_s=90, **kw)
    summ = env.run(controller)
    return env, summ


@pytest.fixture(scope="module", params=CASES, ids=[c[0] for c in CASES])
def episode(request):
    sc, dem = request.param
    ag = DQNAgent.load(C.MODEL_DIR / f"dqn_{sc}.pt")
    return sc, run(sc, dem, ag)


def test_episode_runs_and_serves_traffic(episode):
    _, (env, s) = episode
    assert s["vehicles_served"] > 0 and s["avg_wait_s"] >= 0


def test_every_green_goes_through_yellow(episode):
    """No vehicle signal ever jumps from green straight to red.
    (Pedestrian crossings go walk -> don't walk, then the all-red clearance protects them.)"""
    _, (env, _) = episode
    ped = set(env.cross_links)
    states = [f["s"] for f in env.frames]
    for prev, cur in zip(states, states[1:]):
        for i, (a, b) in enumerate(zip(prev, cur)):
            if i in ped:
                continue
            assert not (a in "Gg" and b == "r"), f"link {i}: {a}->{b}"


def test_no_conflicting_greens(episode):
    """Two vehicle links that SUMO marks as foes are never both green (G) at once."""
    _, (env, _) = episode
    foes = env_foes(env)
    for f in env.frames:
        s = f["s"]
        for i, j in foes:
            assert not (s[i] == "G" and s[j] == "G"), f"links {i} and {j} both green at t={f['t']}"


def env_foes(env):
    """Pairs of controlled vehicle links that cross each other (SUMO's junction foe matrix)."""
    import sumolib
    net = sumolib.net.readNet(env.net_file, withInternal=True, withPedestrianConnections=True)
    tls = net.getTLS(env.tls_id)
    nodes = {inl.getEdge().getToNode() for inl, _, _ in tls.getConnections()}
    assert len(nodes) == 1, "test assumes one junction per signal"
    node = nodes.pop()
    n = len(env.frames[0]["s"])
    veh = [i for i in range(n) if i not in env.cross_links]
    return [(i, j) for a, i in enumerate(veh) for j in veh[a + 1:] if node.areFoes(i, j)]
