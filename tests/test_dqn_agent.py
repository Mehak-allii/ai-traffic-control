"""Trained DQN agents: load, shape checks, deterministic decisions."""
import numpy as np
import pytest
import torch

import config as C
from controllers.dqn_agent import DQNAgent

LAYOUTS = list(C.SCENARIOS)


@pytest.fixture(scope="module", params=LAYOUTS)
def agent(request):
    return request.param, DQNAgent.load(C.MODEL_DIR / f"dqn_{request.param}.pt")


def test_agent_loads_and_is_greedy(agent):
    _, ag = agent
    assert ag.epsilon == 0.0
    assert ag.mode == "keep_switch" and ag.n_actions == 2


def test_q_values_shape_and_finite(agent):
    _, ag = agent
    obs = np.random.default_rng(0).random(ag.n_state).astype(np.float32)
    q = ag.q_values(obs)
    assert q.shape == (ag.n_actions,) and np.all(np.isfinite(q))


def test_same_state_same_decision(agent):
    _, ag = agent
    obs = np.random.default_rng(1).random(ag.n_state).astype(np.float32)
    assert len({ag.choose(obs) for _ in range(20)}) == 1


def test_decision_depends_on_state(agent):
    """Not hard-coded: across many random states the agent uses both actions."""
    _, ag = agent
    rng = np.random.default_rng(2)
    acts = {ag.choose(rng.random(ag.n_state).astype(np.float32) * 3) for _ in range(400)}
    assert acts == {0, 1}


def test_wrong_state_size_rejected(agent):
    _, ag = agent
    with pytest.raises((RuntimeError, ValueError)):
        ag.q_values(np.zeros(ag.n_state + 3, dtype=np.float32))
