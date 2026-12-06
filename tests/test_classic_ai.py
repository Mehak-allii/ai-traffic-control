"""Search, CSP and optimisation on the queue model."""
import pytest

import config as C
from search_opt import csp as CSP
from search_opt.model import evaluate_plan, load_junction
from search_opt.optimize import genetic_algorithm, hill_climbing
from search_opt.search import ALGORITHMS, astar, bfs, greedy_first_search

LAYOUTS = ["city4way", "tjunction", "oneway", "cologne1"]


@pytest.mark.parametrize("scenario", LAYOUTS)
def test_all_searches_find_a_plan(scenario):
    j = load_junction(scenario)
    q0 = tuple([18.0, 6.0, 12.0, 4.0][: len(j.approaches)])
    for name, f in ALGORITHMS.items():
        r = f(j, 0, q0)
        if name == "DFS" and j.n_phases > 4:
            # uninformed DFS may hit its 60k-node budget on big junctions: it must stop cleanly
            assert r.found or (r.expanded > 0 and r.plan == [])
            continue
        assert r.found and r.plan, name


@pytest.mark.parametrize("scenario", LAYOUTS)
def test_astar_is_cheapest_and_expands_fewer_than_bfs(scenario):
    j = load_junction(scenario)
    q0 = tuple([18.0, 6.0, 12.0, 4.0][: len(j.approaches)])
    a, g, b = astar(j, 0, q0), greedy_first_search(j, 0, q0), bfs(j, 0, q0)
    assert a.cost <= g.cost + 1e-6 and (not b.found or a.cost <= b.cost + 1e-6)
    assert a.expanded <= b.expanded


def test_empty_junction_boundary():
    j = load_junction("city4way")
    r = astar(j, 0, tuple(0.0 for _ in j.approaches))
    # nothing queued: the planner still finds a short plan (new arrivals keep coming)
    assert r.found and len(r.plan) <= j.n_phases


@pytest.mark.parametrize("scenario", LAYOUTS)
def test_csp_plan_satisfies_every_constraint(scenario):
    j = load_junction(scenario)
    plan, _ = CSP.solve(j)
    assert plan is not None and CSP.check(j, plan)


@pytest.mark.parametrize("scenario", ["city4way", "cologne1"])
def test_optimisers_improve_on_default_and_stay_valid(scenario):
    j = load_junction(scenario)
    default = evaluate_plan(j, CSP.repair(j, [C.FIXED_GREEN_S] * j.n_phases))
    hc_plan, hc, _ = hill_climbing(j)
    ga_plan, ga, _ = genetic_algorithm(j, generations=15)
    assert hc <= default + 1e-9 and ga <= default + 1e-9
    assert CSP.check(j, hc_plan, verbose=True)["min/max green"]
    assert CSP.check(j, ga_plan, verbose=True)["min/max green"]


def test_optimiser_is_reproducible():
    j = load_junction("city4way")
    assert genetic_algorithm(j, generations=8, seed=3)[0] == genetic_algorithm(j, generations=8, seed=3)[0]
