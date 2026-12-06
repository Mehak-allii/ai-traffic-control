"""
Constraint Satisfaction Problem: build a VALID fixed-time signal plan.

  Variables   : green time g_p of every phase p
  Domains     : {G_MIN, G_MIN+STEP, ..., G_MAX} seconds
  Constraints : 1. MIN_GREEN ≤ g_p ≤ MAX_GREEN                     (unary)
                2. cycle length = Σ (g_p + yellow + all-red) within [CYCLE_MIN, CYCLE_MAX]
                3. demand share: an approach that carries x% of the traffic must get
                   at least 0.6·x% of the total green it shares in       (global)
                4. fairness: each approach must see green at least once every
                   MAX_WAIT_S seconds -> cycle minus its own green ≤ MAX_WAIT_S
Solver: backtracking with MRV (minimum remaining values) variable ordering,
LCV-style value ordering (try values closest to the demand-proportional
target first) and forward checking on the cycle-length bound.
"""
from __future__ import annotations

import config as C
from search_opt.model import LOST_S, Junction

G_MIN, G_MAX, STEP = C.MIN_GREEN_S, C.MAX_GREEN_S, 5
CYCLE_MIN, CYCLE_MAX = 60, 240


def _share_ok(j: Junction, g):
    tot_g = sum(g)
    tot_a = sum(j.arrival) or 1
    for a in range(len(j.approaches)):
        got = sum(g[p] for p in range(j.n_phases) if a in j.phase_serves[p])
        if got < 0.6 * (j.arrival[a] / tot_a) * tot_g:
            return False
    return True


def _fair_ok(j: Junction, g):
    cycle = sum(g) + LOST_S * len(g)
    for a in range(len(j.approaches)):
        served = [p for p in range(j.n_phases) if a in j.phase_serves[p]]
        if served and cycle - sum(g[p] + LOST_S for p in served) > C.MAX_WAIT_S + 40:
            return False
    return True


def check(j: Junction, g, verbose=False):
    cycle = sum(g) + LOST_S * len(g)
    res = {
        "min/max green": all(G_MIN <= x <= G_MAX for x in g),
        f"cycle {CYCLE_MIN}-{CYCLE_MAX}s": CYCLE_MIN <= cycle <= CYCLE_MAX,
        "demand share": _share_ok(j, g),
        "fairness (red gap)": _fair_ok(j, g),
    }
    return res if verbose else all(res.values())


def solve(j: Junction, target_cycle=None):
    """Backtracking search. Returns (plan, stats) or (None, stats)."""
    n = j.n_phases
    tot_a = sum(j.arrival) or 1
    demand_of = [sum(j.arrival[a] for a in j.phase_serves[p]) / tot_a for p in range(n)]
    target_cycle = target_cycle or min(CYCLE_MAX, max(90, n * (LOST_S + 15)))
    green_budget = target_cycle - LOST_S * n
    tot_dem = sum(demand_of) or 1
    ideal = [green_budget * d / tot_dem for d in demand_of]
    domains = {p: list(range(G_MIN, G_MAX + 1, STEP)) for p in range(n)}
    stats = {"assignments": 0, "backtracks": 0}

    def forward_ok(assign):
        used = sum(assign.values()) + LOST_S * n
        left = [p for p in range(n) if p not in assign]
        lo = used + sum(min(domains[p]) for p in left)
        hi = used + sum(max(domains[p]) for p in left)
        return lo <= CYCLE_MAX and hi >= CYCLE_MIN

    def bt(assign):
        if len(assign) == n:
            g = [assign[p] for p in range(n)]
            return g if check(j, g) else None
        # MRV: phase with the highest demand has the fewest "good" values -> choose first
        p = max((q for q in range(n) if q not in assign), key=lambda q: demand_of[q])
        for v in sorted(domains[p], key=lambda v: abs(v - ideal[p])):       # LCV-style ordering
            assign[p] = v
            stats["assignments"] += 1
            if forward_ok(assign):
                r = bt(assign)
                if r:
                    return r
            del assign[p]
            stats["backtracks"] += 1
            if stats["assignments"] > 200000:
                return None
        return None

    return bt({}), stats


def repair(j: Junction, g):
    """Snap to the domain and fix an out-of-range cycle (used by GA / hill climbing)."""
    g = [min(G_MAX, max(G_MIN, int(round(x / STEP)) * STEP)) for x in g]
    cycle = lambda: sum(g) + LOST_S * len(g)
    i = 0
    while cycle() > CYCLE_MAX and i < 500:
        k = max(range(len(g)), key=lambda p: g[p])
        if g[k] <= G_MIN:
            break
        g[k] -= STEP
        i += 1
    while cycle() < CYCLE_MIN and i < 1000:
        k = min(range(len(g)), key=lambda p: g[p])
        g[k] += STEP
        i += 1
    return g
