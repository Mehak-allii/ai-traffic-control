"""
Uninformed and informed search: plan the next green phases to clear the queues.

Problem formulation
  state      : (current phase, queue on every approach rounded to whole vehicles,
                which approaches have already had their queue cleared)
  actions    : give the next STEP_S seconds of green to any phase
               (switching to a different phase first costs yellow + all-red)
  transition : the fast queue model (search_opt/model.py)
  goal test  : every approach has had its queue cleared (≤ GOAL_Q) at least once
                – i.e. a full, fair round of service for everybody
  path cost  : vehicle-seconds of waiting accumulated on the way

Algorithms
  BFS   – fewest decisions (ignores waiting cost)                    [uninformed]
  DFS   – depth-limited, returns the first plan it finds             [uninformed]
  GFS   – Greedy First Search: expands the state with the smallest   [informed]
          remaining queue h(n); fast but not optimal
  A*    – expands smallest g(n)+h(n); with an admissible h it returns [informed]
          the lowest-cost plan
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from collections import deque
from dataclasses import dataclass, field

from search_opt.model import Junction, serve

STEP_S = 10          # each decision gives 10 s of green
GOAL_Q = 2           # a queue counts as cleared at ≤ 2 stopped vehicles
MAX_DEPTH = 10       # plans longer than 10 decisions are not considered
MAX_EXPANSIONS = 60000


@dataclass
class Result:
    algorithm: str
    plan: list = field(default_factory=list)       # phase per step
    cost: float = math.inf                          # vehicle-seconds
    expanded: int = 0
    found: bool = False
    seconds: float = 0.0
    trace: list = field(default_factory=list)       # queues after each step


def _key(phase, q, mask):
    return phase, tuple(int(round(x)) for x in q), mask


def _mask(j: Junction, mask, phase, q):
    """Mark approaches that this green served and whose queue is now (nearly) empty."""
    for i in range(len(q)):
        if j.phase_rate[phase][i] > 0 and q[i] <= GOAL_Q:
            mask |= 1 << i
    return mask


def _goal(j: Junction, mask):
    return mask == (1 << len(j.approaches)) - 1


def _successors(j: Junction, phase, q, mask, demand):
    for p in range(j.n_phases):
        nq, c = serve(j, q, p, STEP_S, demand, switched=(p != phase))
        yield p, nq, _mask(j, mask, p, nq), c


def heuristic(j: Junction, q, mask=0):
    """Admissible: only queues of approaches NOT yet cleared must still be cleared.
    Even at the best possible discharge rate R and with no new arrivals, Q such
    vehicles still wait at least Q²/(2R) vehicle-seconds."""
    rate = max(sum(r) for r in j.phase_rate)
    total = sum(max(0.0, x - GOAL_Q) for i, x in enumerate(q) if not mask >> i & 1)
    return total * total / (2 * rate)


def _finish(res, j, start_phase, q0, demand, path, t0):
    res.plan, res.found, res.seconds = path, True, time.perf_counter() - t0
    q, ph, cost, trace = q0, start_phase, 0.0, [list(q0)]
    for p in path:
        q, c = serve(j, q, p, STEP_S, demand, switched=(p != ph))
        cost += c
        ph = p
        trace.append(list(q))
    res.cost, res.trace = cost, trace
    return res


def bfs(j, phase, q0, demand=1.0):
    t0, res = time.perf_counter(), Result("BFS")
    frontier = deque([(phase, tuple(q0), 0, [])])
    seen = {_key(phase, q0, 0)}
    while frontier and res.expanded < MAX_EXPANSIONS:
        ph, q, m, path = frontier.popleft()
        res.expanded += 1
        if _goal(j, m):
            return _finish(res, j, phase, tuple(q0), demand, path, t0)
        if len(path) >= MAX_DEPTH:
            continue
        for p, nq, nm, _ in _successors(j, ph, q, m, demand):
            k = _key(p, nq, nm)
            if k not in seen:
                seen.add(k)
                frontier.append((p, nq, nm, path + [p]))
    res.seconds = time.perf_counter() - t0
    return res


def dfs(j, phase, q0, demand=1.0, limit=MAX_DEPTH):
    t0, res = time.perf_counter(), Result("DFS")
    stack = [(phase, tuple(q0), 0, [])]
    seen = set()
    while stack and res.expanded < MAX_EXPANSIONS:
        ph, q, m, path = stack.pop()
        k = (_key(ph, q, m), len(path))
        if k in seen:
            continue
        seen.add(k)
        res.expanded += 1
        if _goal(j, m):
            return _finish(res, j, phase, tuple(q0), demand, path, t0)
        if len(path) >= limit:
            continue
        for p, nq, nm, _ in reversed(list(_successors(j, ph, q, m, demand))):
            stack.append((p, nq, nm, path + [p]))
    res.seconds = time.perf_counter() - t0
    return res


def _best_first(name, j, phase, q0, demand, use_g):
    t0, res = time.perf_counter(), Result(name)
    tie = itertools.count()
    start = tuple(q0)
    frontier = [(heuristic(j, start), next(tie), 0.0, phase, start, 0, [])]
    best_g = {_key(phase, start, 0): 0.0}
    while frontier and res.expanded < MAX_EXPANSIONS:
        _, _, g, ph, q, m, path = heapq.heappop(frontier)
        res.expanded += 1
        if _goal(j, m):
            return _finish(res, j, phase, start, demand, path, t0)
        if len(path) >= MAX_DEPTH:
            continue
        for p, nq, nm, c in _successors(j, ph, q, m, demand):
            ng = g + c
            k = _key(p, nq, nm)
            if use_g and ng >= best_g.get(k, math.inf):
                continue
            if not use_g and k in best_g:
                continue
            best_g[k] = ng
            f = (ng if use_g else 0.0) + heuristic(j, nq, nm)
            heapq.heappush(frontier, (f, next(tie), ng, p, nq, nm, path + [p]))
    res.seconds = time.perf_counter() - t0
    return res


def greedy_first_search(j, phase, q0, demand=1.0):
    return _best_first("Greedy First Search", j, phase, q0, demand, use_g=False)


def astar(j, phase, q0, demand=1.0):
    return _best_first("A*", j, phase, q0, demand, use_g=True)


ALGORITHMS = {"BFS": bfs, "DFS": dfs, "Greedy First Search": greedy_first_search, "A*": astar}
