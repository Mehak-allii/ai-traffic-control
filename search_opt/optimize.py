"""
Local search and evolutionary optimisation of a FIXED-TIME signal plan.

A plan is a vector of green times, one per phase, e.g. [25, 15, 30, ...].
Objective: average waiting per vehicle from the fast queue model (lower = better).
Every plan is checked against the timing constraints from the CSP module and
repaired if needed, so the optimisers only return safe, valid plans.

  hill_climbing     – start from the default plan, move to the best neighbour
                      (one phase ±STEP s) until no neighbour is better
                      (can stop at a local optimum)
  genetic_algorithm – population of plans; tournament selection, uniform
                      crossover, mutation, elitism; repair invalid children
"""
from __future__ import annotations

import random

import config as C
from search_opt.csp import G_MAX, G_MIN, STEP, repair
from search_opt.model import Junction, evaluate_plan


def hill_climbing(j: Junction, start=None, demand=1.0, max_iter=200):
    plan = repair(j, list(start or [C.FIXED_GREEN_S] * j.n_phases))
    best = evaluate_plan(j, plan, demand)
    history = [best]
    for _ in range(max_iter):
        neighbours = []
        for i in range(j.n_phases):
            for d in (-STEP, STEP):
                n = plan.copy()
                n[i] = min(G_MAX, max(G_MIN, n[i] + d))
                n = repair(j, n)
                if n != plan:
                    neighbours.append((evaluate_plan(j, n, demand), n))
        if not neighbours:
            break
        score, n = min(neighbours, key=lambda x: x[0])
        if score >= best:
            break                       # local optimum
        plan, best = n, score
        history.append(best)
    return plan, best, history


def genetic_algorithm(j: Junction, demand=1.0, pop_size=30, generations=40, mutation=0.2, seed=0):
    rng = random.Random(seed)
    choices = list(range(G_MIN, G_MAX + 1, STEP))

    def fitness(p):
        return evaluate_plan(j, p, demand)

    pop = [repair(j, [rng.choice(choices) for _ in range(j.n_phases)]) for _ in range(pop_size - 1)]
    pop.append(repair(j, [C.FIXED_GREEN_S] * j.n_phases))
    scored = sorted(((fitness(p), p) for p in pop), key=lambda x: x[0])
    history = [scored[0][0]]
    for _ in range(generations):
        nxt = [scored[0][1], scored[1][1]]                      # elitism
        while len(nxt) < pop_size:
            a = min(rng.sample(scored, 3), key=lambda x: x[0])[1]   # tournament selection
            b = min(rng.sample(scored, 3), key=lambda x: x[0])[1]
            child = [x if rng.random() < .5 else y for x, y in zip(a, b)]   # uniform crossover
            for i in range(len(child)):                         # mutation
                if rng.random() < mutation:
                    child[i] = min(G_MAX, max(G_MIN, child[i] + rng.choice([-2, -1, 1, 2]) * STEP))
            nxt.append(repair(j, child))
        scored = sorted(((fitness(p), p) for p in nxt), key=lambda x: x[0])
        history.append(scored[0][0])
    return scored[0][1], scored[0][0], history
