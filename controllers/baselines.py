"""
Non-learning controllers used as baselines.

FixedTime   – conventional signal: cycles through every green phase with a
              fixed green time (the way most city signals work today).
MaxPressure – classic adaptive rule from traffic engineering: give green to
              the phase whose (incoming queue − outgoing queue) is largest.
LongestQueue – naive "serve the heaviest side" rule. Useful to show why the
              fairness guard is needed (light approaches can starve).
"""
import config as C


class Controller:
    name = "base"

    def reset(self, env):
        pass

    def act(self, env, obs) -> int:
        raise NotImplementedError


class FixedTime(Controller):
    name = "Fixed-Time"

    def __init__(self, green_times=None):
        self.green_times = green_times  # optional per-phase list (GA can tune this)

    def reset(self, env):
        n = env.n_phases
        self.g = self.green_times or [C.FIXED_GREEN_S] * n

    def act(self, env, obs):
        if env.green_elapsed >= self.g[env.cur]:
            return (env.cur + 1) % env.n_phases
        return env.cur


class MaxPressure(Controller):
    name = "Max-Pressure"

    def act(self, env, obs):
        p = env.phase_pressure()
        best = max(range(env.n_phases), key=lambda i: p[i])
        # keep current phase on ties so we don't switch for nothing
        return env.cur if p[env.cur] >= p[best] else best


class LongestQueue(Controller):
    name = "Longest-Queue"

    def act(self, env, obs):
        stats = env.lane_stats()
        q = [sum(stats[l]["halted"] for l in lanes) for lanes in env.phase_lanes]
        best = max(range(env.n_phases), key=lambda i: q[i])
        return env.cur if q[env.cur] >= q[best] else best
