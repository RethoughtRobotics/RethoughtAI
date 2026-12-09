"""Push a stalled arm toward its plan along base z: intent-guided stiffening for a position-controlled arm.

Intent-guided adaptive stiffening (arXiv 2610.18386) adds authority along the direction a policy pushes whenever
the arm stalls. Baxter's arm is position-controlled, so authority here is a target offset (force is servo
stiffness times offset), and intent is a position gap: the plan's mean height over its next `horizon` seconds
minus the arm's height. The sweep's plans start below a hovering brush but rise within the plan, so the paper's
velocity intent would read "up" (reports/2026-12-08-intent-stiffening).

Modes follow the paper: stalled (the arm closes under `rho_on` of the gap rate for `t_on`) ramps the push at
`cap / ramp` per second; moving again (over `rho_off`) holds it; no intent below `gap_min` for `t_off` releases
it with time constant `ramp`. Only downward gaps count, and the push never exceeds `cap`.
"""

from collections import deque

import numpy as np


class StallPush:
    def __init__(self, cap, ramp, gap_min=0.008, horizon=0.4, rho_on=0.25, rho_off=0.5, t_on=0.4, t_off=1.2):
        if not 0 < cap <= 0.1 or not ramp > 0 or not gap_min > 0 or not horizon > 0 or not 0 < rho_on < rho_off < 1:
            raise ValueError(
                'stall_push needs 0 < cap <= 0.1 m, ramp > 0, gap_min > 0, horizon > 0, 0 < rho_on < rho_off < 1'
            )
        self.cap, self.ramp, self.gap_min, self.horizon = float(cap), float(ramp), float(gap_min), float(horizon)
        self.rho_on, self.rho_off, self.t_on, self.t_off = rho_on, rho_off, t_on, t_off
        self.heights = deque()
        self.reset()

    def reset(self):
        self.mode, self.push, self.stalled_for, self.idle_for, self.last = 'idle', 0.0, 0.0, 0.0, None
        self.heights.clear()

    def observe(self, t, z):
        """The arm's measured height (m) at time t (s)."""
        self.heights.append((t, z))
        while self.heights and self.heights[0][0] < t - 2 * self.horizon:
            self.heights.popleft()

    def update(self, now, plan_t, plan_z):
        """The push (m, downward, >= 0) to apply to a plan arriving now. plan_t, plan_z: its times and heights."""
        if len(self.heights) < 2 or self.heights[-1][0] - self.heights[0][0] < self.horizon:
            return self.push
        times, heights = np.array(self.heights).T
        z = heights[-1]
        ahead = np.linspace(now, now + self.horizon, 11)
        want = (z - np.mean(np.interp(ahead, plan_t, plan_z))) / self.horizon  # descent the plan asks for, m/s
        moved = (np.interp(times[-1] - self.horizon, times, heights) - z) / self.horizon  # descent made, m/s
        dt = 0.0 if self.last is None else min(max(now - self.last, 0.0), 0.5)
        self.last = now
        intent = want > self.gap_min / self.horizon
        self.stalled_for = self.stalled_for + dt if intent and moved < self.rho_on * want else 0.0
        self.idle_for = self.idle_for + dt if not intent else 0.0
        if self.stalled_for >= self.t_on:
            self.mode = 'stalled'
        elif self.mode == 'stalled' and intent and moved > self.rho_off * want:
            self.mode = 'holding'
        elif self.mode in ('stalled', 'holding') and self.idle_for >= self.t_off:
            self.mode = 'releasing'
        if self.mode == 'stalled':
            self.push = min(self.push + self.cap / self.ramp * dt, self.cap)
        elif self.mode == 'releasing':
            self.push *= np.exp(-dt / self.ramp)
            if self.push < 0.01 * self.cap:
                self.mode, self.push = 'idle', 0.0
        return self.push
