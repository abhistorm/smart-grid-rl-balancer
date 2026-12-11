"""Rule-based baseline controller (classic self-consumption heuristic).

Rules, applied every hour:
  * Renewable surplus  -> charge the battery with the surplus (never
    charge from the grid).
  * Renewable deficit  -> discharge the battery to cover the deficit.
  * Balanced           -> idle.

This is the standard heuristic shipped in many home energy systems. Its
weakness is that it is myopic: it drains the battery on the first morning
deficit and has nothing left for the expensive evening peak, and it never
buys cheap overnight energy.
"""
from __future__ import annotations

from .microgrid import ACTIONS_KW


class RuleBasedController:
    """Greedy self-consumption controller. Stateless."""

    def act(self, obs: dict, explore: bool = False) -> int:
        net = obs["renewable_kw"] - obs["demand_kw"]  # >0 surplus, <0 deficit
        if net > 0.25:
            desired = -net          # charge with the surplus
        elif net < -0.25:
            desired = -net          # discharge to cover the deficit
        else:
            return ACTIONS_KW.index(0.0)
        # Pick the discrete action closest to the desired power.
        return min(range(len(ACTIONS_KW)),
                   key=lambda i: abs(ACTIONS_KW[i] - desired))
