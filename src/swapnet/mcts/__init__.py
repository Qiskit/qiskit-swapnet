# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Monte Carlo tree search solvers for stages 3 and 4, beside the MILP ones.

Three calls mirror :func:`swapnet.map_layout`, :func:`swapnet.route` and
:func:`swapnet.map_and_route`, with the same graphs, weight keywords and result types::

    import swapnet

    layout = swapnet.mcts.map_layout(hardware, interaction, max_depth=4, seed=1)
    plan = swapnet.mcts.route(hardware, interaction, layout, max_depth=4, seed=1)
    plan = swapnet.mcts.map_and_route(hardware, interaction, max_depth=4, seed=1)

Each stage can be swapped on its own -- passing ``swapnet.mcts.map_layout(...)`` to
:func:`swapnet.route` routes an MCTS layout with the MILP -- and
:func:`swapnet.plan_schedule` takes ``mapper="mcts"`` and ``router="mcts"``.

WHAT IT SOLVES
--------------

The same problem as the MILP router: every interaction must be adjacent at least once,
in any order, and under a budget of ``k`` SWAP layers the covered ``sum J^2`` is what
counts. Where swapnet's router is a greedy loop of per-round multi-commodity flows, this
is one tree search over whole schedules: the first level picks the initial layout, every
level below adds one layer of disjoint SWAPs, and greedy rollouts score each node by the
coverage the rest of the budget can reach. Complete schedules are ranked by SWAP cost
(no cap) or layers (under a cap); incomplete ones by covered ``sum w^2``. Before it is
returned, a schedule drops the SWAPs its covered interactions do not need.

This is the classical core of the bright-path-bounds joint MCTS, generalised from grids
to any connected coupling graph. Pure Python; no MILP solver is used.

HOW IT DIFFERS FROM THE MILP STAGES
-----------------------------------

* **Coupling powers.** Each call consumes ``couplings`` as the call it replaces does:
  :func:`map_layout` linearly (pass :meth:`Problem.mapper_couplings`), :func:`route` and
  :func:`map_and_route` quadratically (pass ``Problem.router_couplings(None)``). With
  ``tilt=None`` the router's ``realized_weight`` is therefore the ``sum J^2`` coverage
  here too, and ``tilt=None`` is what :func:`swapnet.plan_schedule` uses by default for
  ``router="mcts"``: the tilt corrects the MILP's arc-cost pricing, which the search does
  not have.
* **SWAP cost under a cap.** Under a layer cap the search maximises coverage; among
  incomplete schedules of equal coverage it keeps the one with the lower
  ``swap_weight``. Complete schedules under a cap are ranked by layers, then cost.
* **No prefix property.** A smaller budget can change the whole schedule, and the MCTS
  mapper chooses its layout for the budget, so :func:`swapnet.plan_schedule_sweep` plans
  each budget separately when either stage is MCTS.
* **Wall-clock budget.** Every call takes ``max_seconds``; the result depends on how many
  simulations fit, so fix ``MctsParams.max_simulations`` for machine-independent runs.
* **Hardware weights.** ``edge_weights`` price the SWAPs (``swap_weight``, and the
  ``"swaps"`` objective ranks by their sum); the search measures distance in hops.
* **Diagnostics.** ``plan.iterations`` is empty; ``progress`` receives
  :class:`MctsProgress`, and :func:`swapnet.plan_schedule` stores the router's or the
  joint search's :class:`MctsStats`, as a dict, in ``schedule.info["mcts"]["router"]``
  or ``["joint"]`` (the MCTS mapper alone records none).
"""

from __future__ import annotations

from .api import MctsParams, MctsProgress, MctsStats, map_and_route, map_layout, route

__all__ = [
    "MctsParams",
    "MctsProgress",
    "MctsStats",
    "map_layout",
    "route",
    "map_and_route",
]
