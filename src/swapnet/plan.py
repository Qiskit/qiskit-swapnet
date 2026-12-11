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

"""swapnet's implementation of the stage-4 producer contract.

    def plan(problem, hardware, k, seed) -> Schedule

:func:`plan_schedule` wires stages 3 and 4 -- :func:`swapnet.map_layout` then
:func:`swapnet.route` -- and adapts the result to the neutral
:class:`~swapnet.schedule.Schedule`. It is *one implementation* of the contract, not a
super-API: the README runs the same two stages by hand, and every knob is reachable there.
Use this when you want the default wiring, and go stage by stage when you want to inspect
or replace a stage.

It gets the coupling powers right by construction, because it asks
:meth:`~swapnet.problem.Problem.mapper_couplings` and
:meth:`~swapnet.problem.Problem.router_couplings` rather than deciding itself -- see
:mod:`swapnet.problem` for why that distinction is load-bearing.

THE PREFIX PROPERTY
-------------------

swapnet's routing loop is greedy per round and ``max_depth`` only stops it, so the plan
for budget ``k`` is the ``k``-layer prefix of the plan for any larger budget. Sweeping
``k`` therefore costs **one** routing run plus
:meth:`~swapnet.schedule.Schedule.truncate`, not one run per ``k``.
:func:`plan_schedule_sweep` does that. An algorithm that reorders its rounds under a
smaller budget does not have this property and must be re-invoked per ``k``.

THE MCTS STAGES
---------------

``mapper="mcts"`` and ``router="mcts"`` swap in :mod:`swapnet.mcts` for either stage,
fed the same coupling powers. With both, one joint search chooses the layout and the
schedule together (budget ``map_seconds``); with only the router, the search routes the
quadratic-assignment layout (budget ``mcts_params.max_seconds``). The MCTS router has no
prefix property, so :func:`plan_schedule_sweep` plans each budget separately for it.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import Any

from . import _core
from . import mcts as _mcts
from .api import map_layout, route
from .mcts.api import _plan_with_stats, _qap_cost, _resolved
from .milp import SolverOptions
from .problem import DEFAULT_TILT, Problem
from .results import Ancilla, RoutingPlan
from .schedule import Schedule, from_routing_plan
from .schedule import validate as validate_schedule

__all__ = [
    "plan_schedule",
    "plan_schedule_sweep",
    "DefaultLayoutWarning",
    "DEFAULT_MAX_DETOUR",
    "DEFAULT_MAX_COMMODITIES",
    "TILT_AUTO",
    "resolve_tilt",
]

# Without a detour cap the per-round MILP on a dense problem does not solve inside the
# time limit, and a round that times out routes nothing at all -- the budget is spent and
# buys zero terms. Measured on the F2 100-asset instance: 0.1 s with the cap, 60 s
# (timeout) without. This is not a tuning preference, it is what makes dense routing
# terminate.
DEFAULT_MAX_DETOUR = 2
# Offering every pending pair to each round costs solve time without buying reservations:
# terminal capacity allows one routed commodity per qubit per round, so only a handful are
# ever selected.
DEFAULT_MAX_COMMODITIES = 120

# The default ``tilt`` of plan_schedule: DEFAULT_TILT for the MILP router, None (the
# untilted sum-J^2 objective) for the MCTS router. The tilt compensates the MILP's
# reward-versus-arc-cost pricing; the tree search prices no arcs, so for it the tilt
# would only distort the objective. A number or None is always used as given.
TILT_AUTO = "auto"


def plan_schedule(
    problem: Problem,
    hardware,
    k: int | None = None,
    seed: int = 0,
    *,
    tilt: float | str | None = TILT_AUTO,
    map_params: Any = None,
    map_seconds: float | None = 60.0,
    max_detour: int | None = DEFAULT_MAX_DETOUR,
    max_commodities_per_round: int | None = DEFAULT_MAX_COMMODITIES,
    max_swaps_per_commodity: int | None = None,
    route_options: Any = None,
    solver: Any = None,
    solver_options: SolverOptions | None = None,
    validate: bool = True,
    return_plan: bool = False,
    mapper: str = "swapnet",
    router: str = "swapnet",
    mcts_params: _mcts.MctsParams | None = None,
):
    """Map and route ``problem`` onto ``hardware`` within ``k`` SWAP layers.

    ``k`` is the budget in parallel SWAP layers: ``0`` forbids every swap, ``None`` means
    unlimited. ``seed`` makes the run reproducible -- both the annealing schedule and the
    MILP tie-breaking take it.

    Returns a :class:`~swapnet.schedule.Schedule`. With ``return_plan=True`` returns
    ``(schedule, routing_plan)``, the second being swapnet's own diagnostic object.

    ``route_options`` and ``map_params`` override the assembled defaults wholesale; the
    named arguments are the knobs worth reaching for. See the README's knob table.

    ``mapper`` and ``router`` choose each stage's solver, ``"swapnet"`` (quadratic
    assignment, multi-commodity flow) or ``"mcts"`` (:mod:`swapnet.mcts`); see the module
    docstring. ``mcts_params`` configures the MCTS stages; ``map_seconds`` is the MCTS
    mapper's budget, and the joint search's when both stages are MCTS.

    ``tilt`` shapes the router's couplings (:meth:`Problem.router_couplings`). The
    default, :data:`TILT_AUTO`, is :data:`DEFAULT_TILT` for ``router="swapnet"``, as
    before, and ``None`` for ``router="mcts"``: the tilt exists so that the MILP's light
    pairs outweigh the cost of one arc, a pricing the tree search does not do, and there
    it would only make the search trade heavy pairs for light ones. A number or ``None``
    is used as given.
    """
    for role, choice in (("mapper", mapper), ("router", router)):
        if choice not in ("swapnet", "mcts"):
            raise ValueError(f"{role} must be 'swapnet' or 'mcts', got {choice!r}")
    tilt = resolve_tilt(tilt, router)
    hardware.check_capacity(problem.n)

    if problem.total_j_squared == 0.0:
        return _plan_without_couplings(
            problem,
            hardware,
            k=k,
            seed=seed,
            tilt=tilt,
            mapper=mapper,
            router=router,
            validate=validate,
            return_plan=return_plan,
        )

    interaction = problem.interaction_graph()
    edge_weights = hardware.edge_weights
    max_depth = -1 if k is None else int(k)
    searches: dict[str, dict] = {}

    if mapper == "mcts" and router == "mcts":
        routing_plan, stats = _plan_with_stats(
            hardware.graph,
            interaction,
            None,
            params=_resolved(mcts_params, seed, map_seconds),
            edge_weights=edge_weights,
            couplings=problem.router_couplings(tilt),
            max_depth=max_depth,
        )
        searches["joint"] = stats.to_dict()
        mapping_cost = _qap_cost(
            hardware.graph,
            interaction,
            routing_plan.initial_full_layout,
            edge_weights=edge_weights,
            couplings=problem.mapper_couplings(),
        )
        restarts_run = stats.layouts_explored
        return _finish(
            problem,
            hardware,
            k,
            seed,
            tilt,
            routing_plan,
            validate,
            return_plan,
            mapping_cost=mapping_cost,
            restarts_run=restarts_run,
            mapper=mapper,
            router=router,
            searches=searches,
            max_detour=None,
            max_commodities_per_round=None,
            max_swaps_per_commodity=None,
        )

    if mapper == "mcts":
        mapping = _mcts.map_layout(
            hardware.graph,
            interaction,
            params=mcts_params,
            seed=seed,
            max_seconds=map_seconds,
            edge_weights=edge_weights,
            couplings=problem.mapper_couplings(),
            max_depth=max_depth,
        )
    else:
        if map_params is None:
            map_params = _core.QapParams()
        mapping = map_layout(
            hardware.graph,
            interaction,
            params=map_params,
            seed=seed,
            max_seconds=map_seconds,
            edge_weights=edge_weights,
            couplings=problem.mapper_couplings(),
        )

    if router == "mcts":
        routing_plan, stats = _plan_with_stats(
            hardware.graph,
            interaction,
            mapping,
            params=_resolved(mcts_params, seed, None),
            edge_weights=edge_weights,
            couplings=problem.router_couplings(tilt),
            max_depth=max_depth,
        )
        searches["router"] = stats.to_dict()
        return _finish(
            problem,
            hardware,
            k,
            seed,
            tilt,
            routing_plan,
            validate,
            return_plan,
            mapping_cost=mapping.cost,
            restarts_run=mapping.restarts_run,
            mapper=mapper,
            router=router,
            searches=searches,
            max_detour=None,
            max_commodities_per_round=None,
            max_swaps_per_commodity=None,
        )

    if route_options is None:
        route_options = _core.RouteParams()
        if max_commodities_per_round is not None:
            route_options.max_commodities_per_round = int(max_commodities_per_round)
        if max_detour is not None:
            route_options.routing.max_detour = int(max_detour)
        if max_swaps_per_commodity is not None:
            route_options.max_swaps_per_commodity = int(max_swaps_per_commodity)

    routing_plan = route(
        hardware.graph,
        interaction,
        mapping,
        seed=seed,
        edge_weights=edge_weights,
        couplings=problem.router_couplings(tilt),
        max_depth=max_depth,
        options=route_options,
        solver=solver,
        solver_options=solver_options,
    )
    return _finish(
        problem,
        hardware,
        k,
        seed,
        tilt,
        routing_plan,
        validate,
        return_plan,
        mapping_cost=mapping.cost,
        restarts_run=mapping.restarts_run,
        mapper=mapper,
        router=router,
        searches=searches,
        max_detour=max_detour,
        max_commodities_per_round=max_commodities_per_round,
        max_swaps_per_commodity=max_swaps_per_commodity,
    )


def resolve_tilt(tilt: float | str | None, router: str) -> float | None:
    """The tilt ``plan_schedule`` uses: :data:`TILT_AUTO` resolved per router."""
    if isinstance(tilt, str):
        if tilt != TILT_AUTO:
            raise ValueError(
                f"tilt must be a number, None or {TILT_AUTO!r}, got {tilt!r}"
            )
        return None if router == "mcts" else DEFAULT_TILT
    return tilt


def _finish(
    problem: Problem,
    hardware,
    k: int | None,
    seed: int,
    tilt: float | None,
    routing_plan,
    validate: bool,
    return_plan: bool,
    *,
    mapping_cost: float,
    restarts_run: int,
    mapper: str,
    router: str,
    searches: dict[str, dict],
    max_detour: int | None,
    max_commodities_per_round: int | None,
    max_swaps_per_commodity: int | None,
):
    """Adapt the plan to a Schedule, record its provenance, and check it."""
    info = {
        "producer": "swapnet.plan_schedule",
        "mapper": mapper,
        "router": router,
        "seed": seed,
        "k": k,
        "tilt": tilt,
        "max_detour": max_detour,
        "max_commodities_per_round": max_commodities_per_round,
        "max_swaps_per_commodity": max_swaps_per_commodity,
        "mapping_cost": mapping_cost,
        "mapping_restarts_run": restarts_run,
        "converged": routing_plan.converged,
        "hit_depth_limit": routing_plan.hit_depth_limit,
        "realized_fraction": routing_plan.realized_fraction,
    }
    if searches:
        info["mcts"] = searches
    schedule = from_routing_plan(routing_plan, problem.n, info=info)

    if validate:
        validate_schedule(schedule, problem.n, hardware, k=k)
        # With tilt=None the router's own accounting IS the sum-J^2 coverage, so the two
        # must agree exactly. When they disagree the couplings went in at the wrong power,
        # which is silent in every other observable -- see swapnet.problem.
        if tilt is None:
            covered = problem.covered_fraction(schedule.executed_pairs())
            if abs(routing_plan.realized_fraction - covered) > 1e-9:
                raise AssertionError(
                    f"realized_fraction {routing_plan.realized_fraction:.6f} != "
                    f"sum-J^2 coverage {covered:.6f}; the router received couplings at "
                    "the wrong power"
                )

    return (schedule, routing_plan) if return_plan else schedule


class DefaultLayoutWarning(UserWarning):
    """:func:`plan_schedule` skipped mapping and used the identity layout."""


def _plan_without_couplings(
    problem: Problem,
    hardware,
    *,
    k: int | None,
    seed: int,
    tilt: float | None,
    mapper: str,
    router: str,
    validate: bool,
    return_plan: bool,
):
    """The plan for a problem whose every coupling is exactly zero, e.g. a diagonal QUBO.

    A zero-weight ZZ term is the identity, so there is nothing to map or route, and
    running the stages anyway fails: the mapper's ``J**2`` weights are all zero and cannot
    be normalised to mean 1. Return the empty plan on the identity layout instead -- the
    one-body terms are emitted at the input layout, so any injective layout is exact.
    """
    warnings.warn(
        f"problem {problem.label!r} has no nonzero two-body couplings, so mapping and "
        "routing were skipped and the default (identity) layout was chosen: variable i "
        "on qubit i. Only the one-body terms remain.",
        DefaultLayoutWarning,
        stacklevel=3,
    )
    n = problem.n
    full_layout: dict[Any, int] = {v: v for v in range(n)}
    full_layout.update({Ancilla(slot): slot for slot in range(n, hardware.num_qubits)})
    routing_plan = RoutingPlan(
        initial_layout={v: v for v in range(n)},
        final_layout={v: v for v in range(n)},
        initial_full_layout=dict(full_layout),
        final_full_layout=dict(full_layout),
        stages=(),
        unrouted=(),
        total_swaps=0,
        num_swap_layers=0,
        converged=True,
        mapping_cost=0.0,
    )
    info = {
        "producer": "swapnet.plan_schedule",
        "seed": seed,
        "k": k,
        "tilt": tilt,
        "mapper": mapper,
        "router": router,
        "skipped": "no nonzero two-body couplings; identity layout",
        "mapping_cost": 0.0,
        "mapping_restarts_run": 0,
        "converged": True,
        "hit_depth_limit": False,
        "realized_fraction": routing_plan.realized_fraction,
    }
    schedule = from_routing_plan(routing_plan, n, info=info)
    if validate:
        validate_schedule(schedule, n, hardware, k=k)
    return (schedule, routing_plan) if return_plan else schedule


def plan_schedule_sweep(
    problem: Problem, hardware, budgets: Iterable[int], seed: int = 0, **kwargs
) -> dict[int, Schedule]:
    """One :class:`~swapnet.schedule.Schedule` per budget, from a single routing run.

    Exploits the prefix property described in the module docstring: plans once at
    ``max(budgets)`` and truncates. Returns ``{k: schedule}``.

    Only valid for a producer whose schedule is a prefix under ``k``, which swapnet's is.
    Verify it for a new producer by planning at each ``k`` separately and comparing.
    When either stage is MCTS, each budget is planned separately: the MCTS router is not
    a prefix producer, and the MCTS mapper chooses its layout for the budget it is given
    (``max_depth=k``), so a layout chosen for ``max(budgets)`` is not the one
    :func:`plan_schedule` would choose for a smaller ``k``.
    """
    wanted = sorted({int(k) for k in budgets})
    if not wanted:
        return {}
    if wanted[0] < 0:
        raise ValueError(f"budgets must be non-negative, got {wanted[0]}")
    if "mcts" in (kwargs.get("mapper", "swapnet"), kwargs.get("router", "swapnet")):
        return {k: plan_schedule(problem, hardware, k, seed, **kwargs) for k in wanted}
    full = plan_schedule(problem, hardware, wanted[-1], seed, **kwargs)
    return {k: full.truncate(k) for k in wanted}
