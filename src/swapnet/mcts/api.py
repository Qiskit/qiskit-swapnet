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

"""MCTS entry points that mirror :func:`swapnet.map_layout`, :func:`swapnet.route` and
:func:`swapnet.map_and_route`.

Same positional arguments, same weight keywords, same return types, so either stage can
be swapped on its own: an MCTS layout routed by the MILP, a quadratic-assignment layout
routed by MCTS, or both by one joint search. What differs is listed per function and
summarised in the :mod:`swapnet.mcts` docstring.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .. import _core
from ..api import (
    _distance_matrix,
    _hardware_view,
    _interaction_indices,
    _layout_dicts,
    _resolve_layout,
)
from ..graphs import GraphView
from ..results import MappingResult, RoutingPlan, Stage, Swap
from . import _prune, _search

__all__ = [
    "MctsParams",
    "MctsProgress",
    "MctsStats",
    "map_layout",
    "route",
    "map_and_route",
]

_OBJECTIVES = ("swaps", "layers", "coverage")


@dataclass(frozen=True)
class MctsParams:
    """Search settings: a budget and an objective; no knob that measured as a tuning knob.

    The tree policy is fixed at the setting the bright-path-bounds studies found best or
    could not improve on, so it is not offered here:

    * **Random-regular graphs** (79 graphs, n = 10 to 100, degree 3 to 10, SWAP count,
      1/5/10 s, 22,752 measurements): UCT and PUCT tie (459.8 vs 458.1 SWAPs at 10 s),
      exploration 0.5/1.4/2.5 ties (458.9/458.7/459.3), and 4 children per expansion beat
      8, 12 and 16 (457.3/458.2/458.9/461.3). Beam and SABRE rollouts fail to finish most
      large graphs; an annealed layout costs 78.7 SWAPs on all 20 graphs it was tried on.
    * **AAOpt graphs** (K_100 to K_125, original and rank-one-shifted, weighted coverage
      within 15 layers, 1,824 measurements, 3 seeds, 30 to 180 s): no setting of
      exploration, candidates (4 best; 16: -1.0 %), widening (1.0: -1.0 %), layout method
      (annealed: -0.9 %), rollout (beam: -57 %) or SABRE warm start beats this one by more
      than the seed noise.

    So: UCT with exploration 1.4, 4 children per expansion, widening ``2 sqrt(N + 1)``,
    batches of 8, the greedy layout and the greedy rollout. The measurements are ado
    spaces in context ``cplex_mip``; the full record is in the PR that added this module.
    """

    #: Wall-clock budget of the whole search, in seconds. More time helped only slightly
    #: on the AAOpt graphs (+1.4 % coverage from 30 to 180 s); 1, 10 and 30 s are the
    #: research budgets.
    max_seconds: float = 10.0
    #: Cap on simulations (select, expand, roll out, back up). The clock normally stops
    #: the search first; set a small cap, with a generous ``max_seconds``, for a run that
    #: is reproducible across machines.
    max_simulations: int = 1_000_000
    #: How complete schedules are ranked: ``"swaps"`` (total SWAP cost, then layers),
    #: ``"layers"`` (layers, then cost) or ``"coverage"`` (as ``"layers"``, but partial
    #: states are valued by their covered ``sum w^2`` share alone). ``None`` picks
    #: ``"coverage"`` when a depth cap is given and ``"swaps"`` otherwise. While no
    #: schedule covers everything, the best incomplete one is kept, and among incomplete
    #: schedules of equal coverage the one with the lower ``swap_weight``. Complete
    #: schedules are ranked as above, so under ``"coverage"`` and ``"layers"`` fewer
    #: layers beat a lower ``swap_weight``.
    objective: str | None = None
    #: Remove the SWAPs the covered interactions do not need, then re-layer as soon as
    #: possible. Never loses coverage or adds layers; off only to see the raw search.
    prune_swaps: bool = True
    #: Seed of every random choice. The search is deterministic given the seed and the
    #: number of simulations it completes.
    seed: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError(f"max_seconds must be positive, got {self.max_seconds}")
        if int(self.max_simulations) < 1:
            raise ValueError(
                f"max_simulations must be at least 1, got {self.max_simulations}"
            )
        if self.objective is not None and self.objective not in _OBJECTIVES:
            raise ValueError(
                f"objective must be one of {_OBJECTIVES} or None, got {self.objective!r}"
            )


@dataclass(frozen=True)
class MctsProgress:
    """Passed to ``progress`` whenever the best schedule improves, and at the end."""

    simulations: int
    elapsed_seconds: float
    layouts_explored: int
    # Best covered share of sum w^2 (of interactions, unweighted) over every state seen.
    best_covered_fraction: float
    # Rank cost of the best complete schedule (swap cost or layers), or None.
    best_complete_cost: float | None


@dataclass(frozen=True)
class MctsStats:
    """How a search ended. Recorded in :attr:`swapnet.schedule.Schedule.info`."""

    simulations: int
    layouts_explored: int
    nodes: int
    elapsed_seconds: float
    # "time_limit", "simulation_limit" or "zero_cost" (the layout covers everything).
    termination: str
    maximum_layers: int
    objective: str
    swaps_pruned: int = 0
    layers_pruned: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulations": self.simulations,
            "layouts_explored": self.layouts_explored,
            "nodes": self.nodes,
            "elapsed_seconds": self.elapsed_seconds,
            "termination": self.termination,
            "maximum_layers": self.maximum_layers,
            "objective": self.objective,
            "swaps_pruned": self.swaps_pruned,
            "layers_pruned": self.layers_pruned,
            **self.extra,
        }


# --------------------------------------------------------------------------- plumbing


@dataclass(frozen=True)
class _Setup:
    hardware: GraphView
    interaction: GraphView
    edges: list[tuple[int, int]]
    slot_labels: list[Any]
    problem: _search.SearchProblem


def _setup(
    hardware: Any,
    interaction: Any,
    *,
    edge_weights,
    edge_weight_attr,
    couplings,
    coupling_attr,
    rescale_weights: bool,
    coupling_power: int,
) -> _Setup:
    hardware_view = _hardware_view(
        hardware, edge_weights, edge_weight_attr, rescale_weights
    )
    interaction_view, edges, slot_labels = _interaction_indices(
        interaction, hardware_view, couplings, coupling_attr, rescale_weights
    )
    masses = None
    if interaction_view.weights is not None:
        masses = [abs(w) ** coupling_power for w in interaction_view.weights]
    problem = _search.build_problem(
        hardware_view.num_vertices,
        hardware_view.edges,
        _core.bfs_all_pairs(hardware_view.core),
        edges,
        masses,
        hardware_view.weights,
    )
    return _Setup(hardware_view, interaction_view, edges, slot_labels, problem)


def _resolved(
    params: MctsParams | None,
    seed: int | None,
    max_seconds: float | None,
) -> MctsParams:
    params = params if params is not None else MctsParams()
    changes: dict[str, Any] = {}
    if seed is not None:
        changes["seed"] = int(seed)
    if max_seconds is not None:
        changes["max_seconds"] = float(max_seconds)
    if changes:
        params = MctsParams(**{**params.__dict__, **changes})
    return params


def _cap(max_depth: int | None, setup: _Setup) -> tuple[int, bool]:
    """(layer cap, whether the caller set it).

    Unlimited means a cap the search never has to fight: routing the interactions one at
    a time, walking one end of each pair along a shortest path, covers everything in at
    most ``len(edges) * (diameter - 1)`` layers. The cap is ``len(edges) * diameter``,
    one layer of slack per interaction, so a search that is not perfectly efficient
    still has room to finish. A tighter cap (``diameter // 2`` per pair, both ends
    walking) is feasible but exact, and the search would often miss it.
    """
    if max_depth is None or max_depth < 0:
        diameter = max(
            (d for row in setup.problem.distance for d in row if d >= 0), default=0
        )
        return max(1, len(setup.edges) * max(1, diameter)), False
    return int(max_depth), True


def _run(
    setup: _Setup,
    params: MctsParams,
    *,
    input_layout: tuple[int, ...],
    optimize_layout: bool,
    maximum_layers: int,
    capped: bool,
    progress: Callable[[MctsProgress], None] | None,
) -> tuple[tuple[int, ...], tuple[_search.Layer, ...], MctsStats]:
    objective = params.objective or ("coverage" if capped else "swaps")

    forward = None
    if progress is not None:

        def forward(update: _search.SearchProgress) -> None:
            progress(
                MctsProgress(
                    simulations=update.simulations,
                    elapsed_seconds=update.elapsed_seconds,
                    layouts_explored=update.layouts_explored,
                    best_covered_fraction=(
                        1.0
                        if update.total_priority <= 0
                        else update.best_covered_priority / update.total_priority
                    ),
                    best_complete_cost=update.best_complete_cost,
                )
            )

    outcome = _search.search(
        setup.problem,
        input_layout=input_layout,
        optimize_layout=optimize_layout,
        maximum_layers=maximum_layers,
        objective=objective,
        max_simulations=int(params.max_simulations),
        max_seconds=params.max_seconds,
        seed=params.seed,
        progress=forward,
        # Uncapped, the cap is loose by design; keep the reward scale at one layer per
        # interaction, as before, so a loose cap does not flatten the rewards.
        reference_layers=None if capped else max(1, len(setup.edges)),
    )
    initial, layers = outcome.best
    pruned = (
        _prune.prune(setup.problem, initial, layers) if params.prune_swaps else layers
    )
    stats = MctsStats(
        simulations=outcome.simulations,
        layouts_explored=outcome.layouts_explored,
        nodes=outcome.nodes,
        elapsed_seconds=outcome.elapsed_seconds,
        termination=outcome.termination,
        maximum_layers=maximum_layers,
        objective=objective,
        swaps_pruned=sum(map(len, layers)) - sum(map(len, pruned)),
        layers_pruned=len(layers) - len(pruned),
    )
    return initial, tuple(pruned), stats


def _start_layout(setup: _Setup, initial_layout, seed: int) -> tuple[int, ...]:
    if initial_layout is not None:
        return tuple(
            _resolve_layout(
                initial_layout, setup.interaction, setup.hardware, setup.slot_labels
            )
        )
    identity = tuple(range(setup.problem.num_qubits))
    return _search.greedy_layout(setup.problem, random.Random(seed), math.inf, identity)


def _mapping_cost(setup: _Setup, layout: Sequence[int]) -> float:
    """The quadratic-assignment objective of ``layout``, as :func:`swapnet.map_layout`
    reports it: ``sum J_lm * D(layout[l], layout[m])`` on the mapper's distances."""
    distance = _distance_matrix(setup.hardware)
    weights = setup.interaction.weights or (1.0,) * len(setup.edges)
    return math.fsum(
        w * distance[layout[a]][layout[b]]
        for (a, b), w in zip(setup.edges, weights, strict=True)
    )


def _plan(
    setup: _Setup,
    initial: Sequence[int],
    layers: Sequence[_search.Layer],
    *,
    capped: bool,
    mapping_cost: float | None,
) -> RoutingPlan:
    """Replay the schedule into swapnet's stage timeline.

    Stage ``i`` holds the interactions first adjacent after ``i`` layers, then layer
    ``i``.
    """
    problem = setup.problem
    physical = setup.hardware.labels
    logical = tuple(setup.slot_labels)
    first = _prune.witnesses(problem, initial, layers)
    by_state: dict[int, list[int]] = {}
    for bit, state in first.items():
        by_state.setdefault(state, []).append(bit)

    occupant = [0] * problem.num_qubits
    for slot, qubit in enumerate(initial):
        occupant[qubit] = slot
    stages = []
    for state in range(len(layers) + 1):
        gates = tuple(
            (logical[problem.edges[bit][0]], logical[problem.edges[bit][1]])
            for bit in sorted(by_state.get(state, ()))
        )
        swaps: tuple[Swap, ...] = ()
        if state < len(layers):
            swaps = tuple(
                Swap(
                    physical=(physical[a], physical[b]),
                    logical=(logical[occupant[a]], logical[occupant[b]]),
                )
                for a, b in layers[state]
            )
            for a, b in layers[state]:
                occupant[a], occupant[b] = occupant[b], occupant[a]
        if gates or swaps:
            stages.append(Stage(gates=gates, swaps=swaps))

    final = [0] * problem.num_qubits
    for qubit, slot in enumerate(occupant):
        final[slot] = qubit

    weights = setup.interaction.weights
    mass = [1.0] * len(setup.edges) if weights is None else [w * w for w in weights]
    realized = math.fsum(mass[bit] for bit in first)
    unrealized = math.fsum(m for bit, m in enumerate(mass) if bit not in first)
    swap_weight = math.fsum(problem.layer_cost(layer) for layer in layers)

    initial_partial, initial_full = _layout_dicts(initial, logical, setup.hardware)
    final_partial, final_full = _layout_dicts(final, logical, setup.hardware)
    converged = len(first) == len(setup.edges)
    return RoutingPlan(
        initial_layout=initial_partial,
        final_layout=final_partial,
        initial_full_layout=initial_full,
        final_full_layout=final_full,
        stages=tuple(stages),
        unrouted=tuple(
            (logical[a], logical[b])
            for bit, (a, b) in enumerate(problem.edges)
            if bit not in first
        ),
        total_swaps=sum(map(len, layers)),
        num_swap_layers=len(layers),
        converged=converged,
        mapping_cost=mapping_cost,
        iterations=(),
        hit_depth_limit=capped and not converged,
        realized_weight=realized,
        unrealized_weight=unrealized,
        swap_weight=swap_weight,
    )


# ------------------------------------------------------------------------ entry points


def map_layout(
    hardware: Any,
    interaction: Any,
    *,
    params: MctsParams | None = None,
    seed: int | None = None,
    max_seconds: float | None = None,
    progress: Callable[[MctsProgress], None] | None = None,
    edge_weights: Mapping[Any, float] | Sequence[float] | None = None,
    edge_weight_attr: str | None = None,
    couplings: Mapping[Any, float] | Sequence[float] | None = None,
    coupling_attr: str | None = None,
    rescale_weights: bool = True,
    max_depth: int | None = None,
    initial_layout: MappingResult | dict[Any, Any] | Sequence[int] | None = None,
) -> MappingResult:
    """Choose an initial layout by joint MCTS: the layout whose routing scores best.

    A drop-in for :func:`swapnet.map_layout`. Where that minimises a distance proxy, this
    searches layouts and SWAP schedules together and keeps the initial layout of the best
    schedule it finds; the schedule itself is discarded, so route the layout with either
    router. ``cost`` is still the quadratic-assignment objective of the chosen layout, on
    the same distances and couplings as :func:`swapnet.map_layout`, so the two are
    comparable; ``restarts_run`` counts the layouts explored.

    ``couplings`` are consumed **linearly**, as by :func:`swapnet.map_layout`: an
    interaction's priority is proportional to its coupling, so pass
    :meth:`Problem.mapper_couplings` (``J**2``) as you would there.

    Differences from :func:`swapnet.map_layout`:

    params:
        An :class:`MctsParams` instead of a ``MapParams``.
    progress:
        Called with an :class:`MctsProgress`, not ``(restart, num_restarts, best_cost)``.
    max_depth:
        The SWAP-layer budget the layout is chosen for (the QAP has none). ``None`` or
        negative: route to full coverage, ranking by SWAP cost.
    initial_layout:
        A layout to seed the search with, e.g. the result of :func:`swapnet.map_layout`;
        without it the search starts from its own weighted greedy layout.
    edge_weights:
        Accepted and normalised as in swapnet. The search measures distance in hops; the
        weights price each SWAP (the ``"swaps"`` objective ranks by their sum) and give
        ``cost`` its weighted distances.
    """
    params = _resolved(params, seed, max_seconds)
    setup = _setup(
        hardware,
        interaction,
        edge_weights=edge_weights,
        edge_weight_attr=edge_weight_attr,
        couplings=couplings,
        coupling_attr=coupling_attr,
        rescale_weights=rescale_weights,
        coupling_power=1,
    )
    cap, capped = _cap(max_depth, setup)
    start = _start_layout(setup, initial_layout, params.seed)
    initial, _, stats = _run(
        setup,
        params,
        input_layout=start,
        optimize_layout=True,
        maximum_layers=cap,
        capped=capped,
        progress=progress,
    )
    partial, full = _layout_dicts(initial, setup.slot_labels, setup.hardware)
    return MappingResult(
        layout=partial,
        full_layout=full,
        cost=_mapping_cost(setup, initial),
        restarts_run=stats.layouts_explored,
        hit_time_limit=stats.termination == "time_limit",
    )


def route(
    hardware: Any,
    interaction: Any,
    layout: MappingResult | dict[Any, Any] | Sequence[int],
    *,
    params: MctsParams | None = None,
    seed: int | None = None,
    max_seconds: float | None = None,
    progress: Callable[[MctsProgress], None] | None = None,
    edge_weights: Mapping[Any, float] | Sequence[float] | None = None,
    edge_weight_attr: str | None = None,
    couplings: Mapping[Any, float] | Sequence[float] | None = None,
    coupling_attr: str | None = None,
    rescale_weights: bool = True,
    max_depth: int | None = None,
) -> RoutingPlan:
    """Route a fixed layout by MCTS over SWAP layers.

    A drop-in for :func:`swapnet.route`: same layout forms, same weight keywords, same
    :class:`RoutingPlan`. ``couplings`` are consumed **quadratically**, as by
    :func:`swapnet.route`, so ``plan.realized_weight`` is the covered ``sum couplings^2``;
    pass ``Problem.router_couplings(None)``. Under ``max_depth`` the search maximises that
    covered weight; without it, it routes everything at the least SWAP cost it finds.

    Differences from :func:`swapnet.route`:

    params:
        An :class:`MctsParams` instead of ``options``/``solver``/``solver_options``.
    max_seconds:
        Wall-clock budget, overriding ``params.max_seconds``.
    progress:
        Called with an :class:`MctsProgress`, not per routing iteration;
        ``plan.iterations`` is empty.
    max_depth:
        As in swapnet: a hard cap on SWAP layers, ``0`` forbids swaps, negative or
        ``None`` means unlimited (internally ``len(edges) * diameter`` layers, more
        than routing the interactions one at a time needs). Unlike swapnet's greedy
        loop, the plan for a smaller cap is **not** a prefix of the plan for a larger
        one, so plan each budget separately.
    """
    params = _resolved(params, seed, max_seconds)
    setup = _setup(
        hardware,
        interaction,
        edge_weights=edge_weights,
        edge_weight_attr=edge_weight_attr,
        couplings=couplings,
        coupling_attr=coupling_attr,
        rescale_weights=rescale_weights,
        coupling_power=2,
    )
    start = tuple(
        _resolve_layout(layout, setup.interaction, setup.hardware, setup.slot_labels)
    )
    cap, capped = _cap(max_depth, setup)
    initial, layers, _ = _run(
        setup,
        params,
        input_layout=start,
        optimize_layout=False,
        maximum_layers=cap,
        capped=capped,
        progress=progress,
    )
    return _plan(
        setup,
        initial,
        layers,
        capped=capped,
        mapping_cost=layout.cost if isinstance(layout, MappingResult) else None,
    )


def map_and_route(
    hardware: Any,
    interaction: Any,
    *,
    params: MctsParams | None = None,
    seed: int | None = None,
    max_seconds: float | None = None,
    progress: Callable[[MctsProgress], None] | None = None,
    edge_weights: Mapping[Any, float] | Sequence[float] | None = None,
    edge_weight_attr: str | None = None,
    couplings: Mapping[Any, float] | Sequence[float] | None = None,
    coupling_attr: str | None = None,
    rescale_weights: bool = True,
    max_depth: int | None = None,
    initial_layout: MappingResult | dict[Any, Any] | Sequence[int] | None = None,
) -> RoutingPlan:
    """Search the layout and the SWAP schedule together, in one tree.

    A drop-in for :func:`swapnet.map_and_route`, but not two stages in sequence: the
    tree's first level proposes layouts and everything below routes them, so the layout
    is chosen by the routing it enables. ``couplings`` are consumed quadratically, as by
    :func:`route`. ``mapping_cost`` is the quadratic-assignment objective of the chosen
    layout (with ``couplings`` as given, as :func:`swapnet.map_and_route` forwards them).

    Differences from :func:`swapnet.map_and_route`: ``params`` is one
    :class:`MctsParams` (no ``options``/``solver``/``solver_options``), ``max_seconds``
    budgets the whole search (no ``map_seconds``), there is one ``progress``, and
    ``initial_layout`` seeds the layout level, e.g. with :func:`swapnet.map_layout`'s
    result. ``max_depth`` as in :func:`route`.
    """
    params = _resolved(params, seed, max_seconds)
    setup = _setup(
        hardware,
        interaction,
        edge_weights=edge_weights,
        edge_weight_attr=edge_weight_attr,
        couplings=couplings,
        coupling_attr=coupling_attr,
        rescale_weights=rescale_weights,
        coupling_power=2,
    )
    cap, capped = _cap(max_depth, setup)
    start = _start_layout(setup, initial_layout, params.seed)
    initial, layers, _ = _run(
        setup,
        params,
        input_layout=start,
        optimize_layout=True,
        maximum_layers=cap,
        capped=capped,
        progress=progress,
    )
    return _plan(
        setup, initial, layers, capped=capped, mapping_cost=_mapping_cost(setup, initial)
    )


def _plan_with_stats(
    hardware: Any,
    interaction: Any,
    layout: MappingResult | None,
    *,
    params: MctsParams,
    edge_weights,
    couplings,
    max_depth: int | None,
) -> tuple[RoutingPlan, MctsStats]:
    """For :func:`swapnet.plan_schedule`: a plan plus the search's statistics.

    ``layout=None`` searches the layout too (one joint search).
    """
    setup = _setup(
        hardware,
        interaction,
        edge_weights=edge_weights,
        edge_weight_attr=None,
        couplings=couplings,
        coupling_attr=None,
        rescale_weights=True,
        coupling_power=2,
    )
    cap, capped = _cap(max_depth, setup)
    if layout is None:
        start = _start_layout(setup, None, params.seed)
    else:
        start = tuple(
            _resolve_layout(layout, setup.interaction, setup.hardware, setup.slot_labels)
        )
    initial, layers, stats = _run(
        setup,
        params,
        input_layout=start,
        optimize_layout=layout is None,
        maximum_layers=cap,
        capped=capped,
        progress=None,
    )
    cost = _mapping_cost(setup, initial) if layout is None else layout.cost
    return _plan(setup, initial, layers, capped=capped, mapping_cost=cost), stats


def _qap_cost(
    hardware: Any,
    interaction: Any,
    layout: MappingResult | dict[Any, Any] | Sequence[int],
    *,
    edge_weights,
    couplings,
) -> float:
    """:func:`swapnet.map_layout`'s objective for any layout, with linear couplings."""
    setup = _setup(
        hardware,
        interaction,
        edge_weights=edge_weights,
        edge_weight_attr=None,
        couplings=couplings,
        coupling_attr=None,
        rescale_weights=True,
        coupling_power=1,
    )
    permutation = _resolve_layout(
        layout, setup.interaction, setup.hardware, setup.slot_labels
    )
    return _mapping_cost(setup, permutation)
