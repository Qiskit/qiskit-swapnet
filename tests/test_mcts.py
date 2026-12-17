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

"""The MCTS stages: same contracts as the MILP stages, checked with the same verifier.

Every search here is capped by simulations, with a generous clock, so the tests are
deterministic and machine-independent. They check correctness and the interface, not
solution quality.
"""

from __future__ import annotations

import random

import networkx
import pytest
import rustworkx
from conftest import FAST_MAP, factor_covariance, grid

import swapnet
from swapnet.mcts import _prune, _search

FAST = swapnet.MctsParams(max_simulations=48, max_seconds=60.0)


def _hardware_and_interaction(seed: int = 1):
    hardware = networkx.grid_2d_graph(3, 4)
    interaction = networkx.random_regular_graph(3, 10, seed=seed)
    return hardware, interaction


def _heavy_hex_like():
    """Two hexagons sharing an edge, plus a tail: degree 3 at most, like heavy-hex."""
    graph = networkx.cycle_graph(6)
    graph.add_edges_from([(1, 6), (6, 7), (7, 8), (8, 9), (9, 2), (9, 10)])
    return graph


# -- the plan contract, shared with swapnet.route ------------------------------


@pytest.mark.parametrize(
    "hardware",
    [networkx.grid_2d_graph(3, 4), _heavy_hex_like(), networkx.path_graph(11)],
    ids=["grid", "heavy-hex-like", "line"],
)
def test_map_and_route_produces_a_verifiable_converged_plan(hardware):
    interaction = networkx.random_regular_graph(2, 8, seed=4)
    plan = swapnet.mcts.map_and_route(hardware, interaction, params=FAST, seed=3)
    swapnet.verify_plan(hardware, interaction, plan)
    assert plan.converged
    assert plan.unrouted == ()
    assert plan.total_swaps == sum(len(stage.swaps) for stage in plan.stages)
    assert plan.num_swap_layers == len(plan.swap_layers)
    assert plan.mapping_cost is not None


def test_route_accepts_every_layout_form_and_keeps_the_layout():
    hardware, interaction = _hardware_and_interaction()
    mapping = swapnet.map_layout(
        hardware, interaction, params=swapnet.MapParams(**FAST_MAP), seed=2
    )
    for layout in (mapping, mapping.layout, mapping.full_layout):
        plan = swapnet.mcts.route(hardware, interaction, layout, params=FAST)
        swapnet.verify_plan(hardware, interaction, plan)
        assert plan.initial_layout == mapping.layout
    assert swapnet.mcts.route(
        hardware, interaction, mapping, params=FAST
    ).mapping_cost == (mapping.cost)


def test_route_rejects_the_same_bad_layouts_as_swapnet():
    hardware = [(0, 1), (1, 2), (2, 3)]
    interaction = [(0, 1), (1, 2)]
    with pytest.raises(ValueError, match="two logical qubits"):
        swapnet.mcts.route(hardware, interaction, {0: 0, 1: 0, 2: 1})
    with pytest.raises(ValueError, match="missing an assignment"):
        swapnet.mcts.route(hardware, interaction, {0: 0, 1: 1})


def test_rustworkx_and_edge_lists_work():
    edges, num_qubits = grid(3, 3)
    hardware = rustworkx.PyGraph()
    hardware.add_nodes_from(range(num_qubits))
    hardware.add_edges_from_no_data(edges)
    interaction = [(0, 4), (1, 7), (2, 6), (3, 5)]
    plan = swapnet.mcts.map_and_route(hardware, interaction, params=FAST)
    swapnet.verify_plan(edges, interaction, plan)


def test_an_embeddable_interaction_needs_no_swaps():
    hardware = networkx.path_graph(6)
    interaction = [(0, 1), (1, 2), (2, 3)]
    plan = swapnet.mcts.map_and_route(hardware, interaction, params=FAST)
    assert plan.converged and plan.total_swaps == 0


def test_an_empty_interaction_graph_gives_an_empty_converged_plan():
    hardware = networkx.grid_2d_graph(3, 3)
    interaction = networkx.Graph()
    interaction.add_nodes_from(range(4))
    plan = swapnet.mcts.map_and_route(hardware, interaction, params=FAST)
    assert plan.converged and plan.stages == () and plan.total_swaps == 0


def test_the_plan_is_json_serialisable():
    import json

    hardware, interaction = _hardware_and_interaction()
    plan = swapnet.mcts.map_and_route(hardware, interaction, params=FAST)
    json.dumps(plan.to_dict())


# -- budgets ---------------------------------------------------------------------


@pytest.mark.parametrize("cap", [0, 1, 2])
def test_max_depth_is_a_hard_cap(cap):
    hardware, interaction = _hardware_and_interaction()
    plan = swapnet.mcts.map_and_route(hardware, interaction, params=FAST, max_depth=cap)
    swapnet.verify_plan(hardware, interaction, plan, require_converged=False)
    assert plan.num_swap_layers <= cap
    assert plan.hit_depth_limit == (not plan.converged)
    if cap == 0:
        assert plan.total_swaps == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_an_uncapped_route_reaches_a_far_apart_pair(seed):
    # One pair at the two ends of a 10-qubit line needs 4 layers: more than one layer per
    # interaction, which is what "unlimited" used to mean.
    hardware = networkx.path_graph(10)
    plan = swapnet.mcts.route(
        hardware, [(0, 1)], {0: 0, 1: 9}, seed=seed, params=FAST, max_depth=None
    )
    swapnet.verify_plan(hardware, [(0, 1)], plan)
    assert plan.converged
    assert plan.num_swap_layers >= 4


def test_a_capped_route_covers_at_least_its_layout():
    hardware, interaction = _hardware_and_interaction()
    layout = swapnet.map_layout(
        hardware, interaction, params=swapnet.MapParams(**FAST_MAP), seed=2
    )
    nothing = swapnet.mcts.route(hardware, interaction, layout, params=FAST, max_depth=0)
    some = swapnet.mcts.route(hardware, interaction, layout, params=FAST, max_depth=2)
    assert some.realized_weight >= nothing.realized_weight


def test_the_same_seed_and_simulations_give_the_same_plan():
    hardware, interaction = _hardware_and_interaction()
    one = swapnet.mcts.map_and_route(hardware, interaction, params=FAST, seed=9)
    two = swapnet.mcts.map_and_route(hardware, interaction, params=FAST, seed=9)
    assert one.to_dict() == two.to_dict()


def test_a_short_clock_still_yields_a_verifiable_plan():
    hardware, interaction = _hardware_and_interaction()
    params = swapnet.MctsParams(max_seconds=0.05)
    plan = swapnet.mcts.map_and_route(hardware, interaction, params=params)
    swapnet.verify_plan(hardware, interaction, plan, require_converged=False)


# -- weights -------------------------------------------------------------------------


def test_weighted_accounting_passes_the_verifier():
    """verify_plan recomputes realized_fraction from J^2 and swap_weight from W_ij."""
    hardware, interaction = _hardware_and_interaction()
    rng = random.Random(0)
    for u, v in hardware.edges:
        hardware.edges[u, v]["weight"] = rng.uniform(0.5, 2.0)
    for u, v in interaction.edges:
        interaction.edges[u, v]["weight"] = rng.uniform(0.1, 3.0)
    plan = swapnet.mcts.map_and_route(
        hardware,
        interaction,
        params=FAST,
        edge_weight_attr="weight",
        coupling_attr="weight",
        max_depth=1,
    )
    swapnet.verify_plan(hardware, interaction, plan, require_converged=False)
    assert plan.swap_weight > 0 or plan.total_swaps == 0


def test_map_layout_cost_is_the_quadratic_assignment_objective():
    hardware, interaction = _hardware_and_interaction()
    couplings = {edge: 1.0 + i for i, edge in enumerate(interaction.edges)}
    result = swapnet.mcts.map_layout(
        hardware, interaction, params=FAST, couplings=couplings, max_depth=2
    )
    mean = sum(couplings.values()) / len(couplings)
    distance = dict(networkx.all_pairs_shortest_path_length(hardware))
    expected = sum(
        w / mean * distance[result.layout[a]][result.layout[b]]
        for (a, b), w in couplings.items()
    )
    assert result.cost == pytest.approx(expected)
    assert result.restarts_run >= 1


def test_an_mcts_layout_routes_with_the_milp_router():
    hardware, interaction = _hardware_and_interaction()
    layout = swapnet.mcts.map_layout(hardware, interaction, params=FAST, max_depth=3)
    plan = swapnet.route(hardware, interaction, layout)
    swapnet.verify_plan(hardware, interaction, plan)


def test_initial_layout_seeds_the_search():
    hardware, interaction = _hardware_and_interaction()
    seed_layout = swapnet.map_layout(
        hardware, interaction, params=swapnet.MapParams(**FAST_MAP), seed=2
    )
    plan = swapnet.mcts.map_and_route(
        hardware,
        interaction,
        params=swapnet.MctsParams(max_simulations=1, max_seconds=60.0),
        initial_layout=seed_layout,
        max_depth=0,
    )
    # The seed is the first layout the tree holds, so the result can only be as good.
    alone = swapnet.mcts.route(
        hardware, interaction, seed_layout, params=FAST, max_depth=0
    )
    assert plan.realized_weight >= alone.realized_weight


def test_progress_reports_improvements_and_the_end():
    hardware, interaction = _hardware_and_interaction()
    seen = []
    swapnet.mcts.map_and_route(hardware, interaction, params=FAST, progress=seen.append)
    assert seen and all(isinstance(x, swapnet.mcts.MctsProgress) for x in seen)
    assert seen[-1].simulations == FAST.max_simulations
    assert 0.0 <= seen[-1].best_covered_fraction <= 1.0


def test_params_are_validated():
    with pytest.raises(ValueError, match="objective"):
        swapnet.MctsParams(objective="depth")
    with pytest.raises(ValueError, match="max_seconds"):
        swapnet.MctsParams(max_seconds=0)
    with pytest.raises(ValueError, match="max_simulations"):
        swapnet.MctsParams(max_simulations=0)


# -- plan_schedule -------------------------------------------------------------------


def _problem_and_hardware():
    problem = swapnet.Problem.from_covariance(
        factor_covariance(n=10, seed=3), sigma_scale=0.5, label="factor"
    )
    edges, num_qubits = grid(4, 4)
    errors = {(min(a, b), max(a, b)): 0.001 * (1 + (a + b) % 7) for a, b in edges}
    hardware = swapnet.Hardware.from_error_map(errors, num_qubits=num_qubits)
    return problem, hardware


@pytest.mark.parametrize(
    ("mapper", "router"), [("mcts", "swapnet"), ("swapnet", "mcts"), ("mcts", "mcts")]
)
def test_plan_schedule_takes_either_stage_from_mcts(mapper, router):
    problem, hardware = _problem_and_hardware()
    schedule, plan = swapnet.plan_schedule(
        problem,
        hardware,
        k=2,
        seed=4,
        tilt=None,
        map_params=swapnet.MapParams(**FAST_MAP),
        map_seconds=60.0,
        mapper=mapper,
        router=router,
        mcts_params=FAST,
        return_plan=True,
    )
    # validate=True already checked the budget and, with tilt=None, that the router's
    # realized_fraction is the sum-J^2 coverage: the coupling powers are right.
    assert schedule.num_swap_layers <= 2
    assert schedule.info["mapper"] == mapper and schedule.info["router"] == router
    if router == "mcts":
        assert schedule.info["mcts"]
    assert plan.realized_fraction == pytest.approx(
        problem.covered_fraction(schedule.executed_pairs())
    )


def test_plan_schedule_rejects_an_unknown_stage():
    problem, hardware = _problem_and_hardware()
    with pytest.raises(ValueError, match="router"):
        swapnet.plan_schedule(problem, hardware, k=1, router="sabre")


@pytest.mark.parametrize(
    ("router", "tilt", "resolved"),
    [
        ("mcts", "auto", None),
        ("swapnet", "auto", swapnet.DEFAULT_TILT),
        ("mcts", 4.0, 4.0),
        ("swapnet", None, None),
    ],
)
def test_resolve_tilt_defaults_per_router_and_honours_explicit_values(
    router, tilt, resolved
):
    assert swapnet.plan.resolve_tilt(tilt, router) == resolved


def test_plan_schedule_defaults_the_mcts_router_to_the_untilted_objective():
    problem, hardware = _problem_and_hardware()
    schedule = swapnet.plan_schedule(
        problem,
        hardware,
        k=2,
        seed=4,
        map_params=swapnet.MapParams(**FAST_MAP),
        router="mcts",
        mcts_params=FAST,
    )
    assert schedule.info["tilt"] is None


def test_plan_schedule_rejects_an_unknown_tilt_string():
    problem, hardware = _problem_and_hardware()
    with pytest.raises(ValueError, match="tilt"):
        swapnet.plan_schedule(problem, hardware, k=1, tilt="none")


def test_the_mcts_sweep_plans_every_budget():
    problem, hardware = _problem_and_hardware()
    plans = swapnet.plan_schedule_sweep(
        problem,
        hardware,
        [0, 1, 2],
        seed=4,
        mapper="mcts",
        router="mcts",
        mcts_params=FAST,
        map_seconds=60.0,
    )
    for k, schedule in plans.items():
        assert schedule.num_swap_layers <= k
        assert schedule.info["k"] == k


def test_the_sweep_plans_every_budget_for_the_mcts_mapper_alone():
    # The MCTS mapper chooses its layout for the budget, so the sweep must not truncate a
    # schedule planned for the largest one.
    problem, hardware = _problem_and_hardware()
    common = dict(
        seed=4,
        mapper="mcts",
        router="swapnet",
        mcts_params=FAST,
        map_seconds=60.0,
    )
    plans = swapnet.plan_schedule_sweep(problem, hardware, [0, 3], **common)
    for k, schedule in plans.items():
        alone = swapnet.plan_schedule(problem, hardware, k, **common)
        assert schedule.info["k"] == k
        assert "truncated_to" not in schedule.info
        assert schedule.executed_pairs() == alone.executed_pairs()


@pytest.mark.parametrize(
    ("mapper", "router", "tilt", "resolved"),
    [("mcts", "mcts", "auto", None), ("swapnet", "mcts", "auto", None)],
)
def test_a_problem_without_couplings_records_the_mcts_stages(
    mapper, router, tilt, resolved
):
    # Mapping and routing are skipped, but info still says what was asked for, with the
    # tilt resolved for the router.
    problem = swapnet.Problem(n=3, couplings={})
    _, hardware = _problem_and_hardware()
    with pytest.warns(swapnet.plan.DefaultLayoutWarning):
        schedule = swapnet.plan_schedule(
            problem, hardware, k=2, mapper=mapper, router=router, tilt=tilt
        )
    assert schedule.executed_pairs() == []
    assert schedule.info["mapper"] == mapper
    assert schedule.info["router"] == router
    assert schedule.info["tilt"] is resolved


# -- the search internals ----------------------------------------------------------


def test_equal_coverage_prefers_the_cheaper_schedule():
    assert _search.improves_partial(0.5, 3.0, 0.5, 4.0)
    assert not _search.improves_partial(0.5, 4.0, 0.5, 3.0)
    # float noise from summing priorities in another order still counts as a tie
    assert _search.improves_partial(0.1 + 0.2, 1.0, 0.3, 2.0)
    assert not _search.improves_partial(0.1 + 0.2, 3.0, 0.3, 2.0)
    # more coverage wins whatever it costs; less never does
    assert _search.improves_partial(0.6, 9.0, 0.5, 1.0)
    assert not _search.improves_partial(0.4, 0.0, 0.5, 1.0)


def _random_problem(seed: int):
    rng = random.Random(seed)
    hardware = _heavy_hex_like()
    interaction = networkx.gnm_random_graph(9, 14, seed=seed)
    view = swapnet.as_graph_view(hardware)
    edges = list(swapnet.as_graph_view(interaction).edges)
    masses = [rng.uniform(0.1, 2.0) for _ in edges]
    problem = _search.build_problem(
        view.num_vertices,
        view.edges,
        swapnet._core.bfs_all_pairs(view.core),
        edges,
        masses,
    )
    return problem, rng


def _random_layers(problem, rng, count):
    layers = []
    for _ in range(count):
        used, layer = set(), []
        for a, b in rng.sample(problem.topology_edges, len(problem.topology_edges)):
            if a not in used and b not in used and rng.random() < 0.4:
                layer.append((a, b))
                used.update((a, b))
        if layer:
            layers.append(tuple(layer))
    return layers


@pytest.mark.parametrize("seed", range(5))
def test_incremental_state_matches_a_fresh_recount(seed):
    problem, rng = _random_problem(seed)
    layout = list(range(problem.num_qubits))
    rng.shuffle(layout)
    state = _search.initial_state(problem, layout)
    covered = state.covered
    for layer in _random_layers(problem, rng, 8):
        state = _search.advance(problem, state, layer)
        fresh = _search.initial_state(problem, state.assignment)
        covered |= fresh.covered
        assert state.covered == covered
        priority = sum(
            problem.priorities[bit]
            for bit in range(len(problem.edges))
            if covered >> bit & 1
        )
        potential = sum(
            problem.priorities[bit]
            * (problem.distance[state.assignment[a]][state.assignment[b]] - 1)
            for bit, (a, b) in enumerate(problem.edges)
            if not covered >> bit & 1
        )
        assert state.covered_priority == pytest.approx(priority)
        assert state.potential == pytest.approx(potential)


@pytest.mark.parametrize("seed", range(5))
def test_pruning_never_loses_coverage_or_adds_cost(seed):
    problem, rng = _random_problem(seed)
    layout = list(range(problem.num_qubits))
    rng.shuffle(layout)
    layers = _random_layers(problem, rng, 10)
    pruned = _prune.prune(problem, layout, layers)
    before = _prune.witnesses(problem, layout, layers)
    after = _prune.witnesses(problem, layout, pruned)
    assert set(before) <= set(after)
    assert len(pruned) <= len(layers)
    assert sum(map(len, pruned)) <= sum(map(len, layers))


def test_pruning_removes_a_swap_nobody_needs():
    hardware = swapnet.as_graph_view(networkx.path_graph(4))
    problem = _search.build_problem(
        4, hardware.edges, swapnet._core.bfs_all_pairs(hardware.core), [(0, 1)], None
    )
    # Slots 0 and 1 start adjacent; the swap of the idle pair (2, 3) buys nothing.
    assert _prune.prune(problem, [0, 1, 2, 3], [((2, 3),)]) == ()


@pytest.mark.parametrize("seed", range(3))
def test_the_lower_bound_never_exceeds_a_found_schedule(seed):
    problem, rng = _random_problem(seed)
    layout = list(range(problem.num_qubits))
    rng.shuffle(layout)
    state = _search.initial_state(problem, layout)
    suffix, final = _search.rollout(
        problem, state, 200, random.Random(seed), 2.0, "layers", float("inf")
    )
    assert final.covered == problem.full_mask
    assert _search.lower_bound(problem, state) <= len(suffix)
