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

"""The joint layout-and-routing Monte Carlo tree search, on index-level data.

Everything here works on consecutive integers: physical qubits ``0..N-1`` and logical
slots ``0..N-1``, the first ``n`` of which carry interaction-graph vertices and the rest
are ancillas. An *assignment* maps slot -> physical qubit and is always a full
permutation, because SWAPs move idle qubits too. Labels, weights normalisation and the
result dataclasses live in :mod:`swapnet.mcts.api`.

THE PROBLEM IT SOLVES
---------------------

One QAOA cost layer: every interaction ``(a, b)`` must have its endpoints on adjacent
qubits at least once, in any order (the terms commute). A *state* is the assignment after
some SWAP layers plus the set of interactions that have been adjacent so far, initial
layout included. Under a layer cap the goal becomes the largest covered ``sum w^2``.

THE SEARCH
----------

The tree's root proposes initial layouts (when the layout is free); below a layout every
edge is one layer of disjoint SWAPs, proposed by distance votes. A simulation selects a
path by UCT with progressive widening, expands one new child, completes the remaining
coverage with a greedy rollout, and backs up the best reward seen. Complete schedules earn
``1 + quality`` and incomplete ones at most ``0.99``, so every completion outranks every
partial state. A lower bound on the layers still needed prunes branches once a complete
schedule exists.

This is the classical core of the bright-path-bounds planner (``joint_mcts``), generalised
from a rectangular grid to any connected coupling graph: Manhattan distances become BFS
hop counts, grid neighbours become the coupling graph's adjacency, and the grid degree in
the lower bound becomes the device's maximum degree. Coverage and the distance potential
are updated incrementally, from the interactions of the qubits a layer moves.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

Layer = tuple[tuple[int, int], ...]

# Selection, widening and batching constants of the planner. They are fixed rather than
# exposed: see MctsParams for the evidence behind each choice.
_WIDENING_COEFFICIENT = 2.0
_WIDENING_EXPONENT = 0.5
_BATCH_SIZE = 8
_GUIDANCE_SCALES = (0.0, 1.0, 2.0)
# Layer-scoring weight of one newly covered unit against one unit of distance potential.
_COVERAGE_BONUS = 30.0
# UCT exploration and children per expansion: the measured best (see MctsParams).
_EXPLORATION = 1.4
_CANDIDATES = 4
_DETOUR_PROBABILITY = 0.35


# --------------------------------------------------------------------------- problem


@dataclass(frozen=True)
class SearchProblem:
    """The device and the interactions, as integers. Built once per call."""

    num_qubits: int
    # Sorted neighbour tuple per physical qubit, and the same as sets for lookups.
    neighbors: tuple[tuple[int, ...], ...]
    adjacent: tuple[frozenset[int], ...]
    topology_edges: tuple[tuple[int, int], ...]
    distance: Sequence[Sequence[int]]
    # Interaction edges between logical slots, and, per slot, the indices of its edges.
    edges: tuple[tuple[int, int], ...]
    incident: tuple[tuple[int, ...], ...]
    # Mean-1 coverage priority per interaction: its share of sum w^2. All ones unweighted.
    priorities: tuple[float, ...]
    # Mean-1 cost per hardware edge, keyed by the sorted pair; None when unweighted.
    swap_costs: dict[tuple[int, int], float] | None = None

    @property
    def full_mask(self) -> int:
        return (1 << len(self.edges)) - 1

    @property
    def max_degree(self) -> int:
        return max((len(n) for n in self.neighbors), default=0)

    def swap_cost(self, a: int, b: int) -> float:
        if self.swap_costs is None:
            return 1.0
        return self.swap_costs[(a, b) if a < b else (b, a)]

    def layer_cost(self, layer: Layer) -> float:
        if self.swap_costs is None:
            return float(len(layer))
        return math.fsum(self.swap_cost(a, b) for a, b in layer)


def build_problem(
    num_qubits: int,
    topology_edges: Sequence[tuple[int, int]],
    distance: Sequence[Sequence[int]],
    edges: Sequence[tuple[int, int]],
    masses: Sequence[float] | None,
    swap_costs: Sequence[float] | None = None,
) -> SearchProblem:
    """Index the inputs. ``masses`` are per-interaction ``w^2`` values, any scale."""
    neighbor_sets: list[set[int]] = [set() for _ in range(num_qubits)]
    canonical = []
    for a, b in topology_edges:
        neighbor_sets[a].add(b)
        neighbor_sets[b].add(a)
        canonical.append((a, b) if a < b else (b, a))
    incident: list[list[int]] = [[] for _ in range(num_qubits)]
    for bit, (a, b) in enumerate(edges):
        incident[a].append(bit)
        incident[b].append(bit)
    if masses is None or not edges:
        priorities = (1.0,) * len(edges)
    else:
        values = [abs(float(m)) for m in masses]
        mean = math.fsum(values) / len(values)
        priorities = tuple(v / mean for v in values) if mean > 0 else (1.0,) * len(edges)
    costs = None
    if swap_costs is not None:
        costs = dict(zip(canonical, (float(c) for c in swap_costs), strict=True))
    return SearchProblem(
        num_qubits=num_qubits,
        neighbors=tuple(tuple(sorted(s)) for s in neighbor_sets),
        adjacent=tuple(frozenset(s) for s in neighbor_sets),
        topology_edges=tuple(canonical),
        distance=distance,
        edges=tuple((int(a), int(b)) for a, b in edges),
        incident=tuple(tuple(bits) for bits in incident),
        priorities=priorities,
        swap_costs=costs,
    )


# ----------------------------------------------------------------------------- state


@dataclass(frozen=True)
class State:
    """An assignment, the interactions covered so far, and running totals.

    ``covered_priority`` is the summed priority of the covered interactions (a count when
    unweighted) and ``potential`` the priority-weighted ``max(0, distance - 1)`` over the
    uncovered ones: how far the rest still has to travel.
    """

    assignment: tuple[int, ...]
    occupant: tuple[int, ...]
    covered: int
    depth: int
    swaps: int
    cost: float
    covered_priority: float
    potential: float


def initial_state(problem: SearchProblem, assignment: Sequence[int]) -> State:
    assignment = tuple(int(q) for q in assignment)
    if sorted(assignment) != list(range(problem.num_qubits)):
        raise ValueError("a layout must be a full permutation of the hardware qubits")
    occupant = [0] * problem.num_qubits
    for slot, physical in enumerate(assignment):
        occupant[physical] = slot
    covered = 0
    covered_priority = 0.0
    potential = 0.0
    for bit, (a, b) in enumerate(problem.edges):
        pa, pb = assignment[a], assignment[b]
        if pb in problem.adjacent[pa]:
            covered |= 1 << bit
            covered_priority += problem.priorities[bit]
        else:
            potential += problem.priorities[bit] * (problem.distance[pa][pb] - 1)
    return State(
        assignment, tuple(occupant), covered, 0, 0, 0.0, covered_priority, potential
    )


def advance(problem: SearchProblem, state: State, layer: Layer) -> State:
    """Apply one SWAP layer; only the interactions of moved slots can change."""
    assignment = list(state.assignment)
    occupant = list(state.occupant)
    moved: list[int] = []
    for a, b in layer:
        slot_a, slot_b = occupant[a], occupant[b]
        occupant[a], occupant[b] = slot_b, slot_a
        assignment[slot_a], assignment[slot_b] = b, a
        moved.append(slot_a)
        moved.append(slot_b)
    covered = state.covered
    covered_priority = state.covered_priority
    potential = state.potential
    seen: set[int] = set()
    distance = problem.distance
    for slot in moved:
        for bit in problem.incident[slot]:
            if bit in seen or covered >> bit & 1:
                continue
            seen.add(bit)
            u, v = problem.edges[bit]
            before_u, before_v = state.assignment[u], state.assignment[v]
            weight = problem.priorities[bit]
            potential -= weight * (distance[before_u][before_v] - 1)
            after_u, after_v = assignment[u], assignment[v]
            if after_v in problem.adjacent[after_u]:
                covered |= 1 << bit
                covered_priority += weight
            else:
                potential += weight * (distance[after_u][after_v] - 1)
    return State(
        tuple(assignment),
        tuple(occupant),
        covered,
        state.depth + 1,
        state.swaps + len(layer),
        state.cost + problem.layer_cost(layer),
        covered_priority,
        max(0.0, potential),
    )


def advance_all(problem: SearchProblem, state: State, layers: Sequence[Layer]) -> State:
    for layer in layers:
        state = advance(problem, state, layer)
    return state


def lower_bound(problem: SearchProblem, state: State) -> int:
    """Layers still needed, at least: a valid floor on any connected coupling graph.

    Three counts, each a floor. Two slots at distance ``d`` close at most two hops per
    layer. A slot meets at most ``max_degree`` partners per state, and the covered set
    gains at most one interaction per hardware edge per state.
    """
    remaining = 0
    farthest = 0
    pending = [0] * problem.num_qubits
    for bit, (a, b) in enumerate(problem.edges):
        if state.covered >> bit & 1:
            continue
        remaining += 1
        d = problem.distance[state.assignment[a]][state.assignment[b]]
        farthest = max(farthest, d // 2)
        pending[a] += 1
        pending[b] += 1
    if not remaining:
        return 0
    delta = max(1, problem.max_degree)
    incident = max((count + delta - 1) // delta for count in pending)
    capacity = (remaining + len(problem.topology_edges) - 1) // len(
        problem.topology_edges
    )
    return max(farthest, incident, capacity)


# ------------------------------------------------------------------------ heuristics


def greedy_layout(
    problem: SearchProblem, rng: random.Random, deadline: float, fallback: tuple[int, ...]
) -> tuple[int, ...]:
    """Place the slot most strongly tied to the placed ones, nearest to them.

    A slot's tie to the placed slots is the summed priority of its interactions with them
    (ties broken by its total priority, then its index); its qubit minimises the
    priority-weighted hop distance to them (ties: higher qubit degree, then a random draw,
    one per available qubit). Unweighted, the priorities are 1 and this is the degree
    greedy; weighted, heavy pairs are placed first and closest.
    """
    size = problem.num_qubits
    ties: list[dict[int, float]] = [{} for _ in range(size)]
    for bit, (a, b) in enumerate(problem.edges):
        weight = problem.priorities[bit]
        ties[a][b] = ties[a].get(b, 0.0) + weight
        ties[b][a] = ties[b].get(a, 0.0) + weight
    strength = [math.fsum(tie.values()) for tie in ties]
    attraction = [0.0] * size
    available = set(range(size))
    unplaced = set(range(size))
    placed: dict[int, int] = {}
    distance = problem.distance
    while unplaced:
        if time.perf_counter() >= deadline:
            return fallback
        node = max(unplaced, key=lambda i: (attraction[i], strength[i], -i))
        known = [(placed[j], w) for j, w in ties[node].items() if j in placed]
        seat = min(
            sorted(available),
            key=lambda q: (
                sum(w * distance[q][p] for p, w in known),
                -len(problem.neighbors[q]),
                rng.random(),
            ),
        )
        placed[node] = seat
        available.remove(seat)
        unplaced.remove(node)
        for j, w in ties[node].items():
            attraction[j] += w
    return tuple(placed[i] for i in range(size))


def layout_proposals(
    problem: SearchProblem, reference: tuple[int, ...], seed: int, deadline: float
):
    """The greedy layout first, then mutations of ``reference`` (the incumbent's layout).

    A mutation shuffles the whole layout with probability 1/4, and otherwise exchanges one
    to eight random pairs of slots.
    """
    rng = random.Random(seed)
    yield greedy_layout(problem, rng, deadline, reference)
    while time.perf_counter() < deadline:
        values = list(reference)
        if rng.random() < 0.25:
            rng.shuffle(values)
        elif len(values) > 1:
            for _ in range(rng.randint(1, min(8, len(values)))):
                a, b = rng.sample(range(len(values)), 2)
                values[a], values[b] = values[b], values[a]
        yield tuple(values)


def candidate_layers(
    problem: SearchProblem, state: State, rng: random.Random
) -> tuple[Layer, ...]:
    """Distance-vote matchings, a single best swap, and a random detour.

    Every uncovered interaction votes for each swap that brings one endpoint one hop
    closer to the other, under four weightings (1, ``d^2``, ``1/d``, a random draw), each
    scaled by the interaction's priority; each weighting is packed greedily into disjoint
    swaps. A random matching (each free coupling with probability 0.35) keeps detours
    available.
    """
    votes: list[dict[tuple[int, int], float]] = [{}, {}, {}, {}]
    distance = problem.distance
    for bit, (a, b) in enumerate(problem.edges):
        if state.covered >> bit & 1:
            continue
        left, right = state.assignment[a], state.assignment[b]
        d = distance[left][right]
        weight = problem.priorities[bit]
        weights = (weight, weight * d * d, weight / d, weight * rng.uniform(0.2, 2.0))
        for mover, target in ((left, right), (right, left)):
            for seat in problem.neighbors[mover]:
                if distance[seat][target] >= d:
                    continue
                swap = (mover, seat) if mover < seat else (seat, mover)
                for vote, value in zip(votes, weights, strict=True):
                    vote[swap] = vote.get(swap, 0.0) + value
    layers: list[Layer] = []
    for vote in votes:
        used: set[int] = set()
        packed = []
        for swap in sorted(vote, key=lambda edge: (-vote[edge], rng.random())):
            if swap[0] not in used and swap[1] not in used:
                packed.append(swap)
                used.update(swap)
        if packed:
            layers.append(tuple(sorted(packed)))
    if votes[0]:
        layers.append((rng.choice(sorted(votes[0])),))
    shuffled = list(problem.topology_edges)
    rng.shuffle(shuffled)
    used = set()
    detour = []
    for swap in shuffled:
        if (
            swap[0] not in used
            and swap[1] not in used
            and rng.random() < _DETOUR_PROBABILITY
        ):
            detour.append(swap)
            used.update(swap)
    if detour:
        layers.append(tuple(sorted(detour)))
    return tuple(dict.fromkeys(layers))


def choose_layer(
    problem: SearchProblem,
    state: State,
    rng: random.Random,
    guidance: float,
    objective: str,
) -> Layer:
    """Pick a candidate layer: at random at guidance 0, else from the top of a ranking.

    The ranking prefers more covered priority, then less distance potential, then fewer
    swaps. For ``objective="swaps"`` it ranks by progress per unit of SWAP cost instead,
    ``(30 * new coverage + potential drop) / cost``, so a big matching pays for its moves.
    Positive guidance takes the top layer with probability ``g / (1 + g)``, else one of
    the top three uniformly.
    """
    candidates = candidate_layers(problem, state, rng)
    if not candidates:
        return ()
    if guidance == 0:
        return rng.choice(candidates)
    ranked = []
    for layer in candidates:
        after = advance(problem, state, layer)
        ranked.append(
            (-after.covered_priority, after.potential, len(layer), layer, after.cost)
        )
    ranked.sort(key=lambda item: item[:4])
    if objective == "swaps":
        before_covered = state.covered_priority
        before_potential = state.potential

        def progress(item) -> float:
            gain = _COVERAGE_BONUS * (-item[0] - before_covered)
            return (gain + before_potential - item[1]) / max(1.0, item[4] - state.cost)

        ranked.sort(key=lambda item: (-progress(item), item[2], item[1], item[3]))
    if rng.random() < guidance / (1 + guidance):
        return ranked[0][3]
    return ranked[rng.randrange(min(3, len(ranked)))][3]


def rollout(
    problem: SearchProblem,
    state: State,
    remaining_layers: int,
    rng: random.Random,
    guidance: float,
    objective: str,
    deadline: float,
) -> tuple[tuple[Layer, ...], State]:
    """Greedy completion, at guidance at least 2, until covered, capped or out of time.

    A layer is not started when the previous one says it would end past the deadline.
    """
    guidance = max(2.0, guidance)
    full = problem.full_mask
    suffix: list[Layer] = []
    step_seconds = 0.0
    while len(suffix) < remaining_layers and state.covered != full:
        started = time.perf_counter()
        if started + step_seconds >= deadline:
            break
        layer = choose_layer(problem, state, rng, guidance, objective)
        if not layer:
            break
        suffix.append(layer)
        state = advance(problem, state, layer)
        step_seconds = time.perf_counter() - started
    return tuple(suffix), state


# ----------------------------------------------------------------------------- tree


@dataclass
class _Node:
    state: State | None
    initial: tuple[int, ...] = ()
    prefix: tuple[Layer, ...] = ()
    children: list[_Node] = field(default_factory=list)
    visits: int = 0
    in_flight: int = 0
    best_reward: float = 0.0
    widen_after: int = 0
    bound: int | None = None

    def floor(self, problem: SearchProblem) -> int:
        if self.bound is None:
            assert self.state is not None
            self.bound = lower_bound(problem, self.state)
        return self.bound


@dataclass(frozen=True)
class SearchOutcome:
    """What the search found. ``complete`` is the best full schedule, if any."""

    complete: tuple[tuple[int, ...], tuple[Layer, ...]] | None
    best: tuple[tuple[int, ...], tuple[Layer, ...]]
    simulations: int
    layouts_explored: int
    nodes: int
    elapsed_seconds: float
    termination: str
    maximum_layers: int


@dataclass(frozen=True)
class SearchProgress:
    simulations: int
    elapsed_seconds: float
    layouts_explored: int
    best_covered_priority: float
    total_priority: float
    best_complete_cost: float | None


def _rank(objective: str, state: State) -> tuple[float, float]:
    if objective == "swaps":
        return (state.cost, float(state.depth))
    return (float(state.depth), state.cost)


def improves_partial(
    covered: float, cost: float, best_covered: float, best_cost: float
) -> bool:
    """Whether a schedule covering ``covered`` at SWAP cost ``cost`` beats the incumbent.

    Coverage first; at equal coverage (up to float noise from summing in another order)
    the cheaper schedule wins, since every SWAP costs fidelity on hardware.
    """
    if math.isclose(covered, best_covered, rel_tol=1e-12, abs_tol=1e-12):
        return cost < best_cost
    return covered > best_covered


def _terminal_reward(cost: float, reference: float) -> float:
    """1.5 for the reference cost, 2 for a free plan; always above any partial reward."""
    return 1.0 + max(0.0, min(1.0, 1.0 - cost / (2 * max(1.0, reference))))


def search(
    problem: SearchProblem,
    *,
    input_layout: tuple[int, ...],
    optimize_layout: bool,
    maximum_layers: int,
    objective: str,
    max_simulations: int,
    max_seconds: float,
    seed: int,
    progress: Callable[[SearchProgress], None] | None = None,
    reference_layers: int | None = None,
) -> SearchOutcome:
    """Run the tree search; see the module docstring.

    ``reference_layers`` sets the cost scale of complete-schedule rewards before any
    complete schedule exists; it defaults to ``maximum_layers``. An uncapped call passes
    a cap that is safe but loose, and a smaller, typical scale here, so the cap does not
    flatten the rewards.

    ``objective`` is ``"swaps"`` or ``"layers"`` (how complete schedules are ranked, and
    how incomplete states are valued: covered share plus a distance bonus) or
    ``"coverage"`` (incomplete states valued by their covered ``sum w^2`` share alone).
    """
    started = time.perf_counter()
    deadline = started + max_seconds
    rng = random.Random(seed)
    full = problem.full_mask
    total_priority = math.fsum(problem.priorities)

    input_node = _Node(initial_state(problem, input_layout), input_layout)
    root = _Node(None, children=[input_node]) if optimize_layout else input_node
    nodes = 2 if optimize_layout else 1
    layouts_explored = 1
    simulations = 0

    complete: tuple[tuple[int, ...], tuple[Layer, ...]] | None = None
    complete_rank: tuple[float, float] | None = None
    best = (input_layout, ())
    best_covered = input_node.state.covered_priority  # type: ignore[union-attr]
    best_cost = 0.0

    def report() -> None:
        if progress is not None:
            progress(
                SearchProgress(
                    simulations,
                    time.perf_counter() - started,
                    layouts_explored,
                    best_covered,
                    total_priority,
                    None if complete_rank is None else complete_rank[0],
                )
            )

    def observe(
        state: State, initial: tuple[int, ...], layers: tuple[Layer, ...]
    ) -> None:
        nonlocal complete, complete_rank, best, best_covered, best_cost
        improved = False
        if state.covered == full:
            rank = _rank(objective, state)
            if complete_rank is None or rank < complete_rank:
                complete, complete_rank = (initial, layers), rank
                improved = True
        if improves_partial(state.covered_priority, state.cost, best_covered, best_cost):
            best, best_covered = (initial, layers), state.covered_priority
            best_cost = state.cost
            improved = True
        if improved:
            report()

    observe(input_node.state, input_layout, ())  # type: ignore[arg-type]
    reference = (
        max(1.0, complete_rank[0])
        if complete_rank is not None
        else max(1, maximum_layers if reference_layers is None else reference_layers)
        * (max(1, problem.num_qubits // 2) if objective == "swaps" else 1)
    )

    def partial_reward(state: State) -> float:
        share = state.covered_priority / max(total_priority, 1e-300)
        if objective == "coverage":
            return min(0.99, 0.99 * share)
        return min(0.99, 0.9 * share + 0.09 / (1 + state.potential))

    def terminal(node: _Node, prune: bool) -> bool:
        state = node.state
        if state is None:
            return False
        return (
            state.covered == full
            or state.depth >= maximum_layers
            or (prune and state.depth + node.floor(problem) > maximum_layers)
        )

    def select(prune: bool) -> list[_Node]:
        path = [root]
        node = root
        while not terminal(node, prune):
            effective = node.visits + node.in_flight
            width = max(
                1,
                math.ceil(_WIDENING_COEFFICIENT * (effective + 1) ** _WIDENING_EXPONENT),
            )
            if not node.children or (
                len(node.children) + node.in_flight < width
                and effective >= node.widen_after
            ):
                return path

            def score(child: _Node, effective: int = effective) -> float:
                visits = child.visits + child.in_flight
                if not visits:
                    return math.inf
                bonus = math.sqrt(math.log(effective + 2) / visits)
                return child.best_reward + _EXPLORATION * bonus

            node = max(node.children, key=score)
            path.append(node)
        return path

    termination = "simulation_limit"
    if complete_rank is not None and complete_rank == (0.0, 0.0):
        termination = "zero_cost"
    batch_seconds = 0.005
    while termination == "simulation_limit" and simulations < max_simulations:
        if time.perf_counter() + batch_seconds >= deadline:
            termination = "time_limit"
            break
        batch_started = time.perf_counter()
        # Until a complete schedule exists, a state that cannot finish inside the cap is
        # still worth expanding for its coverage, so the bound only prunes afterwards.
        prune = complete is not None
        paths = []
        for _ in range(min(_BATCH_SIZE, max_simulations - simulations)):
            path = select(prune)
            for node in path:
                node.in_flight += 1
            paths.append(path)
        reserved = [tuple(path) for path in paths]

        # Layout expansion at the root.
        for path in paths:
            parent = path[-1]
            if parent.state is not None:
                continue
            existing = {child.initial for child in parent.children}
            reference_layout = complete[0] if complete is not None else input_layout
            proposals = layout_proposals(
                problem, reference_layout, rng.getrandbits(63), deadline
            )
            for _, layout in zip(range(_CANDIDATES), proposals, strict=False):
                if layout in existing:
                    continue
                child = _Node(initial_state(problem, layout), layout)
                parent.children.append(child)
                path.append(child)
                nodes += 1
                layouts_explored += 1
                observe(child.state, layout, ())  # type: ignore[arg-type]
                break
            if path[-1] is parent:
                parent.widen_after = parent.visits + _BATCH_SIZE
                path.append(min(parent.children, key=lambda child: child.visits))

        # Block expansion: one new layer below each leaf that can still grow.
        for index, path in enumerate(paths):
            leaf = path[-1]
            state = leaf.state
            assert state is not None
            if (
                len(path) > len(reserved[index])
                or state.covered == full
                or state.depth >= maximum_layers
                or (prune and state.depth + leaf.floor(problem) > maximum_layers)
            ):
                continue
            local = random.Random(rng.getrandbits(63))
            guidance = rng.choice(_GUIDANCE_SCALES)
            existing = {child.prefix for child in leaf.children}
            for _ in range(_CANDIDATES):
                if time.perf_counter() >= deadline:
                    break
                layer = choose_layer(problem, state, local, guidance, objective)
                if not layer:
                    break
                prefix = (*leaf.prefix, layer)
                if prefix in existing:
                    continue
                child = _Node(advance(problem, state, layer), leaf.initial, prefix)
                leaf.children.append(child)
                path.append(child)
                nodes += 1
                if child.state.covered != full:  # type: ignore[union-attr]
                    observe(child.state, leaf.initial, prefix)  # type: ignore[arg-type]
                break
            else:
                leaf.widen_after = leaf.visits + _BATCH_SIZE

        # Rollouts and backup.
        for path in paths:
            leaf = path[-1]
            state = leaf.state
            assert state is not None
            remaining = maximum_layers - state.depth
            suffix: tuple[Layer, ...] = ()
            final = state
            if (
                state.covered != full
                and remaining > 0
                and (not prune or leaf.floor(problem) <= remaining)
                and time.perf_counter() < deadline
            ):
                suffix, final = rollout(
                    problem,
                    state,
                    remaining,
                    random.Random(rng.getrandbits(63)),
                    rng.choice(_GUIDANCE_SCALES),
                    objective,
                    deadline,
                )
            layers = (*leaf.prefix, *suffix)
            observe(final, leaf.initial, layers)
            if final.covered == full:
                reward = _terminal_reward(_rank(objective, final)[0], reference)
            else:
                reward = partial_reward(final)
            for node in path:
                node.visits += 1
                node.best_reward = max(node.best_reward, reward)
        for path in reserved:
            for node in path:
                node.in_flight -= 1
        simulations += len(paths)
        batch_seconds = max(
            batch_seconds * 0.8, (time.perf_counter() - batch_started) * 1.2
        )
        if complete_rank == (0.0, 0.0):
            termination = "zero_cost"
    if termination == "simulation_limit" and time.perf_counter() >= deadline:
        termination = "time_limit"
    outcome = SearchOutcome(
        complete=complete,
        best=complete if complete is not None else best,
        simulations=simulations,
        layouts_explored=layouts_explored,
        nodes=nodes,
        elapsed_seconds=time.perf_counter() - started,
        termination=termination,
        maximum_layers=maximum_layers,
    )
    report()
    return outcome
