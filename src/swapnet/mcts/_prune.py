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

"""Drop the SWAPs a schedule's covered interactions do not need, then re-layer ASAP.

A *witness* of a covered interaction ``(u, v)`` is the first state ``t`` (0 is the
initial layout) at which ``u`` and ``v`` sit on adjacent qubits. Slot ``x`` has the
*deadline* ``d_x``, the latest witness among its interactions (none without any).

1. **Keep only the swaps of slots that still have to be somewhere.** A swap of layer
   ``l`` (between states ``l`` and ``l + 1``) is kept iff one of the two slots it
   exchanges has ``l < d_x``. By induction on the state, every slot ``x`` then sits on the
   same qubit in both schedules at every state ``s <= d_x``, so each witness survives.
   A subset of a matching is a matching.
2. **Re-layer as soon as possible.** The kept swaps plus one zero-duration interaction per
   witness form a circuit on the qubit wires. Placing every gate at the earliest time its
   wires allow keeps the order of the gates on every wire, so each gate still sees the
   same occupants, and no gate moves later, so the schedule never gets longer.

The covered set can only grow. This is the pruning of bright-path-bounds
(``routing.pruning``), on integer data. :func:`prune` checks its own result.
"""

from __future__ import annotations

from collections.abc import Sequence

from ._search import Layer, SearchProblem


def _occupants(initial: Sequence[int], layers: Sequence[Layer]) -> list[list[int]]:
    """``occupant[s][qubit]`` -> slot, at every state ``s``."""
    occupant = [0] * len(initial)
    for slot, qubit in enumerate(initial):
        occupant[qubit] = slot
    states = [list(occupant)]
    for layer in layers:
        for a, b in layer:
            occupant[a], occupant[b] = occupant[b], occupant[a]
        states.append(list(occupant))
    return states


def witnesses(
    problem: SearchProblem, initial: Sequence[int], layers: Sequence[Layer]
) -> dict[int, int]:
    """Interaction index -> the first state at which it is adjacent."""
    assignment = list(initial)
    first: dict[int, int] = {}
    for bit, (a, b) in enumerate(problem.edges):
        if assignment[b] in problem.adjacent[assignment[a]]:
            first[bit] = 0
    occupant = [0] * len(initial)
    for slot, qubit in enumerate(initial):
        occupant[qubit] = slot
    for state, layer in enumerate(layers, start=1):
        moved = []
        for a, b in layer:
            slot_a, slot_b = occupant[a], occupant[b]
            occupant[a], occupant[b] = slot_b, slot_a
            assignment[slot_a], assignment[slot_b] = b, a
            moved += (slot_a, slot_b)
        for slot in moved:
            for bit in problem.incident[slot]:
                if bit in first:
                    continue
                u, v = problem.edges[bit]
                if assignment[v] in problem.adjacent[assignment[u]]:
                    first[bit] = state
    return first


def prune(
    problem: SearchProblem, initial: Sequence[int], layers: Sequence[Layer]
) -> tuple[Layer, ...]:
    """The pruned, re-layered schedule: never longer, never less coverage."""
    layers = [tuple(layer) for layer in layers]
    if not layers:
        return ()
    first = witnesses(problem, initial, layers)
    deadline = [-1] * len(initial)
    for bit, state in first.items():
        for slot in problem.edges[bit]:
            deadline[slot] = max(deadline[slot], state)

    states = _occupants(initial, layers)
    kept = [
        [
            (a, b)
            for a, b in layer
            if level < max(deadline[states[level][a]], deadline[states[level][b]])
        ]
        for level, layer in enumerate(layers)
    ]

    seat_of = []
    for occupant in _occupants(initial, kept):
        position = [0] * len(occupant)
        for qubit, slot in enumerate(occupant):
            position[slot] = qubit
        seat_of.append(position)
    by_state: dict[int, list[int]] = {}
    for bit, state in first.items():
        by_state.setdefault(state, []).append(bit)
    last_swap = [0] * len(initial)
    last_meet = [0] * len(initial)
    levels: dict[int, list[tuple[int, int]]] = {}
    for state in range(len(kept) + 1):
        for bit in by_state.get(state, ()):
            u, v = problem.edges[bit]
            p, q = seat_of[state][u], seat_of[state][v]
            if q not in problem.adjacent[p]:
                raise AssertionError("swap pruning lost a covered interaction")
            meet = max(last_swap[p], last_swap[q])
            last_meet[p] = max(last_meet[p], meet)
            last_meet[q] = max(last_meet[q], meet)
        if state == len(kept):
            break
        for a, b in kept[state]:
            level = max(last_swap[a], last_swap[b], last_meet[a], last_meet[b]) + 1
            last_swap[a] = last_swap[b] = level
            levels.setdefault(level, []).append((a, b))
    result = tuple(tuple(sorted(levels[level])) for level in sorted(levels))

    after = witnesses(problem, initial, result)
    if not set(first) <= set(after):
        raise AssertionError("swap pruning lost a covered interaction")
    if len(result) > len(layers) or sum(map(len, result)) > sum(map(len, layers)):
        raise AssertionError("swap pruning lengthened the schedule")
    return result
