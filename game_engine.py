"""
Scotland Yard game engine.
Manages game state, rules, ticket tracking, and the
'List of Possible Locations' (L) for Mr. X under imperfect information.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Optional

from map_data import (
    ADJACENCY, Transport, REVEAL_ROUNDS, MAX_ROUNDS,
    UNDERGROUND_STATIONS, FERRY_NODES,
    MRX_START_POSITIONS, SEEKER_START_POSITIONS,
)


# -----------------------------------------------------------------------
# Ticket stores
# -----------------------------------------------------------------------

@dataclass
class MrXTickets:
    taxi: int = 4
    bus: int = 3
    underground: int = 3
    black: int = 5        # black-fare: can use any transport + ferry
    double: int = 2       # double-move

    def has(self, t: Transport) -> bool:
        if t == Transport.TAXI:
            return self.taxi > 0
        if t == Transport.BUS:
            return self.bus > 0
        if t == Transport.UNDERGROUND:
            return self.underground > 0
        if t == Transport.FERRY:
            return self.black > 0
        return False

    def has_black(self) -> bool:
        return self.black > 0

    def has_double(self) -> bool:
        return self.double > 0

    def spend(self, t: Transport, use_black: bool = False) -> None:
        if use_black:
            self.black -= 1
        else:
            if t == Transport.TAXI:
                self.taxi -= 1
            elif t == Transport.BUS:
                self.bus -= 1
            elif t == Transport.UNDERGROUND:
                self.underground -= 1
            elif t == Transport.FERRY:
                self.black -= 1

    def copy(self) -> "MrXTickets":
        return copy.copy(self)


@dataclass
class SeekerTickets:
    taxi: int = 11
    bus: int = 8
    underground: int = 4

    def has(self, t: Transport) -> bool:
        if t == Transport.TAXI:
            return self.taxi > 0
        if t == Transport.BUS:
            return self.bus > 0
        if t == Transport.UNDERGROUND:
            return self.underground > 0
        return False

    def spend(self, t: Transport) -> None:
        if t == Transport.TAXI:
            self.taxi -= 1
        elif t == Transport.BUS:
            self.bus -= 1
        elif t == Transport.UNDERGROUND:
            self.underground -= 1

    def copy(self) -> "SeekerTickets":
        return copy.copy(self)


# -----------------------------------------------------------------------
# Move representation
# -----------------------------------------------------------------------

@dataclass(frozen=True)
class Move:
    """A single move: move to `destination` using `transport`.
    If `use_black` is True, Mr. X uses black-fare ticket instead.
    """
    destination: int
    transport: Transport
    use_black: bool = False


@dataclass(frozen=True)
class DoubleMove:
    """Mr. X's double move: two consecutive moves in one turn."""
    first: Move
    second: Move


# -----------------------------------------------------------------------
# Player state
# -----------------------------------------------------------------------

@dataclass
class Player:
    node: int
    tickets: SeekerTickets

    def copy(self) -> "Player":
        return Player(self.node, self.tickets.copy())


# -----------------------------------------------------------------------
# History entry (public info)
# -----------------------------------------------------------------------

@dataclass
class HistoryEntry:
    round_num: int
    transport: Transport          # ticket type used (or TAXI for black fare shown as '?')
    revealed_location: Optional[int]  # set on reveal rounds, else None
    is_black: bool = False        # True if black-fare was used


# -----------------------------------------------------------------------
# Game State
# -----------------------------------------------------------------------

class GameState:
    """
    Full game state. `mrx_location` is the hidden true position.
    Public observers only see `possible_locations` (L) and `history`.
    """

    def __init__(
        self,
        mrx_location: int,
        seekers: list[Player],
        mrx_tickets: Optional[MrXTickets] = None,
        round_num: int = 1,
        possible_locations: Optional[set[int]] = None,
    ) -> None:
        self.mrx_location: int = mrx_location
        self.seekers: list[Player] = seekers
        self.mrx_tickets: MrXTickets = mrx_tickets or MrXTickets()
        self.round_num: int = round_num
        self.history: list[HistoryEntry] = []

        # L: set of possible Mr. X locations (maintained from public info)
        if possible_locations is not None:
            self.possible_locations: set[int] = possible_locations
        else:
            # Initially Mr. X could be anywhere except seeker starting positions
            seeker_nodes = {s.node for s in seekers}
            self.possible_locations = set(range(1, 200)) - seeker_nodes

        # Track whose turn it is: 0 = Mr. X, 1..n = seeker indices
        self._seeker_turn_index: int = 0
        self._phase: str = "mrx"  # "mrx" or "seekers"

    # ------------------------------------------------------------------
    # Terminal checks
    # ------------------------------------------------------------------

    def seekers_win(self) -> bool:
        """Seekers win if any seeker occupies Mr. X's location."""
        return any(s.node == self.mrx_location for s in self.seekers)

    def mrx_wins(self) -> bool:
        """Mr. X wins if round exceeds max without capture."""
        return self.round_num > MAX_ROUNDS

    def is_terminal(self) -> bool:
        return self.seekers_win() or self.mrx_wins()

    # ------------------------------------------------------------------
    # Legal move generation
    # ------------------------------------------------------------------

    def legal_moves_mrx(self, use_double: bool = False) -> list[Move | DoubleMove]:
        """Generate legal moves for Mr. X from current location."""
        if use_double and self.mrx_tickets.has_double():
            singles = self._single_moves_mrx(self.mrx_location)
            doubles: list[DoubleMove] = []
            for m1 in singles:
                tmp_loc = m1.destination
                tmp_tickets = self.mrx_tickets.copy()
                tmp_tickets.spend(m1.transport, m1.use_black)
                for m2 in self._single_moves_mrx(tmp_loc, tmp_tickets):
                    doubles.append(DoubleMove(m1, m2))
            return doubles
        return self._single_moves_mrx(self.mrx_location)

    def _single_moves_mrx(
        self, from_node: int, tickets: Optional[MrXTickets] = None
    ) -> list[Move]:
        if tickets is None:
            tickets = self.mrx_tickets
        seeker_nodes = {s.node for s in self.seekers}
        moves: list[Move] = []
        for (nb, t) in ADJACENCY.get(from_node, []):
            if nb in seeker_nodes:
                continue
            t = Transport(t)
            if tickets.has(t):
                moves.append(Move(nb, t, use_black=False))
            # Black-fare can substitute any transport (including ferry)
            if tickets.has_black() and t != Transport.FERRY:
                moves.append(Move(nb, t, use_black=True))
        # Ferry via black fare
        for (nb, t) in ADJACENCY.get(from_node, []):
            if t == Transport.FERRY and nb not in seeker_nodes and tickets.has_black():
                moves.append(Move(nb, Transport.FERRY, use_black=True))
        # Deduplicate
        seen: set[tuple[int, int, bool]] = set()
        deduped: list[Move] = []
        for m in moves:
            key = (m.destination, m.transport.value, m.use_black)
            if key not in seen:
                seen.add(key)
                deduped.append(m)
        return deduped

    def legal_moves_seeker(self, seeker_idx: int) -> list[Move]:
        """Generate legal moves for a seeker."""
        s = self.seekers[seeker_idx]
        occupied = {s2.node for i, s2 in enumerate(self.seekers) if i != seeker_idx}
        moves: list[Move] = []
        for (nb, t) in ADJACENCY.get(s.node, []):
            t = Transport(t)
            if t == Transport.FERRY:
                continue  # seekers don't use ferry
            if nb in occupied:
                continue
            if s.tickets.has(t):
                moves.append(Move(nb, t))
        # Allow staying (pass) if no moves — rare
        if not moves:
            moves.append(Move(s.node, Transport.TAXI))
        return moves

    # ------------------------------------------------------------------
    # Apply moves
    # ------------------------------------------------------------------

    def apply_mrx_move(self, move: Move | DoubleMove) -> None:
        """Apply Mr. X's move and update public state."""
        if isinstance(move, DoubleMove):
            self.mrx_tickets.double -= 1
            self._do_mrx_single(move.first, is_first_of_double=True)
            self._do_mrx_single(move.second, is_first_of_double=False)
        else:
            self._do_mrx_single(move)

    def _do_mrx_single(self, move: Move, is_first_of_double: bool = False) -> None:
        self.mrx_tickets.spend(move.transport, move.use_black)
        self.mrx_location = move.destination

        # Skip expensive L-update and history recording during simulations
        if getattr(self, "_simulation", False):
            return

        revealed = None
        if self.round_num in REVEAL_ROUNDS:
            revealed = self.mrx_location

        visible_transport = move.transport if not move.use_black else Transport.TAXI
        self.history.append(HistoryEntry(
            round_num=self.round_num,
            transport=visible_transport,
            revealed_location=revealed,
            is_black=move.use_black,
        ))
        self._update_possible_locations_mrx_move(move, revealed)

    def apply_seeker_move(self, seeker_idx: int, move: Move) -> None:
        s = self.seekers[seeker_idx]
        # Pass move (destination == current node) costs no ticket
        if move.destination != s.node:
            s.tickets.spend(move.transport)
            if move.transport == Transport.TAXI:
                self.mrx_tickets.taxi += 1
            elif move.transport == Transport.BUS:
                self.mrx_tickets.bus += 1
            elif move.transport == Transport.UNDERGROUND:
                self.mrx_tickets.underground += 1
        s.node = move.destination
        self.possible_locations.discard(move.destination)

    # ------------------------------------------------------------------
    # L update algorithm (from the paper)
    # ------------------------------------------------------------------

    def _update_possible_locations_mrx_move(
        self, move: Move, revealed: Optional[int]
    ) -> None:
        """
        Filter L based on the publicly visible ticket type.
        After a seeker move, their new position is also removed from L.
        If revealed, L collapses to the single known location.
        """
        if revealed is not None:
            self.possible_locations = {revealed}
            return

        # Determine visible transport (black = unknown transport, but we know
        # Mr. X moved, so expand from all positions in L via any transport if black)
        visible_transport = move.transport if not move.use_black else None

        new_L: set[int] = set()
        seeker_nodes = {s.node for s in self.seekers}

        for loc in self.possible_locations:
            for (nb, t) in ADJACENCY.get(loc, []):
                if nb in seeker_nodes:
                    continue
                t_enum = Transport(t)
                if visible_transport is None:
                    # Black fare: any transport (including ferry) is valid
                    new_L.add(nb)
                else:
                    if t_enum == visible_transport:
                        new_L.add(nb)

        self.possible_locations = new_L - seeker_nodes

    def advance_round(self) -> None:
        """Advance the round counter after all seekers have moved."""
        self.round_num += 1

    # ------------------------------------------------------------------
    # Deep copy for MCTS tree exploration
    # ------------------------------------------------------------------

    def copy(self) -> "GameState":
        new = GameState.__new__(GameState)
        new.mrx_location = self.mrx_location
        new.seekers = [s.copy() for s in self.seekers]
        new.mrx_tickets = self.mrx_tickets.copy()
        new.round_num = self.round_num
        new.history = list(self.history)
        new.possible_locations = set(self.possible_locations)
        new._seeker_turn_index = self._seeker_turn_index
        new._phase = self._phase
        return new

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def seeker_nodes(self) -> list[int]:
        return [s.node for s in self.seekers]

    def __repr__(self) -> str:
        return (
            f"GameState(round={self.round_num}, mrx={self.mrx_location}, "
            f"seekers={self.seeker_nodes()}, |L|={len(self.possible_locations)})"
        )


# -----------------------------------------------------------------------
# Distance utilities (BFS on the full graph, ignoring ticket costs)
# -----------------------------------------------------------------------

_dist_cache: dict[int, dict[int, int]] = {}


def bfs_distances(start: int) -> dict[int, int]:
    """BFS over all transport types (ignoring tickets) from `start`."""
    if start in _dist_cache:
        return _dist_cache[start]
    dist: dict[int, int] = {start: 0}
    queue = [start]
    head = 0
    while head < len(queue):
        node = queue[head]
        head += 1
        d = dist[node]
        for (nb, _) in ADJACENCY.get(node, []):
            if nb not in dist:
                dist[nb] = d + 1
                queue.append(nb)
    _dist_cache[start] = dist
    return dist


def _build_dist_matrix() -> list[list[int]]:
    """Pre-compute full 200×200 (1-indexed) distance matrix at import time."""
    size = 200
    mat = [[999] * size for _ in range(size)]
    for n in range(1, size):
        row = bfs_distances(n)
        for m, d in row.items():
            mat[n][m] = d
    return mat


# Pre-computed at import time (takes ~0.3s once)
_DIST: list[list[int]] = _build_dist_matrix()

try:
    import numpy as _np
    _DIST_NP = _np.array(_DIST, dtype=_np.int16)
    def _row(node: int) -> "_np.ndarray":  # type: ignore[name-defined]
        return _DIST_NP[node]
    _HAS_NP = True
except ImportError:
    _HAS_NP = False


def distance(a: int, b: int) -> int:
    """O(1) shortest path distance between nodes a and b."""
    return _DIST[a][b]


def min_seeker_distance(node: int, seeker_nodes: list[int]) -> int:
    row = _DIST[node]
    best = 999
    for s in seeker_nodes:
        d = row[s]
        if d < best:
            best = d
    return best


def total_seeker_distance(node: int, seeker_nodes: list[int]) -> int:
    row = _DIST[node]
    return sum(row[s] for s in seeker_nodes)


# -----------------------------------------------------------------------
# Factory helpers
# -----------------------------------------------------------------------

def create_random_game(
    num_seekers: int = 5,
    seed: Optional[int] = None,
) -> GameState:
    rng = random.Random(seed)
    starts = rng.sample(SEEKER_START_POSITIONS, num_seekers + 1)
    mrx_start = starts[0]
    seeker_starts = starts[1:]
    seekers = [Player(node=n, tickets=SeekerTickets()) for n in seeker_starts]
    return GameState(mrx_location=mrx_start, seekers=seekers)
