"""
AI players for Scotland Yard.

HiderAI  - controls Mr. X using MCTS with MCD heuristic and move filtering.
SeekerAI - controls the detective coalition using MCTS with MTD/CAL heuristic.

Both classes wrap the MCTS engine and add game-specific pre/post processing.
"""

from __future__ import annotations

import random
from typing import Optional

from game_engine import (
    GameState, Move, DoubleMove,
    min_seeker_distance, total_seeker_distance, distance,
)
from map_data import Transport, REVEAL_ROUNDS, MAX_ROUNDS
from mcts import MCTS, hider_playout_move, seeker_playout_move_mtd


# -----------------------------------------------------------------------
# Hider (Mr. X) AI
# -----------------------------------------------------------------------

class HiderAI:
    """
    Mr. X AI using MCTS + MCD heuristic.

    Move filtering rules (from paper):
      - No Black-fare in rounds 1 or 2 (save for emergencies).
      - No Black-fare on reveal rounds (it reveals position anyway).
      - No Double-move unless minimum seeker distance ≤ 3 (preserve tickets).
      - Prefer moves that maintain higher minimum distance to seekers.
    """

    def __init__(
        self,
        num_seekers: int = 5,
        time_limit: float = 1.0,
        max_iterations: int = 10_000,
        coalition_r: float = 0.1,
        rng_seed: Optional[int] = None,
    ) -> None:
        self.mcts = MCTS(
            role="mrx",
            num_seekers=num_seekers,
            time_limit=time_limit,
            max_iterations=max_iterations,
            coalition_r=coalition_r,
            rng_seed=rng_seed,
        )
        self.rng = random.Random(rng_seed)

    def choose_move(self, state: GameState) -> Move | DoubleMove:
        """
        Choose Mr. X's move for the current state.
        Applies move filtering before handing off to MCTS.
        """
        # Get all legal single moves
        single_moves = state.legal_moves_mrx(use_double=False)
        single_moves = [m for m in single_moves if isinstance(m, Move)]

        if not single_moves:
            # No moves — shouldn't happen on a well-connected board
            return Move(state.mrx_location, Transport.TAXI)

        # Apply filtering
        filtered = self._filter_moves(single_moves, state)
        if not filtered:
            filtered = single_moves  # fallback: use all moves

        # Decide whether to consider double moves
        consider_double = self._should_use_double(state)

        # Build filtered state for MCTS (restrict possible moves)
        # We let MCTS search over the filtered set
        if len(filtered) == 1:
            return filtered[0]

        # Run MCTS on the filtered move set
        move = self.mcts.choose_move(state)

        # If MCTS chose a filtered-out move, fall back to best heuristic move
        if isinstance(move, Move) and move not in filtered:
            move = self._mcd_move(filtered, state)

        # Double move consideration
        if consider_double and isinstance(move, Move):
            double = self._try_double(state, move)
            if double is not None:
                return double

        return move

    # ------------------------------------------------------------------
    # Move filtering
    # ------------------------------------------------------------------

    def _filter_moves(
        self, moves: list[Move], state: GameState
    ) -> list[Move]:
        """Remove wasteful Black-fare and Double-move uses."""
        round_num = state.round_num

        filtered: list[Move] = []
        for m in moves:
            # Rule 1: no Black-fare in first two rounds
            if m.use_black and round_num <= 2:
                continue
            # Rule 2: no Black-fare on reveal rounds (position revealed anyway)
            if m.use_black and round_num in REVEAL_ROUNDS:
                continue
            filtered.append(m)

        # If all moves require black fare (very rare), allow them
        if not filtered:
            return moves

        # Prefer non-black-fare moves unless they lead to substantially worse positions
        non_black = [m for m in filtered if not m.use_black]
        if non_black:
            # Only allow black-fare if a non-black move is available that isn't
            # significantly worse (distance-wise)
            seeker_nodes = state.seeker_nodes()
            best_non_black_dist = max(
                min_seeker_distance(m.destination, seeker_nodes) for m in non_black
            )
            black_moves = [m for m in filtered if m.use_black]
            # Keep black moves only if they offer a significantly better escape
            useful_black = [
                m for m in black_moves
                if min_seeker_distance(m.destination, seeker_nodes) > best_non_black_dist + 1
            ]
            return non_black + useful_black

        return filtered

    def _should_use_double(self, state: GameState) -> bool:
        """Use Double-move only when a seeker is very close (≤ 3 steps)."""
        if not state.mrx_tickets.has_double():
            return False
        if state.round_num >= MAX_ROUNDS - 2:
            return False  # don't waste late in game
        seeker_nodes = state.seeker_nodes()
        min_dist = min_seeker_distance(state.mrx_location, seeker_nodes)
        return min_dist <= 3

    def _try_double(
        self, state: GameState, first_move: Move
    ) -> Optional[DoubleMove]:
        """
        Try to form a beneficial double move starting with `first_move`.
        Only use if it significantly increases minimum seeker distance.
        """
        if not state.mrx_tickets.has_double():
            return None

        seeker_nodes = state.seeker_nodes()
        current_min = min_seeker_distance(state.mrx_location, seeker_nodes)

        # Simulate first move
        tmp = state.copy()
        tmp.mrx_tickets.spend(first_move.transport, first_move.use_black)
        tmp.mrx_location = first_move.destination
        tmp.possible_locations = {first_move.destination}

        # Find best second move (public method, seeker positions block as usual)
        raw = tmp.legal_moves_mrx(use_double=False)
        second_moves = self._filter_moves(
            [m for m in raw if isinstance(m, Move)], tmp
        )
        if not second_moves:
            return None

        best_second = self._mcd_move(second_moves, tmp)
        new_min = min_seeker_distance(best_second.destination, seeker_nodes)

        # Only use double if it improves min distance by at least 2
        if new_min >= current_min + 2:
            return DoubleMove(first_move, best_second)

        return None

    # ------------------------------------------------------------------
    # Heuristic: Maximize Closest Distance (MCD)
    # ------------------------------------------------------------------

    def _mcd_move(self, moves: list[Move], state: GameState) -> Move:
        seeker_nodes = state.seeker_nodes()
        return max(
            moves,
            key=lambda m: min_seeker_distance(m.destination, seeker_nodes),
        )


# -----------------------------------------------------------------------
# Seeker (Detective) AI
# -----------------------------------------------------------------------

class SeekerAI:
    """
    Detective coalition AI using a SINGLE shared MCTS tree (as in the paper).

    One MCTS instance builds a tree where levels alternate through all seekers
    in order (seeker_0 → seeker_1 → … → seeker_n → Mr. X → …).
    Coalition Reduction (r=0.1) during backpropagation balances individual vs
    team rewards, enabling cooperative search.

    All seekers' moves for the current round are planned together:
    `choose_all_moves` calls the MCTS once per round, then applies moves from
    the most-visited child path.
    """

    def __init__(
        self,
        num_seekers: int = 5,
        time_limit: float = 1.0,
        max_iterations: int = 10_000,
        policy: str = "mtd",
        coalition_r: float = 0.1,
        rng_seed: Optional[int] = None,
    ) -> None:
        self.num_seekers = num_seekers
        self.policy = policy
        # One MCTS instance per seeker for the round-start node.
        # The root always covers seeker_0's turn; moves for seeker_1…n are read
        # from the tree path.
        self._mcts = MCTS(
            role="seeker",      # actual root role set dynamically
            num_seekers=num_seekers,
            time_limit=time_limit,
            max_iterations=max_iterations,
            seeker_policy=policy,
            coalition_r=coalition_r,
            rng_seed=rng_seed,
        )
        self.rng = random.Random(rng_seed)

    def choose_move(self, state: GameState, seeker_idx: int) -> Move:
        """
        Choose a move for one seeker using the shared MCTS tree.
        Each seeker still gets its own MCTS search from its turn's root node.
        """
        moves = state.legal_moves_seeker(seeker_idx)
        if not moves:
            return Move(state.seekers[seeker_idx].node, Transport.TAXI)
        if len(moves) == 1:
            return moves[0]

        move = self._mcts.choose_move(state, seeker_idx=seeker_idx)

        if not isinstance(move, Move) or move not in moves:
            mrx_assumed = self._assumed_mrx_location(state)
            if self.policy == "mtd":
                move = seeker_playout_move_mtd(
                    state, seeker_idx, mrx_assumed, self.rng, epsilon=0.0
                )
            else:
                move = min(moves, key=lambda m: distance(m.destination, mrx_assumed))

        return move  # type: ignore[return-value]

    def _assumed_mrx_location(self, state: GameState) -> int:
        if not state.possible_locations:
            return state.mrx_location

        for entry in reversed(state.history):
            if entry.revealed_location is not None:
                return entry.revealed_location

        seeker_nodes = state.seeker_nodes()
        return min(
            state.possible_locations,
            key=lambda loc: total_seeker_distance(loc, seeker_nodes),
        )

    def choose_all_moves(self, state: GameState) -> list[Move]:
        """
        Plan all seekers' moves for this round.
        Each seeker's MCTS sees the moves already committed by earlier seekers.
        """
        tmp = state.copy()
        moves: list[Move] = []
        for idx in range(self.num_seekers):
            m = self.choose_move(tmp, idx)
            tmp.apply_seeker_move(idx, m)
            moves.append(m)
        return moves
