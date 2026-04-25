"""
Monte Carlo Tree Search for Scotland Yard.

Implements the algorithm from:
  Nijssen & Winands (2012), "Monte Carlo Tree Search for the Hide-and-Seek Game
  Scotland Yard", IEEE Transactions on Computational Intelligence and AI in Games.

Key features:
  - Single-tree determinization: Mr. X location sampled from L each iteration;
    tree structure (UCT stats) shared across all determinizations.
  - UCT selection enhanced with Progressive History (C=0.5, W=5).
  - ε-greedy playouts with domain-knowledge heuristics (MCD / MTD / CAL).
  - Coalition Reduction in backpropagation (r=0.1).
  - Location Categorization for bias-weighted sampling of Mr. X's start.
"""

from __future__ import annotations

import math
import random
import time
from typing import Optional

from game_engine import (
    GameState, Move, DoubleMove,
    distance, min_seeker_distance, total_seeker_distance,
    _DIST,
)
from map_data import Transport, MAX_ROUNDS, ADJ_T


# -----------------------------------------------------------------------
# Constants (from the paper)
# -----------------------------------------------------------------------

UCT_C: float = 0.5     # exploration constant
PH_W: float = 5.0      # Progressive History weight
COALITION_R: float = 0.1

EPS_HIDER: float = 0.1
EPS_SEEKER: float = 0.2


# -----------------------------------------------------------------------
# Progressive History
# -----------------------------------------------------------------------

class ProgressiveHistory:
    """
    Global action-value table shared across all MCTS nodes.
    Keyed by (role, destination_node) → (cumulative_value, visit_count).
    """

    def __init__(self) -> None:
        self._t: dict[tuple[str, int], list[float]] = {}

    def update(self, role: str, dest: int, value: float) -> None:
        k = (role, dest)
        if k not in self._t:
            self._t[k] = [0.0, 0.0]
        self._t[k][0] += value
        self._t[k][1] += 1.0

    def score(self, role: str, dest: int) -> float:
        k = (role, dest)
        if k not in self._t or self._t[k][1] == 0.0:
            return 0.0
        return self._t[k][0] / self._t[k][1]

    def clear(self) -> None:
        self._t.clear()


# -----------------------------------------------------------------------
# MCTS Node
# -----------------------------------------------------------------------

class MCTSNode:
    """
    Tree node. Stores the PUBLIC game state (seeker positions, tickets,
    round number, L) plus UCT statistics. The private Mr. X location
    is NOT stored here — it is tracked externally during each iteration.

    `role` indicates whose turn it is: "mrx" or "seeker_{i}".
    """

    __slots__ = (
        "state", "move", "parent", "children",
        "visits", "value", "role",
        "untried_moves", "_expanded",
    )

    def __init__(
        self,
        state: GameState,
        role: str,
        parent: Optional["MCTSNode"] = None,
        move: Optional[Move | DoubleMove] = None,
    ) -> None:
        self.state = state
        self.role = role
        self.parent = parent
        self.move = move

        self.children: list[MCTSNode] = []
        self.visits: int = 0
        self.value: float = 0.0

        self.untried_moves: Optional[list[Move | DoubleMove]] = None
        self._expanded: bool = False

    # ------------------------------------------------------------------

    def uct_score(
        self,
        ph: ProgressiveHistory,
        parent_visits: int,
        maximize: bool,
    ) -> float:
        """UCT + Progressive History score."""
        if self.visits == 0:
            return float("inf")
        q = self.value / self.visits
        if not maximize:
            q = -q
        explore = UCT_C * math.sqrt(math.log(parent_visits) / self.visits)
        dest = self._move_dest()
        ph_bonus = PH_W * ph.score(self.role, dest) / (self.visits + 1) if dest >= 0 else 0.0
        return q + explore + ph_bonus

    def _move_dest(self) -> int:
        if self.move is None:
            return -1
        if isinstance(self.move, Move):
            return self.move.destination
        return self.move.second.destination  # last position of double move

    def is_fully_expanded(self) -> bool:
        return self._expanded and (self.untried_moves is not None) and len(self.untried_moves) == 0

    def is_leaf(self) -> bool:
        return not self._expanded

    def best_child(self, ph: ProgressiveHistory, maximize: bool) -> "MCTSNode":
        return max(self.children, key=lambda c: c.uct_score(ph, self.visits, maximize))

    def most_visited_child(self) -> "MCTSNode":
        return max(self.children, key=lambda c: c.visits)


# -----------------------------------------------------------------------
# Location categorization & determinization
# -----------------------------------------------------------------------

def _weighted_sample(
    locations: set[int], seeker_nodes: list[int], rng: random.Random
) -> int:
    """
    Sample Mr. X location from L weighted by minimum distance to seekers.
    Uses fast O(1) _DIST lookups; farther locations get higher weight.
    """
    if not locations:
        fallback = list(set(range(1, 200)) - set(seeker_nodes))
        return rng.choice(fallback)
    locs = list(locations)
    D = _DIST
    w_total = 0.0
    weights: list[float] = []
    for loc in locs:
        d = 999
        for s in seeker_nodes:
            v = D[loc][s]
            if v < d:
                d = v
        w = float(d) if d > 0 else 0.5
        weights.append(w)
        w_total += w
    # Weighted random choice without calling rng.choices (avoids list copy)
    r = rng.random() * w_total
    cum = 0.0
    for i, w in enumerate(weights):
        cum += w
        if r <= cum:
            return locs[i]
    return locs[-1]


# -----------------------------------------------------------------------
# ε-greedy playout policies
# -----------------------------------------------------------------------

def hider_playout_move(
    state: GameState, mrx_loc: int, rng: random.Random, eps: float = EPS_HIDER
) -> Optional[Move]:
    """MCD: maximise minimum distance to nearest seeker."""
    # Generate moves from mrx_loc (not state.mrx_location which may be stale)
    state_copy = state
    moves = [
        m for m in state_copy._single_moves_mrx(mrx_loc)
        if isinstance(m, Move)
    ]
    if not moves:
        return None
    if rng.random() < eps:
        return rng.choice(moves)
    sk = state_copy.seeker_nodes()
    return max(moves, key=lambda m: min_seeker_distance(m.destination, sk))


def seeker_playout_move_mtd(
    state: GameState, idx: int, mrx_assumed: int,
    rng: random.Random, eps: float = EPS_SEEKER,
) -> Move:
    """MTD: minimise total distance from all seekers to assumed Mr. X."""
    moves = state.legal_moves_seeker(idx)
    if not moves:
        return Move(state.seekers[idx].node, Transport.TAXI)
    if rng.random() < eps:
        return rng.choice(moves)
    sk = list(state.seeker_nodes())
    def score(m: Move) -> float:
        sk[idx] = m.destination
        return total_seeker_distance(mrx_assumed, sk)
    return min(moves, key=score)


def seeker_playout_move_cal(
    state: GameState, idx: int, mrx_assumed: int,
    rng: random.Random, eps: float = EPS_SEEKER,
) -> Move:
    """CAL: each seeker independently minimises own distance to assumed Mr. X."""
    moves = state.legal_moves_seeker(idx)
    if not moves:
        return Move(state.seekers[idx].node, Transport.TAXI)
    if rng.random() < eps:
        return rng.choice(moves)
    return min(moves, key=lambda m: distance(m.destination, mrx_assumed))


# -----------------------------------------------------------------------
# MCTS engine
# -----------------------------------------------------------------------

class MCTS:
    """
    Single-tree determinized MCTS for Scotland Yard.
    Handles both the Hider (Mr. X) and Seeker perspectives.
    """

    def __init__(
        self,
        role: str = "mrx",
        num_seekers: int = 5,
        time_limit: float = 1.0,
        max_iterations: int = 10_000,
        seeker_policy: str = "mtd",
        coalition_r: float = COALITION_R,
        rng_seed: Optional[int] = None,
    ) -> None:
        self.base_role = role        # "mrx" or "seeker"
        self.num_seekers = num_seekers
        self.time_limit = time_limit
        self.max_iterations = max_iterations
        self.seeker_policy = seeker_policy
        self.coalition_r = coalition_r
        self.rng = random.Random(rng_seed)
        self.ph = ProgressiveHistory()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def choose_move(
        self,
        state: GameState,
        seeker_idx: Optional[int] = None,
    ) -> Move | DoubleMove:
        """Run MCTS and return the best move."""
        self.ph.clear()

        root_role = "mrx" if seeker_idx is None else f"seeker_{seeker_idx}"
        root = MCTSNode(state.copy(), root_role)

        start = time.monotonic()
        iters = 0

        while (time.monotonic() - start) < self.time_limit and iters < self.max_iterations:
            # --- Determinization ---
            det_mrx = _weighted_sample(
                state.possible_locations, state.seeker_nodes(), self.rng
            )

            # --- Selection ---
            node, path, mrx_loc = self._select(root, det_mrx)

            # --- Simulation ---
            value = self._simulate(node.state, mrx_loc)

            # --- Backpropagation ---
            self._backpropagate(path, value)
            iters += 1

        if not root.children:
            return self._fallback(state, seeker_idx)

        return root.most_visited_child().move  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Selection (UCT + PH)
    # ------------------------------------------------------------------

    def _select(
        self, root: MCTSNode, det_mrx: int
    ) -> tuple[MCTSNode, list[MCTSNode], int]:
        """
        Traverse tree from root using UCT+PH.
        Returns (leaf_node, path, current_mrx_loc).
        `current_mrx_loc` is updated whenever Mr. X moves in the path.
        """
        node = root
        path = [node]
        mrx_loc = det_mrx

        while not node.state.is_terminal():
            if node.is_leaf() or not node.is_fully_expanded():
                child, new_mrx_loc = self._expand(node, mrx_loc)
                path.append(child)
                return child, path, new_mrx_loc

            maximize = (node.role == "mrx")
            node = node.best_child(self.ph, maximize)
            path.append(node)

            # Keep mrx_loc consistent with the move that led to this node
            if node.parent is not None and node.parent.role == "mrx" and node.move is not None:
                if isinstance(node.move, Move):
                    mrx_loc = node.move.destination
                else:
                    mrx_loc = node.move.second.destination

        return node, path, mrx_loc

    # ------------------------------------------------------------------
    # Expansion
    # ------------------------------------------------------------------

    def _expand(
        self, node: MCTSNode, mrx_loc: int
    ) -> tuple[MCTSNode, int]:
        """Expand one untried move from node. Returns (child, new_mrx_loc)."""
        # Initialise untried moves on first visit
        if not node._expanded:
            node._expanded = True
            if node.role == "mrx":
                # Temporarily set mrx_location to current determinization
                tmp = node.state
                tmp.mrx_location = mrx_loc
                node.untried_moves = list(tmp.legal_moves_mrx())
            else:
                idx = _role_idx(node.role)
                node.untried_moves = list(node.state.legal_moves_seeker(idx))

        if not node.untried_moves:
            return node, mrx_loc

        move = node.untried_moves.pop()

        new_state = node.state.copy()
        new_state.mrx_location = mrx_loc  # set determinized location
        new_mrx_loc = mrx_loc

        n_seekers = len(new_state.seekers)
        if node.role == "mrx":
            new_state.apply_mrx_move(move)
            new_mrx_loc = new_state.mrx_location
            new_role = "seeker_0" if n_seekers > 0 else "mrx"
        else:
            idx = _role_idx(node.role)
            new_state.apply_seeker_move(idx, move)
            nxt = idx + 1
            if nxt >= n_seekers:
                new_state.advance_round()
                new_role = "mrx"
            else:
                new_role = f"seeker_{nxt}"

        child = MCTSNode(new_state, new_role, parent=node, move=move)
        node.children.append(child)
        return child, new_mrx_loc

    # ------------------------------------------------------------------
    # Simulation (playout)
    # ------------------------------------------------------------------

    def _simulate(self, state: GameState, mrx_loc: int) -> float:
        """
        Fast ε-greedy rollout using raw arrays.
        Returns 1.0 if Mr. X survives to MAX_ROUNDS, 0.0 if caught.
        """
        mrx = mrx_loc
        sk = [s.node for s in state.seekers]
        # Tickets: [taxi, bus, underground] per seeker; mrx: [taxi,bus,und,black]
        st = [[s.tickets.taxi, s.tickets.bus, s.tickets.underground]
              for s in state.seekers]
        mt = [state.mrx_tickets.taxi, state.mrx_tickets.bus,
              state.mrx_tickets.underground, state.mrx_tickets.black]
        rng = self.rng
        rng_r = rng.random
        rng_ri = rng.randrange
        eps_h = EPS_HIDER
        eps_s = EPS_SEEKER
        D = _DIST
        AT = ADJ_T
        ns = len(sk)
        use_mtd = self.seeker_policy == "mtd"
        rounds_left = MAX_ROUNDS - state.round_num + 1

        for _ in range(rounds_left):
            # ---- Mr. X: collect candidates and choose via MCD ----
            sk_set = set(sk)
            best_dest = -1
            best_t = -1
            best_black = False
            best_d = -1

            if rng_r() >= eps_h:
                # Greedy MCD (inlined for speed)
                for ti in (1, 2, 3):
                    if mt[ti - 1] > 0:
                        for nb in AT[ti][mrx]:
                            if nb in sk_set:
                                continue
                            D_nb = D[nb]
                            d = 999
                            for s in sk:
                                v = D_nb[s]
                                if v < d:
                                    d = v
                            if d > best_d:
                                best_d = d; best_dest = nb; best_t = ti; best_black = False
                if mt[3] > 0:
                    for ti in (1, 2, 3):
                        for nb in AT[ti][mrx]:
                            if nb in sk_set:
                                continue
                            D_nb = D[nb]
                            d = 999
                            for s in sk:
                                v = D_nb[s]
                                if v < d:
                                    d = v
                            if d > best_d:
                                best_d = d; best_dest = nb; best_t = ti; best_black = True
                    for nb in AT[4][mrx]:
                        if nb in sk_set:
                            continue
                        D_nb = D[nb]
                        d = 999
                        for s in sk:
                            v = D_nb[s]
                            if v < d:
                                d = v
                        if d > best_d:
                            best_d = d; best_dest = nb; best_t = 4; best_black = True
                if best_dest < 0:
                    return 0.0
                dest, t_use, blk = best_dest, best_t, best_black
            else:
                # Random move
                pool: list[tuple[int, int, bool]] = []
                for ti in (1, 2, 3):
                    if mt[ti - 1] > 0:
                        for nb in AT[ti][mrx]:
                            if nb not in sk_set:
                                pool.append((nb, ti, False))
                if mt[3] > 0:
                    for ti in (1, 2, 3):
                        for nb in AT[ti][mrx]:
                            if nb not in sk_set:
                                pool.append((nb, ti, True))
                    for nb in AT[4][mrx]:
                        if nb not in sk_set:
                            pool.append((nb, 4, True))
                if not pool:
                    return 0.0
                dest, t_use, blk = pool[rng_ri(len(pool))]

            if blk:
                mt[3] -= 1
            else:
                mt[t_use - 1] -= 1
            mrx = dest
            if mrx in sk_set:
                return 0.0

            # ---- Seekers move ----
            mrx_row = D[mrx]
            # Precompute base total dist (MTD optimisation)
            base_total = sum(mrx_row[s] for s in sk) if use_mtd else 0

            for i in range(ns):
                cur = sk[i]
                others = sk_set - {cur}
                others.add(mrx)  # also block mrx node for seeker (game rule: seekers can't share)
                others.discard(mrx)  # actually seekers CAN overlap mrx — that's a catch
                others = {sk[j] for j in range(ns) if j != i}

                if rng_r() >= eps_s:
                    # Greedy
                    if use_mtd:
                        best_nb = cur
                        best_score = base_total
                        for ti in (1, 2, 3):
                            if st[i][ti - 1] > 0:
                                for nb in AT[ti][cur]:
                                    if nb in others:
                                        continue
                                    # score = base - dist[mrx][cur] + dist[mrx][nb]
                                    score = base_total - mrx_row[cur] + mrx_row[nb]
                                    if score < best_score:
                                        best_score = score
                                        best_nb = nb
                        sk[i] = best_nb
                        if best_nb != cur:
                            # update base_total for next seeker
                            base_total = base_total - mrx_row[cur] + mrx_row[best_nb]
                            st[i][0] -= 1  # simplified: always taxi (we track move type separately)
                    else:
                        # CAL: minimise own distance to mrx
                        best_nb = cur
                        best_d2 = mrx_row[cur]
                        best_ti2 = -1
                        for ti in (1, 2, 3):
                            if st[i][ti - 1] > 0:
                                for nb in AT[ti][cur]:
                                    if nb in others:
                                        continue
                                    d2 = mrx_row[nb]
                                    if d2 < best_d2:
                                        best_d2 = d2
                                        best_nb = nb
                                        best_ti2 = ti
                        sk[i] = best_nb
                        if best_nb != cur and best_ti2 > 0:
                            st[i][best_ti2 - 1] -= 1
                else:
                    # Random
                    pool2: list[tuple[int, int]] = []
                    for ti in (1, 2, 3):
                        if st[i][ti - 1] > 0:
                            for nb in AT[ti][cur]:
                                if nb not in others:
                                    pool2.append((nb, ti))
                    if pool2:
                        nb, ti = pool2[rng_ri(len(pool2))]
                        st[i][ti - 1] -= 1
                        sk[i] = nb
                        if use_mtd:
                            base_total = base_total - mrx_row[cur] + mrx_row[nb]

                if sk[i] == mrx:
                    return 0.0

        return 1.0

    # ------------------------------------------------------------------
    # Backpropagation with Coalition Reduction
    # ------------------------------------------------------------------

    def _backpropagate(self, path: list[MCTSNode], value: float) -> None:
        """
        Propagate result up the path.
        Seeker nodes use: r * team_value + (1-r) * individual_value.
        value=1.0 means Mr. X survived; value=0.0 means seekers caught him.
        """
        for node in reversed(path):
            node.visits += 1
            dest = node._move_dest()

            if node.role == "mrx":
                node.value += value
                if dest >= 0:
                    self.ph.update("mrx", dest, value)
            else:
                # seeker perspective: winning = Mr. X caught = value==0
                ind_val = 1.0 - value
                team_val = 1.0 - value
                sk_val = self.coalition_r * team_val + (1.0 - self.coalition_r) * ind_val
                node.value += sk_val
                if dest >= 0:
                    self.ph.update(node.role, dest, sk_val)

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------

    def _fallback(
        self, state: GameState, seeker_idx: Optional[int]
    ) -> Move | DoubleMove:
        if seeker_idx is None:
            moves = state.legal_moves_mrx()
        else:
            moves = state.legal_moves_seeker(seeker_idx)
        if not moves:
            return Move(state.mrx_location, Transport.TAXI)
        return moves[0]


# -----------------------------------------------------------------------
# Utility
# -----------------------------------------------------------------------

def _role_idx(role: str) -> int:
    """Extract seeker index from role string "seeker_i"."""
    parts = role.split("_")
    return int(parts[-1])
