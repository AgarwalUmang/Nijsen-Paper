# Scotland Yard — MCTS Engine

A complete Python implementation of the board game **Scotland Yard** with an AI engine based on Monte Carlo Tree Search (MCTS), as described in:

> Nijssen & Winands (2012), *"Monte Carlo Tree Search for the Hide-and-Seek Game Scotland Yard"*, IEEE Transactions on Computational Intelligence and AI in Games.

---

## Overview

Scotland Yard is a two-sided hide-and-seek game. **Mr. X** (the Hider) moves secretly across a 199-node map of London. A coalition of **Detectives** (Seekers) tries to land on his position within 24 rounds. The core challenge is **imperfect information**: detectives only see which transport ticket Mr. X used each turn, and only learn his exact position on reveal rounds (3, 8, 13, 18, 24).

This implementation provides:
- A full game engine with all rules, ticket management, and hidden-state tracking.
- An MCTS AI for both sides, featuring every enhancement from the paper.
- A simulation script to pit the two AIs against each other.

---

## File Structure

```
.
├── map_data.py       # Board graph: 199 nodes, 4 transport types, adjacency tables
├── game_engine.py    # Game state, rules, ticket logic, L-update algorithm
├── mcts.py           # MCTS: UCT+PH, determinization, ε-greedy playouts, coalition reduction
├── ai.py             # HiderAI and SeekerAI wrappers with game-specific logic
├── simulation.py     # CLI simulation runner and tournament mode
└── README.md
```

---

## Requirements

- Python 3.10+
- No mandatory third-party libraries. NumPy is used opportunistically if available but is not required.

```bash
pip install numpy   # optional, for distance matrix acceleration
```

---

## Quick Start

**Run a single game (verbose output):**
```bash
python simulation.py
```

**Run a single game with custom settings:**
```bash
python simulation.py --num-seekers 5 --time-limit 1.0 --iterations 1000 --seed 42
```

**Run a tournament of N games (quiet mode):**
```bash
python simulation.py --games 20 --seed 0 --quiet
```

**Use the CAL seeker policy instead of MTD:**
```bash
python simulation.py --seeker-policy cal --games 10
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--num-seekers` | `5` | Number of detectives |
| `--time-limit` | `1.0` | MCTS time budget per move (seconds) |
| `--iterations` | `10000` | Max MCTS iterations per move |
| `--seed` | None | Random seed for reproducibility |
| `--games` | `1` | Number of games to play |
| `--seeker-policy` | `mtd` | Seeker playout policy: `mtd` or `cal` |
| `--quiet` | off | Suppress per-turn output |

---

## Game Rules

| Rule | Detail |
|------|--------|
| **Board** | 199 nodes connected by Taxi, Bus, Underground, and Ferry edges |
| **Rounds** | 24 rounds maximum |
| **Mr. X wins** | Survives all 24 rounds without being caught |
| **Seekers win** | Any detective occupies Mr. X's node |
| **Reveal rounds** | Mr. X's position is publicly shown on rounds 3, 8, 13, 18, 24 |
| **Black-fare ticket** | Mr. X only; covers any transport including Ferry; hides the transport type used |
| **Double-move ticket** | Mr. X only; takes two moves in a single turn |
| **Ticket flow** | Seeker-spent tickets go to Mr. X's pool |

### Starting Tickets

| Player | Taxi | Bus | Underground | Black | Double |
|--------|------|-----|-------------|-------|--------|
| Mr. X  | 4    | 3   | 3           | 5     | 2      |
| Each Detective | 11 | 8 | 4 | — | — |

---

## Architecture

### `map_data.py`
- Encodes the Scotland Yard board as a bidirectional adjacency list (`ADJACENCY`).
- Provides `ADJ_T[transport][node]` — per-transport neighbour lists for O(1) simulation lookups.
- Defines constants: `REVEAL_ROUNDS`, `MAX_ROUNDS`, `UNDERGROUND_STATIONS`, `FERRY_NODES`.

### `game_engine.py`
- `GameState`: holds Mr. X's true location, all seeker positions, ticket counts, round number, move history, and the **List of Possible Locations L**.
- **L-update algorithm**: after each Mr. X move, L is filtered by the visible ticket type; on reveal rounds it collapses to a singleton. Seeker positions are always removed from L.
- Pre-computes a full **200×200 shortest-path distance matrix** (`_DIST`) at import time (~0.3 s once) for O(1) distance queries during search.
- `distance(a, b)`, `min_seeker_distance`, `total_seeker_distance` all use this matrix.

### `mcts.py`
Implements the full algorithm from the paper.

#### Single-Tree Determinization
At the start of each MCTS iteration, a location for Mr. X is sampled from L using **Location Categorization**: candidate nodes are weighted by their minimum distance to the nearest detective (farther = higher weight, reflecting harder-to-reach positions). The tree structure (visit counts, values) is shared across all determinizations.

#### Selection — UCT + Progressive History
```
score(n) = Q(n)/N(n)  +  C * sqrt(ln(N_parent) / N(n))  +  W * PH(action) / (N(n) + 1)
```
- `C = 0.5` (exploration constant)
- `W = 5.0` (Progressive History weight)
- `PH(action)` is the global mean outcome for that destination node and role, accumulated across all iterations.

#### Expansion
Children are created one at a time from the untried-move list. Mr. X's location is set to the current iteration's determinized value before expansion, keeping the tree state consistent.

#### ε-Greedy Playouts
- **Hider (Mr. X):** with probability `1 − ε` (ε = 0.1) chooses the move maximising the minimum distance to any detective — **MCD (Maximise Closest Distance)**.
- **Seekers:** with probability `1 − ε` (ε = 0.2) choose via:
  - **MTD (Minimise Total Distance):** move that minimises the sum of distances from all detectives to the assumed Mr. X location.
  - **CAL (Chase Assumed Location):** each detective independently minimises its own distance to the assumed location.

#### Backpropagation — Coalition Reduction
```
seeker_value = r * team_value + (1 - r) * individual_value     (r = 0.1)
```
Balances individual detective incentives against team cooperation. Progressive History is updated for every node on the path.

### `ai.py`

**`HiderAI`**
Wraps MCTS with move-filtering rules to avoid wasting limited tickets:
- No Black-fare in rounds 1 or 2.
- No Black-fare on reveal rounds (position is shown anyway).
- Double-move only when the nearest detective is ≤ 3 steps away, and only if it increases the escape distance by ≥ 2.
- Prefers non-black moves unless a black-fare move provides a substantially better escape.

**`SeekerAI`**
Uses a single shared MCTS instance (coalition tree). Moves for all detectives in a round are planned sequentially, with each detective seeing the committed moves of earlier detectives. Falls back to pure heuristic (MTD/CAL) if the MCTS result is not a legal move.

### `simulation.py`
- `run_game(...)`: runs one complete game with full logging.
- `run_tournament(...)`: runs N games and prints win-rate statistics.
- CLI entry point via `main()`.

---

## Algorithm Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| UCT exploration constant `C` | 0.5 | Nijssen & Winands (2012), §IV |
| Progressive History weight `W` | 5.0 | Nijssen & Winands (2012), §IV |
| Coalition reduction `r` | 0.1 | Nijssen & Winands (2012), §V |
| Hider ε (playout greediness) | 0.1 | Nijssen & Winands (2012), §IV |
| Seeker ε (playout greediness) | 0.2 | Nijssen & Winands (2012), §IV |

---

## Performance

Measured on a standard laptop (Python 3.11, Windows):

| Configuration | Iterations/sec | Time for 10,000 iters |
|---------------|---------------|----------------------|
| Hider MCTS (5 seekers) | ~1,400 | ~7 s |
| Seeker MCTS (5 seekers) | ~1,350 | ~7 s |

The distance matrix pre-computation (run once at import) takes ~0.3 s. All subsequent distance queries are O(1) array lookups.

The fast rollout loop in `_simulate` uses raw Python lists and the pre-built `ADJ_T` adjacency tables, bypassing `GameState` object overhead and the L-update algorithm (which is only needed in the real game state, not simulations).

---

## Sample Output

```
============================================================
  Scotland Yard - MCTS Simulation
============================================================
  Mr. X starts at: 14
  Seekers start at: [69, 23, 197, 105, 28]
  Seeker policy: MTD
  Reveal rounds: [3, 8, 13, 18, 24]
------------------------------------------------------------

Round 1 | |L| = 194
  Mr. X: DOUBLE MOVE (Bus -> 2, Taxi -> 10) [0.55s]
  Seekers: D1: Tax 69->79, D2: Bus 23->67, ...

Round 3 [REVEAL] | |L| = 187
  Mr. X: Taxi -> 10 [0.78s]
  ...

============================================================
  MR. X WINS! Survived all 24 rounds.
  Avg move time: 0.136s
============================================================
```

---

## Extending the Code

**Custom starting positions:**
```python
from game_engine import GameState, Player, SeekerTickets
seekers = [Player(node=n, tickets=SeekerTickets()) for n in [13, 26, 29, 91, 103]]
state = GameState(mrx_location=174, seekers=seekers)
```

**Use MCTS directly:**
```python
from game_engine import create_random_game
from mcts import MCTS

state = create_random_game(num_seekers=5, seed=42)

hider_mcts = MCTS(role="mrx", num_seekers=5, time_limit=2.0, max_iterations=10_000)
move = hider_mcts.choose_move(state)

seeker_mcts = MCTS(role="seeker", num_seekers=5, time_limit=2.0, max_iterations=10_000)
seeker_move = seeker_mcts.choose_move(state, seeker_idx=0)
```

**Change seeker policy at runtime:**
```python
from ai import SeekerAI
ai = SeekerAI(num_seekers=5, policy="cal", time_limit=1.0)
moves = ai.choose_all_moves(state)
```

---

## Reference

J. A. M. Nijssen and M. H. M. Winands, "Monte Carlo Tree Search for the Hide-and-Seek Game Scotland Yard," in *IEEE Transactions on Computational Intelligence and AI in Games*, vol. 4, no. 4, pp. 282–294, Dec. 2012.
