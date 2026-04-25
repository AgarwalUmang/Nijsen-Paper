"""
Scotland Yard simulation script.

Runs a complete game between the MCTS Hider (Mr. X) and the MCTS Seeker
coalition. Prints a detailed turn-by-turn log and final result.

Usage:
    python simulation.py [--num-seekers N] [--time-limit T]
                         [--iterations I] [--seed S] [--games G]
                         [--seeker-policy {mtd,cal}] [--quiet]

Examples:
    python simulation.py
    python simulation.py --num-seekers 4 --time-limit 0.5 --games 10
    python simulation.py --seed 42 --quiet --games 100
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from typing import Optional

from game_engine import (
    GameState, Player, Move, DoubleMove,
    SeekerTickets, MrXTickets,
    create_random_game,
    min_seeker_distance, distance,
)
from map_data import (
    Transport, REVEAL_ROUNDS, MAX_ROUNDS,
    MRX_START_POSITIONS, SEEKER_START_POSITIONS,
)
from ai import HiderAI, SeekerAI


# -----------------------------------------------------------------------
# ANSI colour helpers (graceful fallback on Windows without VT support)
# -----------------------------------------------------------------------

try:
    import ctypes
    ctypes.windll.kernel32.SetConsoleMode(  # type: ignore[attr-defined]
        ctypes.windll.kernel32.GetStdHandle(-11), 7  # type: ignore[attr-defined]
    )
    USE_COLOR = True
except Exception:
    USE_COLOR = False


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


RED = lambda t: _c("31", t)
GREEN = lambda t: _c("32", t)
YELLOW = lambda t: _c("33", t)
CYAN = lambda t: _c("36", t)
BOLD = lambda t: _c("1", t)


# -----------------------------------------------------------------------
# Single game runner
# -----------------------------------------------------------------------

def run_game(
    num_seekers: int = 5,
    time_limit: float = 1.0,
    max_iterations: int = 10_000,
    seeker_policy: str = "mtd",
    seed: Optional[int] = None,
    quiet: bool = False,
) -> dict:
    """
    Run one complete Scotland Yard game.
    Returns a result dict with winner, rounds played, and statistics.
    """
    rng = random.Random(seed)

    # ----------------------------------------------------------------
    # Set up game
    # ----------------------------------------------------------------
    all_starts = rng.sample(range(1, 200), num_seekers + 1)
    mrx_start = all_starts[0]
    seeker_starts = all_starts[1:]

    seekers = [Player(node=n, tickets=SeekerTickets()) for n in seeker_starts]
    state = GameState(mrx_location=mrx_start, seekers=seekers)

    hider = HiderAI(
        num_seekers=num_seekers,
        time_limit=time_limit,
        max_iterations=max_iterations,
        rng_seed=rng.randint(0, 2**31),
    )
    seeker_ai = SeekerAI(
        num_seekers=num_seekers,
        time_limit=time_limit,
        max_iterations=max_iterations,
        policy=seeker_policy,
        rng_seed=rng.randint(0, 2**31),
    )

    if not quiet:
        print(BOLD("=" * 60))
        print(BOLD("  Scotland Yard — MCTS Simulation"))
        print(BOLD("=" * 60))
        print(f"  Mr. X starts at: {YELLOW(str(mrx_start))}")
        print(f"  Seekers start at: {seeker_starts}")
        print(f"  Seeker policy: {seeker_policy.upper()}")
        print(f"  Reveal rounds: {sorted(REVEAL_ROUNDS)}")
        print(BOLD("-" * 60))

    move_times: list[float] = []
    rounds_played = 0

    # ----------------------------------------------------------------
    # Game loop
    # ----------------------------------------------------------------
    while not state.is_terminal():
        rounds_played = state.round_num

        if not quiet:
            is_reveal = state.round_num in REVEAL_ROUNDS
            tag = CYAN(" [REVEAL]") if is_reveal else ""
            print(f"\nRound {BOLD(str(state.round_num))}{tag} | "
                  f"|L| = {len(state.possible_locations)}")

        # ---- Mr. X moves ----
        t0 = time.time()
        mrx_move = hider.choose_move(state)
        move_time = time.time() - t0
        move_times.append(move_time)

        state.apply_mrx_move(mrx_move)

        if not quiet:
            if isinstance(mrx_move, DoubleMove):
                t1_name = _transport_name(mrx_move.first.transport, mrx_move.first.use_black)
                t2_name = _transport_name(mrx_move.second.transport, mrx_move.second.use_black)
                print(f"  Mr. X: DOUBLE MOVE "
                      f"({t1_name} -> {mrx_move.first.destination}, "
                      f"{t2_name} -> {mrx_move.second.destination})"
                      f" [{move_time:.2f}s]")
            else:
                t_name = _transport_name(mrx_move.transport, mrx_move.use_black)
                loc_str = (str(state.mrx_location) if state.round_num in REVEAL_ROUNDS
                           else "?")
                print(f"  Mr. X: {t_name:12s} -> {YELLOW(loc_str)} "
                      f"[{move_time:.2f}s]")

        if state.seekers_win():
            break

        # ---- Seekers move ----
        if not quiet:
            seeker_line = []

        for idx in range(num_seekers):
            t0 = time.time()
            sk_move = seeker_ai.choose_move(state, idx)
            move_time = time.time() - t0
            move_times.append(move_time)

            old_node = state.seekers[idx].node
            state.apply_seeker_move(idx, sk_move)

            if not quiet:
                t_name = _transport_name(sk_move.transport)
                seeker_line.append(
                    f"D{idx+1}: {t_name[:3]} {old_node}->{sk_move.destination}"
                )

            if state.seekers_win():
                if not quiet:
                    print(f"  Seekers: {', '.join(seeker_line)}")
                break

        if not quiet and not state.seekers_win():
            print(f"  Seekers: {', '.join(seeker_line)}")
            print(f"  Seeker positions: {state.seeker_nodes()}")
            print(f"  Min dist to Mr.X ({state.mrx_location}): "
                  f"{min_seeker_distance(state.mrx_location, state.seeker_nodes())}")

        if state.seekers_win():
            break

        state.advance_round()

    # ----------------------------------------------------------------
    # Result
    # ----------------------------------------------------------------
    if state.seekers_win():
        winner = "seekers"
    else:
        winner = "mrx"

    avg_time = sum(move_times) / len(move_times) if move_times else 0.0

    if not quiet:
        print("\n" + BOLD("=" * 60))
        if winner == "seekers":
            print(GREEN(f"  SEEKERS WIN! Mr. X caught in round {rounds_played}."))
        else:
            print(RED(f"  MR. X WINS! Survived all {MAX_ROUNDS} rounds."))
        print(f"  Avg move time: {avg_time:.3f}s")
        print(BOLD("=" * 60))

    return {
        "winner": winner,
        "rounds": rounds_played,
        "avg_move_time": avg_time,
        "mrx_start": mrx_start,
        "seeker_starts": seeker_starts,
    }


def _transport_name(t: Transport, use_black: bool = False) -> str:
    if use_black:
        return "Black"
    return {
        Transport.TAXI: "Taxi",
        Transport.BUS: "Bus",
        Transport.UNDERGROUND: "Underground",
        Transport.FERRY: "Ferry",
    }.get(t, str(t))


# -----------------------------------------------------------------------
# Multi-game statistics
# -----------------------------------------------------------------------

def run_tournament(
    num_games: int = 10,
    num_seekers: int = 5,
    time_limit: float = 1.0,
    max_iterations: int = 10_000,
    seeker_policy: str = "mtd",
    seed: Optional[int] = None,
    quiet: bool = True,
) -> None:
    """Run multiple games and print win-rate statistics."""
    rng = random.Random(seed)
    results: list[dict] = []

    print(f"\nRunning {num_games} games "
          f"({num_seekers} seekers, policy={seeker_policy.upper()}, "
          f"t={time_limit}s, iters={max_iterations})")
    print("-" * 60)

    for g in range(num_games):
        game_seed = rng.randint(0, 2**31)
        result = run_game(
            num_seekers=num_seekers,
            time_limit=time_limit,
            max_iterations=max_iterations,
            seeker_policy=seeker_policy,
            seed=game_seed,
            quiet=quiet,
        )
        results.append(result)
        status = "S" if result["winner"] == "seekers" else "X"
        print(f"  Game {g+1:3d}/{num_games}: {status} | "
              f"rounds={result['rounds']:2d} | "
              f"avg_t={result['avg_move_time']:.3f}s")

    seeker_wins = sum(1 for r in results if r["winner"] == "seekers")
    mrx_wins = num_games - seeker_wins
    avg_rounds = sum(r["rounds"] for r in results) / num_games
    avg_time = sum(r["avg_move_time"] for r in results) / num_games

    print("\n" + "=" * 60)
    print(f"  Results ({num_games} games):")
    print(f"    Seeker wins: {seeker_wins} ({100*seeker_wins/num_games:.1f}%)")
    print(f"    Mr. X wins:  {mrx_wins}  ({100*mrx_wins/num_games:.1f}%)")
    print(f"    Avg rounds:  {avg_rounds:.1f}")
    print(f"    Avg move time: {avg_time:.3f}s")
    print("=" * 60)


# -----------------------------------------------------------------------
# CLI entry point
# -----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Scotland Yard MCTS Simulation")
    parser.add_argument("--num-seekers", type=int, default=5,
                        help="Number of detectives (seekers)")
    parser.add_argument("--time-limit", type=float, default=1.0,
                        help="MCTS time budget per move (seconds)")
    parser.add_argument("--iterations", type=int, default=10_000,
                        help="Max MCTS iterations per move")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--games", type=int, default=1,
                        help="Number of games to play")
    parser.add_argument("--seeker-policy", choices=["mtd", "cal"], default="mtd",
                        help="Seeker playout policy: mtd or cal")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-turn output (show only results)")
    args = parser.parse_args()

    if args.games == 1:
        run_game(
            num_seekers=args.num_seekers,
            time_limit=args.time_limit,
            max_iterations=args.iterations,
            seeker_policy=args.seeker_policy,
            seed=args.seed,
            quiet=args.quiet,
        )
    else:
        run_tournament(
            num_games=args.games,
            num_seekers=args.num_seekers,
            time_limit=args.time_limit,
            max_iterations=args.iterations,
            seeker_policy=args.seeker_policy,
            seed=args.seed,
            quiet=True,
        )


if __name__ == "__main__":
    main()
