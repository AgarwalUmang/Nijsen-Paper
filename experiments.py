"""
Experiment runner for the Scotland Yard MCTS engine.

Four experiments (each 10 games per condition, seed-controlled):
  1. Effect of seeker count          (3 / 4 / 5 seekers)
  2. Effect of seeker playout policy (MTD vs CAL)
  3. Effect of MCTS iteration budget (50 / 150 / 300 / 600 iterations)
  4. Effect of coalition-reduction r (0.0 / 0.1 / 0.3 / 0.5)

Results saved to results/ as per-game CSV files + a summary report.
"""

from __future__ import annotations

import csv
import os
import random
import time
from dataclasses import dataclass, asdict
from typing import Any

from simulation import run_game


# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
BASE_SEED    = 2024
GAMES_PER_CONDITION = 8
BASE_TIME_LIMIT     = 0.2    # seconds per move
BASE_ITERATIONS     = 200    # max MCTS iterations per move
BASE_SEEKERS        = 5
BASE_POLICY         = "mtd"
BASE_R              = 0.1


# -----------------------------------------------------------------------
# Data model
# -----------------------------------------------------------------------

@dataclass
class GameRecord:
    experiment:  str
    condition:   str
    game_num:    int
    winner:      str          # "mrx" or "seekers"
    rounds:      int
    avg_move_time: float
    mrx_start:   int
    seeker_starts: str        # comma-separated


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _seeds(n: int, base: int) -> list[int]:
    rng = random.Random(base)
    return [rng.randint(0, 2**31) for _ in range(n)]


def run_condition(
    experiment: str,
    condition: str,
    n_games: int,
    seeds: list[int],
    **kwargs: Any,
) -> list[GameRecord]:
    records: list[GameRecord] = []
    for i, seed in enumerate(seeds[:n_games]):
        result = run_game(seed=seed, quiet=True, **kwargs)
        rec = GameRecord(
            experiment=experiment,
            condition=condition,
            game_num=i + 1,
            winner=result["winner"],
            rounds=result["rounds"],
            avg_move_time=round(result["avg_move_time"], 4),
            mrx_start=result["mrx_start"],
            seeker_starts=",".join(str(s) for s in result["seeker_starts"]),
        )
        records.append(rec)
        status = "S" if rec.winner == "seekers" else "X"
        print(f"    game {i+1:2d}/{n_games}: {status}  "
              f"rounds={rec.rounds:2d}  avg_t={rec.avg_move_time:.3f}s")
    return records


def save_csv(records: list[GameRecord], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
        w.writeheader()
        w.writerows(asdict(r) for r in records)


def summarise(records: list[GameRecord]) -> dict[str, Any]:
    n = len(records)
    seeker_wins = sum(1 for r in records if r.winner == "seekers")
    mrx_wins    = n - seeker_wins
    avg_rounds  = sum(r.rounds for r in records) / n
    avg_time    = sum(r.avg_move_time for r in records) / n
    return dict(
        n=n,
        seeker_wins=seeker_wins,
        mrx_wins=mrx_wins,
        seeker_win_pct=round(100 * seeker_wins / n, 1),
        mrx_win_pct=round(100 * mrx_wins / n, 1),
        avg_rounds=round(avg_rounds, 1),
        avg_move_time=round(avg_time, 4),
    )


# -----------------------------------------------------------------------
# Experiment 1 — Effect of seeker count
# -----------------------------------------------------------------------

def experiment_1(seeds: list[int]) -> list[GameRecord]:
    print("\n=== Experiment 1: Effect of Seeker Count ===")
    all_records: list[GameRecord] = []
    for n_seekers in [3, 4, 5]:
        cond = f"{n_seekers}_seekers"
        print(f"  Condition: {cond}")
        recs = run_condition(
            experiment="1_seeker_count",
            condition=cond,
            n_games=GAMES_PER_CONDITION,
            seeds=seeds,
            num_seekers=n_seekers,
            time_limit=BASE_TIME_LIMIT,
            max_iterations=BASE_ITERATIONS,
            seeker_policy=BASE_POLICY,
        )
        all_records.extend(recs)
    return all_records


# -----------------------------------------------------------------------
# Experiment 2 — Effect of seeker playout policy (MTD vs CAL)
# -----------------------------------------------------------------------

def experiment_2(seeds: list[int]) -> list[GameRecord]:
    print("\n=== Experiment 2: Seeker Playout Policy (MTD vs CAL) ===")
    all_records: list[GameRecord] = []
    for policy in ["mtd", "cal"]:
        cond = policy.upper()
        print(f"  Condition: {cond}")
        recs = run_condition(
            experiment="2_seeker_policy",
            condition=cond,
            n_games=GAMES_PER_CONDITION,
            seeds=seeds,
            num_seekers=BASE_SEEKERS,
            time_limit=BASE_TIME_LIMIT,
            max_iterations=BASE_ITERATIONS,
            seeker_policy=policy,
        )
        all_records.extend(recs)
    return all_records


# -----------------------------------------------------------------------
# Experiment 3 — Effect of MCTS iteration budget
# -----------------------------------------------------------------------

def experiment_3(seeds: list[int]) -> list[GameRecord]:
    print("\n=== Experiment 3: MCTS Iteration Budget ===")
    all_records: list[GameRecord] = []
    for iters in [50, 100, 200, 400]:
        cond = f"{iters}_iters"
        print(f"  Condition: {cond}")
        recs = run_condition(
            experiment="3_iterations",
            condition=cond,
            n_games=GAMES_PER_CONDITION,
            seeds=seeds,
            num_seekers=BASE_SEEKERS,
            time_limit=10.0,          # high time limit so iterations is the binding constraint
            max_iterations=iters,
            seeker_policy=BASE_POLICY,
        )
        all_records.extend(recs)
    return all_records


# -----------------------------------------------------------------------
# Experiment 4 — Effect of coalition-reduction parameter r
# -----------------------------------------------------------------------

def experiment_4(seeds: list[int]) -> list[GameRecord]:
    print("\n=== Experiment 4: Coalition-Reduction Parameter r ===")
    all_records: list[GameRecord] = []
    for r_val in [0.0, 0.1, 0.3, 0.5]:
        cond = f"r={r_val}"
        print(f"  Condition: {cond}")
        # We patch the MCTS coalition_r by monkey-patching default; simplest
        # approach is to override in run_game via a wrapper.
        recs = _run_condition_with_r(
            experiment="4_coalition_r",
            condition=cond,
            n_games=GAMES_PER_CONDITION,
            seeds=seeds,
            coalition_r=r_val,
        )
        all_records.extend(recs)
    return all_records


def _run_condition_with_r(
    experiment: str,
    condition: str,
    n_games: int,
    seeds: list[int],
    coalition_r: float,
) -> list[GameRecord]:
    """
    Run games where both HiderAI and SeekerAI use a custom coalition_r.
    We import the AI classes directly to pass coalition_r.
    """
    import random as _random
    from game_engine import GameState, Player, SeekerTickets
    from ai import HiderAI, SeekerAI

    records: list[GameRecord] = []
    for i, seed in enumerate(seeds[:n_games]):
        rng = _random.Random(seed)
        n_seekers = BASE_SEEKERS
        starts = rng.sample(range(1, 200), n_seekers + 1)
        mrx_start = starts[0]
        seeker_starts = starts[1:]

        seekers = [Player(node=n, tickets=SeekerTickets()) for n in seeker_starts]
        state   = GameState(mrx_location=mrx_start, seekers=seekers)

        hider = HiderAI(
            num_seekers=n_seekers,
            time_limit=BASE_TIME_LIMIT,
            max_iterations=BASE_ITERATIONS,
            coalition_r=coalition_r,
            rng_seed=rng.randint(0, 2**31),
        )
        seeker_ai = SeekerAI(
            num_seekers=n_seekers,
            time_limit=BASE_TIME_LIMIT,
            max_iterations=BASE_ITERATIONS,
            policy=BASE_POLICY,
            coalition_r=coalition_r,
            rng_seed=rng.randint(0, 2**31),
        )

        move_times: list[float] = []
        from map_data import MAX_ROUNDS
        from game_engine import Move
        from mcts import hider_playout_move

        while not state.is_terminal():
            t0 = time.monotonic()
            mrx_move = hider.choose_move(state)
            move_times.append(time.monotonic() - t0)
            state.apply_mrx_move(mrx_move)
            if state.seekers_win():
                break

            for idx in range(n_seekers):
                t0 = time.monotonic()
                sk_move = seeker_ai.choose_move(state, idx)
                move_times.append(time.monotonic() - t0)
                state.apply_seeker_move(idx, sk_move)
                if state.seekers_win():
                    break

            if not state.is_terminal():
                state.advance_round()

        winner     = "seekers" if state.seekers_win() else "mrx"
        avg_t      = sum(move_times) / len(move_times) if move_times else 0.0
        rounds     = state.round_num

        rec = GameRecord(
            experiment=experiment,
            condition=condition,
            game_num=i + 1,
            winner=winner,
            rounds=rounds,
            avg_move_time=round(avg_t, 4),
            mrx_start=mrx_start,
            seeker_starts=",".join(str(s) for s in seeker_starts),
        )
        records.append(rec)
        status = "S" if winner == "seekers" else "X"
        print(f"    game {i+1:2d}/{n_games}: {status}  "
              f"rounds={rounds:2d}  avg_t={avg_t:.3f}s")

    return records


# -----------------------------------------------------------------------
# Summary report writer
# -----------------------------------------------------------------------

def write_summary(all_experiments: dict[str, list[GameRecord]], path: str) -> None:
    lines: list[str] = []
    lines.append("=" * 68)
    lines.append("  Scotland Yard MCTS — Experiment Summary")
    lines.append(f"  Base settings: {BASE_SEEKERS} seekers, "
                 f"{BASE_ITERATIONS} iterations, "
                 f"{BASE_TIME_LIMIT}s/move, "
                 f"policy={BASE_POLICY}, r={BASE_R}")
    lines.append(f"  Games per condition: {GAMES_PER_CONDITION}")
    lines.append("=" * 68)

    exp_titles = {
        "1_seeker_count":  "Experiment 1 — Effect of Seeker Count",
        "2_seeker_policy": "Experiment 2 — Seeker Playout Policy (MTD vs CAL)",
        "3_iterations":    "Experiment 3 — MCTS Iteration Budget",
        "4_coalition_r":   "Experiment 4 — Coalition-Reduction Parameter r",
    }

    for exp_key, records in all_experiments.items():
        lines.append("")
        lines.append(exp_titles.get(exp_key, exp_key))
        lines.append("-" * 68)
        # Group by condition
        conditions: dict[str, list[GameRecord]] = {}
        for r in records:
            conditions.setdefault(r.condition, []).append(r)

        header = (f"  {'Condition':<18} {'Seeker W%':>9} {'MrX W%':>8} "
                  f"{'Avg Rounds':>11} {'Avg t/move':>11}")
        lines.append(header)
        lines.append("  " + "-" * 60)
        for cond, grp in conditions.items():
            s = summarise(grp)
            lines.append(
                f"  {cond:<18} {s['seeker_win_pct']:>8.1f}% "
                f"{s['mrx_win_pct']:>7.1f}%  "
                f"{s['avg_rounds']:>10.1f}  "
                f"{s['avg_move_time']:>10.4f}s"
            )

    lines.append("")
    lines.append("=" * 68)

    report = "\n".join(lines)
    print("\n" + report)
    with open(path, "w") as f:
        f.write(report + "\n")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    seeds = _seeds(GAMES_PER_CONDITION, BASE_SEED)

    t_total = time.monotonic()
    all_experiments: dict[str, list[GameRecord]] = {}

    # --- Run all four experiments ---
    for exp_fn, exp_key in [
        (experiment_1, "1_seeker_count"),
        (experiment_2, "2_seeker_policy"),
        (experiment_3, "3_iterations"),
        (experiment_4, "4_coalition_r"),
    ]:
        t0 = time.monotonic()
        records = exp_fn(seeds)
        elapsed = time.monotonic() - t0
        all_experiments[exp_key] = records

        csv_path = os.path.join(RESULTS_DIR, f"exp{exp_key[0]}_{exp_key[2:]}.csv")
        save_csv(records, csv_path)
        print(f"  -> saved {csv_path}  ({elapsed:.1f}s)")

    # --- Write summary ---
    summary_path = os.path.join(RESULTS_DIR, "summary.txt")
    write_summary(all_experiments, summary_path)
    print(f"\nSummary saved to {summary_path}")
    print(f"Total runtime: {time.monotonic() - t_total:.1f}s")


if __name__ == "__main__":
    main()
