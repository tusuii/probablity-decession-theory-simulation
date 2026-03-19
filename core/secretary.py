import math
import numpy as np
import pandas as pd


def optimal_stopping_threshold(n: int) -> int:
    return max(1, math.ceil(n / math.e))


def success_probability_exact(n: int, r: int) -> float:
    """
    P(selecting best | reject first r-1, n total)
    = (r-1)/n * sum_{k=r}^{n} 1/(k-1)
    = (r-1)/n * sum_{j=r-1}^{n-1} 1/j
    """
    if n <= 0:
        return 0.0
    if r >= n:
        return 1.0 / n
    if r <= 1:
        # No sample phase; pick first candidate
        return 1.0 / n
    total = sum(1.0 / k for k in range(r - 1, n))
    return (r - 1) / n * total


def success_probability_vs_threshold(n: int):
    return [success_probability_exact(n, r) for r in range(1, n + 1)]


def simulate_secretary(n: int, r: int, n_simulations: int, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    success_count = 0
    selected_ranks = []
    selected_positions = []
    success_history = []

    for _ in range(n_simulations):
        candidates = rng.permutation(n) + 1  # ranks 1..n, 1=best
        if r <= 1:
            best_in_sample = float("inf")
        else:
            best_in_sample = int(np.min(candidates[:r - 1]))

        selected_rank = int(candidates[-1])
        selected_pos = n

        for pos in range(r - 1, n):
            if candidates[pos] < best_in_sample:
                selected_rank = int(candidates[pos])
                selected_pos = pos + 1
                break

        is_success = selected_rank == 1
        success_count += int(is_success)
        selected_ranks.append(selected_rank)
        selected_positions.append(selected_pos)
        success_history.append(is_success)

    return {
        "success_rate": success_count / n_simulations,
        "selected_ranks": np.array(selected_ranks),
        "selected_positions": np.array(selected_positions),
        "success_history": success_history,
    }


def animate_single_run(n: int, r: int, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    candidates = rng.permutation(n) + 1
    best_seen = float("inf")
    frames = []
    selected = False

    for pos in range(n):
        rank = int(candidates[pos])
        phase = "explore" if pos < r - 1 else "select"

        if pos < r - 1:
            action = "reject"
            best_seen = min(best_seen, rank)
            frames.append({
                "position": pos + 1, "candidate_rank": rank, "action": action,
                "best_seen_so_far": int(best_seen),
                "is_global_best": rank == 1, "phase": phase
            })
        else:
            if rank < best_seen and not selected:
                action = "select"
                selected = True
                frames.append({
                    "position": pos + 1, "candidate_rank": rank, "action": action,
                    "best_seen_so_far": int(best_seen) if best_seen != float("inf") else n,
                    "is_global_best": rank == 1, "phase": phase
                })
                break
            else:
                action = "reject"
                best_seen = min(best_seen, rank)
                frames.append({
                    "position": pos + 1, "candidate_rank": rank, "action": action,
                    "best_seen_so_far": int(best_seen) if best_seen != float("inf") else n,
                    "is_global_best": rank == 1, "phase": phase
                })

    if not selected:
        # Forced to pick last
        last_rank = int(candidates[-1])
        frames.append({
            "position": n, "candidate_rank": last_rank, "action": "select",
            "best_seen_so_far": int(best_seen) if best_seen != float("inf") else n,
            "is_global_best": last_rank == 1, "phase": "select"
        })

    return frames


def explore_all_n(max_n: int = 200) -> pd.DataFrame:
    rows = []
    for n in range(2, max_n + 1):
        r_star = optimal_stopping_threshold(n)
        p_success = success_probability_exact(n, r_star)
        rows.append({"n": n, "r_star": r_star, "skip_fraction": r_star / n, "p_success": p_success})
    return pd.DataFrame(rows)
