import numpy as np


def ruin_probability_exact(p: float, start: int, target: int) -> float:
    if start <= 0:
        return 1.0
    if start >= target:
        return 0.0
    q = 1 - p
    if abs(p - 0.5) < 1e-10:
        return 1.0 - start / target
    ratio = q / p
    try:
        num = ratio ** start - ratio ** target
        den = 1 - ratio ** target
        if abs(den) < 1e-15:
            return 1.0 - start / target
        return num / den
    except (OverflowError, ZeroDivisionError):
        return 1.0 - start / target


def expected_duration_exact(p: float, start: int, target: int) -> float:
    if start <= 0 or start >= target:
        return 0.0
    q = 1 - p
    if abs(p - 0.5) < 1e-10:
        return float(start * (target - start))
    try:
        ratio = q / p
        pr = ruin_probability_exact(p, start, target)
        # E[T] = start/(q-p) - target/(q-p) * P(success)
        p_success = 1 - pr
        e_t = (start - target * p_success) / (q - p)
        return abs(e_t)
    except Exception:
        return float(start * (target - start))


def simulate_random_walks(p: float, start: int, target: int, n_simulations: int,
                          max_steps: int = 10_000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    # Store condensed paths (every 10th step for large sims)
    step_stride = max(1, max_steps // 500)
    n_stored = max_steps // step_stride + 1
    paths = np.zeros((n_simulations, n_stored), dtype=np.float32)
    paths[:, 0] = start
    durations = np.full(n_simulations, max_steps)
    final_capitals = np.full(n_simulations, float(start))
    ruin_count = 0
    success_count = 0

    for sim in range(n_simulations):
        capital = float(start)
        absorbed = False
        for step in range(max_steps):
            store_idx = step // step_stride
            if store_idx < n_stored:
                paths[sim, store_idx] = capital
            if capital <= 0:
                paths[sim, store_idx:] = 0
                durations[sim] = step
                ruin_count += 1
                final_capitals[sim] = 0
                absorbed = True
                break
            if capital >= target:
                paths[sim, store_idx:] = capital
                durations[sim] = step
                success_count += 1
                final_capitals[sim] = capital
                absorbed = True
                break
            capital += 1 if rng.random() < p else -1
        if not absorbed:
            final_capitals[sim] = capital

    return {
        "paths": paths,
        "ruin_count": ruin_count,
        "success_count": success_count,
        "durations": durations,
        "final_capitals": final_capitals,
        "ruin_probability": ruin_count / n_simulations,
        "mean_duration": float(np.mean(durations)),
        "step_stride": step_stride,
    }


def capital_trajectory_stats(paths: np.ndarray) -> dict:
    return {
        "median": np.percentile(paths, 50, axis=0),
        "p10": np.percentile(paths, 10, axis=0),
        "p25": np.percentile(paths, 25, axis=0),
        "p75": np.percentile(paths, 75, axis=0),
        "p90": np.percentile(paths, 90, axis=0),
    }
