import numpy as np


def kelly_fraction(p: float, b: float) -> float:
    q = 1 - p
    return (b * p - q) / b


def fractional_kelly(f_star: float, fraction: float) -> float:
    return fraction * f_star


def expected_log_growth(f: float, p: float, b: float) -> float:
    if f <= 0 or f >= 1:
        return -np.inf
    win = 1 + b * f
    lose = 1 - f
    if win <= 0 or lose <= 0:
        return -np.inf
    return p * np.log(win) + (1 - p) * np.log(lose)


def bankroll_trajectory(f: float, p: float, b: float, n_rounds: int, n_simulations: int,
                        initial_bankroll: float = 1.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    wins = rng.random((n_simulations, n_rounds)) < p
    multipliers = np.where(wins, 1 + b * f, 1 - f)
    paths = np.ones((n_simulations, n_rounds + 1)) * initial_bankroll
    for i in range(n_rounds):
        paths[:, i + 1] = paths[:, i] * multipliers[:, i]
        paths[:, i + 1] = np.maximum(paths[:, i + 1], 1e-10)
    return paths


def growth_curve_over_fractions(p: float, b: float, fractions: np.ndarray) -> np.ndarray:
    return np.array([expected_log_growth(f, p, b) for f in fractions])


def ruin_probability(f: float, p: float, b: float, n_rounds: int, threshold: float = 0.01) -> float:
    paths = bankroll_trajectory(f, p, b, n_rounds, 1000, seed=99)
    return float(np.mean(paths[:, -1] < threshold))


def median_doubling_time(f: float, p: float, b: float) -> float:
    g = expected_log_growth(f, p, b)
    if g <= 0:
        return np.inf
    return np.log(2) / g
