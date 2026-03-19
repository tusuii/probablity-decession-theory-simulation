import numpy as np
import pandas as pd
from scipy import stats


def generate_simpson_dataset(n_groups: int = 2, group_sizes=None, overall_slope: float = -0.3,
                              within_slope: float = 0.5, noise: float = 0.1, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if group_sizes is None:
        group_sizes = [50] * n_groups

    group_centers_x = np.linspace(0.15, 0.85, n_groups)
    group_centers_y = group_centers_x * overall_slope + 0.5

    dfs = []
    labels = ["Group A", "Group B", "Group C", "Group D", "Group E"]

    for i in range(n_groups):
        n = group_sizes[i] if i < len(group_sizes) else 50
        cx, cy = group_centers_x[i], group_centers_y[i]
        x_local = rng.normal(0, 0.07, n)
        y_local = within_slope * x_local + rng.normal(0, noise, n)
        x = cx + x_local
        y = cy + y_local
        df_g = pd.DataFrame({"x": x, "y": y, "group": i, "group_label": labels[i % len(labels)]})
        dfs.append(df_g)

    return pd.concat(dfs, ignore_index=True)


def compute_aggregate_regression(df: pd.DataFrame) -> dict:
    slope, intercept, r, p, se = stats.linregress(df["x"], df["y"])
    return {"slope": slope, "intercept": intercept, "r": r, "r2": r**2, "p": p}


def compute_group_regressions(df: pd.DataFrame) -> dict:
    results = {}
    for label in df["group_label"].unique():
        subset = df[df["group_label"] == label]
        if len(subset) < 3:
            continue
        slope, intercept, r, p, se = stats.linregress(subset["x"], subset["y"])
        results[label] = {"slope": slope, "intercept": intercept, "r": r, "r2": r**2}
    return results


def berkeley_admissions_data() -> pd.DataFrame:
    data = {
        "department": ["A", "B", "C", "D", "E", "F"],
        "applicants_male": [825, 560, 325, 417, 191, 373],
        "admitted_male": [512, 353, 120, 138, 53, 22],
        "applicants_female": [108, 25, 593, 375, 393, 341],
        "admitted_female": [89, 17, 202, 131, 94, 24],
    }
    df = pd.DataFrame(data)
    df["rate_male"] = df["admitted_male"] / df["applicants_male"]
    df["rate_female"] = df["admitted_female"] / df["applicants_female"]
    return df


def paradox_strength(df: pd.DataFrame) -> float:
    agg = compute_aggregate_regression(df)
    group_regs = compute_group_regressions(df)
    group_slopes = [v["slope"] for v in group_regs.values()]
    if not group_slopes:
        return 0.0
    avg_group_slope = np.mean(group_slopes)
    if agg["slope"] * avg_group_slope < 0:
        return min(1.0, abs(agg["slope"]) / (abs(agg["slope"]) + abs(avg_group_slope) + 1e-9))
    return 0.0
