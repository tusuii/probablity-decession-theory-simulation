from scipy.stats import beta as beta_dist
from scipy.special import betaln
import numpy as np


def beta_parameters_from_prior(prior_type: str, alpha: float = 1.0, beta: float = 1.0):
    priors = {
        "uniform": (1.0, 1.0),
        "jeffreys": (0.5, 0.5),
        "informative_heads": (10.0, 2.0),
        "informative_tails": (2.0, 10.0),
        "custom": (alpha, beta),
    }
    return priors.get(prior_type, (1.0, 1.0))


def update_posterior(alpha_prior, beta_prior, heads, tails):
    return alpha_prior + heads, beta_prior + tails


def posterior_stats(alpha, beta):
    dist = beta_dist(alpha, beta)
    mean = alpha / (alpha + beta)
    mode = (alpha - 1) / (alpha + beta - 2) if alpha > 1 and beta > 1 else (0.0 if alpha <= 1 else 1.0)
    variance = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1))
    ci_low, ci_high = dist.ppf(0.025), dist.ppf(0.975)
    return {
        "mean": mean, "mode": mode, "variance": variance,
        "ci_low": ci_low, "ci_high": ci_high, "std": np.sqrt(variance)
    }


def beta_pdf_points(alpha, beta, n=500):
    x = np.linspace(0.001, 0.999, n)
    y = beta_dist.pdf(x, alpha, beta)
    return x, y


def sequential_posteriors(alpha0, beta0, observations):
    results = [(alpha0, beta0)]
    a, b = alpha0, beta0
    for obs in observations:
        a += obs
        b += (1 - obs)
        results.append((a, b))
    return results


def bayes_factor(h1_alpha, h1_beta, h0_p, data_heads, data_tails):
    log_p_data_h1 = betaln(h1_alpha + data_heads, h1_beta + data_tails) - betaln(h1_alpha, h1_beta)
    log_p_data_h0 = data_heads * np.log(max(h0_p, 1e-10)) + data_tails * np.log(max(1 - h0_p, 1e-10))
    return np.exp(log_p_data_h1 - log_p_data_h0)


def jeffreys_interval(heads, tails):
    dist = beta_dist(heads + 0.5, tails + 0.5)
    return dist.ppf(0.025), dist.ppf(0.975)
