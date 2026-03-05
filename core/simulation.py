"""
Monte Carlo simulation engine using Geometric Brownian Motion (GBM).
Vectorised with NumPy for high performance — supports up to 1.5M simulation paths.

Each geopolitical topic adjusts GBM drift and volatility based on user-supplied
probabilities, enabling scenario comparison between Polymarket consensus and user beliefs.
"""

import numpy as np
from dataclasses import dataclass

MAX_SIMS = 1_500_000

TOPIC_IMPACT = {
    "middle_east":  {"drift": +0.08, "vol": +0.06},
    "us_politics":  {"drift": -0.03, "vol": +0.03},
    "recession":    {"drift": -0.10, "vol": +0.05},
    "china_taiwan": {"drift": +0.05, "vol": +0.04},
    "oil_shock":    {"drift": +0.12, "vol": +0.08},
    "fed_rates":    {"drift": -0.04, "vol": +0.02},
}

BASE_DRIFT = 0.02   # 2% annual baseline drift
BASE_SIGMA = 0.30   # 30% annual baseline volatility


@dataclass
class SimResult:
    """
    Container for all outputs of a single Monte Carlo simulation run.

    Attributes:
        final_prices (np.ndarray): Simulated final prices at horizon, shape (n_sims,).
        sample_paths (np.ndarray): Subset of full price paths for visualisation,
                                   shape (n_sample_paths, steps+1).
        stats (dict): Summary statistics with keys: p5, p10, p25, p50, p75, p90,
                      p95, mean, std, min, max.
        hist_edges (np.ndarray): Bin edges for the final-price histogram, shape (bins+1,).
        hist_counts (np.ndarray): Simulation counts per histogram bin, shape (bins,).
        n_sims (int): Number of simulations actually run (may be capped below requested).
        params (dict): GBM parameters and inputs used: mu, sigma, S0, T, steps, topic_probs.
    """
    final_prices: np.ndarray
    sample_paths: np.ndarray
    stats: dict
    hist_edges: np.ndarray
    hist_counts: np.ndarray
    n_sims: int
    params: dict


def build_gbm_params(topic_probs: dict) -> dict:
    """
    Compute GBM drift (mu) and volatility (sigma) from topic probabilities.

    Each topic's probability is multiplied by its predefined drift and volatility
    impact coefficient (from TOPIC_IMPACT) and summed onto the base parameters.
    Volatility is floored at 5% to prevent degenerate near-zero simulations.
    Unknown topic IDs and non-numeric probabilities are silently skipped.

    Args:
        topic_probs (dict): Mapping of topic_id (str) to probability (float, 0-1).
                            Example: {"middle_east": 0.45, "recession": 0.30}

    Returns:
        dict: {
            "mu"    (float): Annualised GBM drift rate,
            "sigma" (float): Annualised GBM volatility, minimum 0.05
        }

    Raises:
        TypeError: If topic_probs is not a dict.
    """
    if not isinstance(topic_probs, dict):
        raise TypeError(f"topic_probs must be a dict, got {type(topic_probs).__name__}")

    drift = BASE_DRIFT
    sigma = BASE_SIGMA

    for topic_id, prob in topic_probs.items():
        impact = TOPIC_IMPACT.get(topic_id)
        if impact is None:
            continue
        try:
            prob = float(prob)
        except (TypeError, ValueError):
            continue
        drift += impact["drift"] * prob
        sigma += impact["vol"] * prob

    sigma = max(0.05, sigma)
    return {"mu": drift, "sigma": sigma}


def run_simulation(
    S0: float,
    horizon_months: float,
    n_sims: int,
    topic_probs: dict,
    n_sample_paths: int = 200,
    seed: int = 42,
) -> SimResult:
    """
    Run a vectorised Monte Carlo GBM simulation for oil price projection.

    Generates all random paths in a single NumPy operation for performance.
    GBM drift and volatility are adjusted via build_gbm_params() using the
    supplied topic probabilities. Simulation count is capped at MAX_SIMS.

    Args:
        S0 (float): Current spot price in USD/bbl. Must be > 0.
        horizon_months (float): Projection horizon in months. Must be > 0.
        n_sims (int): Number of Monte Carlo paths. Capped at MAX_SIMS (1,500,000).
        topic_probs (dict): Mapping of topic_id to probability (0-1) used to
                            adjust drift and volatility. See build_gbm_params().
        n_sample_paths (int): Number of paths stored for chart visualisation. Default 200.
        seed (int): NumPy random seed for reproducibility. Default 42.

    Returns:
        SimResult: Dataclass with final prices, sample paths, percentile statistics,
                   histogram data, simulation count, and GBM parameters used.

    Raises:
        ValueError: If S0 <= 0 or horizon_months <= 0.
        TypeError: If topic_probs is not a dict.
    """
    if S0 <= 0:
        raise ValueError(f"Spot price S0 must be positive, got {S0}")
    if horizon_months <= 0:
        raise ValueError(f"horizon_months must be positive, got {horizon_months}")

    n_sims = max(100, min(int(n_sims), MAX_SIMS))
    params = build_gbm_params(topic_probs)
    mu     = params["mu"]
    sigma  = params["sigma"]

    T     = horizon_months / 12.0
    steps = max(int(horizon_months * 21), 30)   # ~21 trading days/month
    dt    = T / steps

    drift_term = (mu - 0.5 * sigma ** 2) * dt
    vol_term   = sigma * np.sqrt(dt)

    rng         = np.random.default_rng(seed)
    Z           = rng.standard_normal((n_sims, steps))
    log_returns = drift_term + vol_term * Z
    log_paths   = np.cumsum(log_returns, axis=1)
    log_paths   = np.hstack([np.zeros((n_sims, 1)), log_paths])
    price_paths = S0 * np.exp(log_paths)

    final_prices = price_paths[:, -1]

    idx          = np.linspace(0, n_sims - 1, min(n_sample_paths, n_sims), dtype=int)
    sample_paths = price_paths[idx]

    pcts  = np.percentile(final_prices, [5, 10, 25, 50, 75, 90, 95])
    stats = {
        "p5":   float(pcts[0]), "p10":  float(pcts[1]),
        "p25":  float(pcts[2]), "p50":  float(pcts[3]),
        "p75":  float(pcts[4]), "p90":  float(pcts[5]),
        "p95":  float(pcts[6]), "mean": float(np.mean(final_prices)),
        "std":  float(np.std(final_prices)),
        "min":  float(np.min(final_prices)),
        "max":  float(np.max(final_prices)),
    }

    hist_counts, hist_edges = np.histogram(final_prices, bins=80)

    return SimResult(
        final_prices=final_prices,
        sample_paths=sample_paths,
        stats=stats,
        hist_edges=hist_edges,
        hist_counts=hist_counts,
        n_sims=n_sims,
        params={**params, "S0": S0, "T": T, "steps": steps, "topic_probs": topic_probs},
    )




