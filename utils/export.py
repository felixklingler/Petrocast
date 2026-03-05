"""
Excel export utility for PETROCAST Monte Carlo results.

Builds a multi-sheet .xlsx workbook summarising simulation outputs, configuration,
histogram data, and sample price paths. The workbook is returned as bytes and is
suitable for use with Streamlit's st.download_button().
"""

import io
import pandas as pd
import numpy as np
from core.simulation import SimResult


def _safe_round(value, decimals: int = 4) -> float:
    """
    Safely round a numeric value, returning 0.0 on any error.

    Args:
        value: The value to round. Expected to be numeric (int or float).
        decimals (int): Number of decimal places. Default 4.

    Returns:
        float: Rounded value, or 0.0 if rounding fails.
    """
    try:
        return round(float(value), decimals)
    except (TypeError, ValueError):
        return 0.0


def build_excel(
    baseline: SimResult,
    user: SimResult,
    metric: str,
    horizon_months: float,
    spot_price: float,
    topic_data: list,
) -> bytes:
    """
    Build a multi-sheet Excel workbook summarising PETROCAST simulation results.

    Creates five sheets:
      1. Summary Statistics  — P5 to P95, mean, std for both scenarios with $ and % diff.
      2. Config & Topics     — Simulation parameters and per-topic probability inputs.
      3. Histogram Data      — Binned price distribution counts for both scenarios.
      4. Sample Paths (Baseline) — 50 sample GBM price paths from the baseline simulation.
      5. Sample Paths (User)     — 50 sample GBM price paths from the user simulation.

    Args:
        baseline (SimResult): Simulation result for the Polymarket consensus scenario.
        user (SimResult): Simulation result for the user-calibrated scenario.
        metric (str): Oil metric label, e.g. "WTI Crude" or "Brent Crude".
        horizon_months (float): Forecast horizon in months.
        spot_price (float): Current spot price in USD/bbl.
        topic_data (list[dict]): List of topic dicts, each containing:
                                 - "label" (str): Topic display name.
                                 - "market_question" (str): Polymarket question used.
                                 - "market_prob" (float): Polymarket consensus probability.
                                 - "user_prob" (float): User-supplied probability.
                                 - "overridden" (bool): Whether user overrode consensus.
                                 - "days_remaining" (float, optional): Days to market resolution.

    Returns:
        bytes: Raw .xlsx file bytes, suitable for st.download_button(data=...).

    Raises:
        ValueError: If baseline or user are not SimResult instances.
        TypeError: If topic_data is not a list.
    """
    if not isinstance(baseline, SimResult) or not isinstance(user, SimResult):
        raise ValueError("baseline and user must be SimResult instances.")
    if not isinstance(topic_data, list):
        raise TypeError(f"topic_data must be a list, got {type(topic_data).__name__}")

    buf = io.BytesIO()

    try:
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:

            # ── Sheet 1: Summary Statistics ──────────────────────────────
            pct_labels = ["P5 (Bear)", "P10", "P25", "P50 (Median)",
                          "P75", "P90", "P95 (Bull)", "Mean", "Std Dev"]
            pct_keys   = ["p5", "p10", "p25", "p50", "p75", "p90", "p95", "mean", "std"]

            b_vals = [_safe_round(baseline.stats.get(k, 0)) for k in pct_keys]
            u_vals = [_safe_round(user.stats.get(k, 0))     for k in pct_keys]
            diffs  = [_safe_round(u - b) for u, b in zip(u_vals, b_vals)]
            pct_diffs = []
            for u, b in zip(u_vals, b_vals):
                try:
                    pct_diffs.append(_safe_round((u / b - 1) * 100, 2) if b != 0 else 0.0)
                except ZeroDivisionError:
                    pct_diffs.append(0.0)

            summary_df = pd.DataFrame({
                "Percentile":          pct_labels,
                "Polymarket Baseline": b_vals,
                "Your Scenario":       u_vals,
                "Difference ($)":      diffs,
                "Difference (%)":      pct_diffs,
            })
            summary_df.to_excel(writer, sheet_name="Summary Statistics", index=False)

            # ── Sheet 2: Config & Topics ──────────────────────────────────
            config_rows = [
                ("Metric",                       metric),
                ("Spot Price (USD/bbl)",          spot_price),
                ("Horizon (months)",              horizon_months),
                ("Baseline Simulations",          baseline.n_sims),
                ("User Simulations",              user.n_sims),
                ("Baseline Drift (annual)",       _safe_round(baseline.params.get("mu", 0))),
                ("Baseline Volatility (annual)",  _safe_round(baseline.params.get("sigma", 0))),
                ("User Drift (annual)",           _safe_round(user.params.get("mu", 0))),
                ("User Volatility (annual)",      _safe_round(user.params.get("sigma", 0))),
            ]
            config_df = pd.DataFrame(config_rows, columns=["Parameter", "Value"])

            topic_rows = []
            for t in topic_data:
                if not isinstance(t, dict):
                    continue
                topic_rows.append({
                    "Topic":              t.get("label", ""),
                    "Polymarket Market":  t.get("market_question", ""),
                    "Market Probability": _safe_round(t.get("market_prob", 0)),
                    "Your Probability":   _safe_round(t.get("user_prob", t.get("market_prob", 0))),
                    "Overridden":         "Yes" if t.get("overridden") else "No",
                    "Days Remaining":     t.get("days_remaining", ""),
                })
            topics_df = pd.DataFrame(topic_rows)

            config_df.to_excel(writer, sheet_name="Config & Topics", index=False, startrow=0)
            topics_df.to_excel(writer, sheet_name="Config & Topics", index=False,
                               startrow=len(config_df) + 3)

            # ── Sheet 3: Histogram Data ───────────────────────────────────
            all_prices = np.concatenate([baseline.final_prices, user.final_prices])
            lo   = np.percentile(all_prices, 0.5)
            hi   = np.percentile(all_prices, 99.5)
            bins = np.linspace(lo, hi, 80)
            bc, _ = np.histogram(baseline.final_prices, bins=bins)
            uc, _ = np.histogram(user.final_prices,     bins=bins)
            centers = (bins[:-1] + bins[1:]) / 2
            hist_df = pd.DataFrame({
                "Price Bucket (USD/bbl)": np.round(centers, 2),
                "Baseline Count":         bc,
                "User Count":             uc,
            })
            hist_df.to_excel(writer, sheet_name="Histogram Data", index=False)

            # ── Sheets 4 & 5: Sample Paths ───────────────────────────────
            steps  = baseline.sample_paths.shape[1]
            months = np.linspace(0, horizon_months, steps)

            for label, result in [("Baseline", baseline), ("User", user)]:
                n_export = min(50, result.sample_paths.shape[0])
                paths_df = pd.DataFrame(
                    np.round(result.sample_paths[:n_export].T, 4),
                    columns=[f"Path {i+1}" for i in range(n_export)],
                )
                paths_df.insert(0, "Month", np.round(months, 3))
                paths_df.to_excel(writer, sheet_name=f"Sample Paths ({label})", index=False)

    except Exception as e:
        # If Excel writing fails entirely, return an empty buffer rather than crashing
        # the Streamlit app — the user will get a 0-byte download they can report.
        raise RuntimeError(f"Excel export failed: {e}") from e

    return buf.getvalue()