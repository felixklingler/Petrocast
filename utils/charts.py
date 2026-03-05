"""
Plotly chart builders for the PETROCAST results page.

Provides two chart functions:
  - chart_comparison_histogram(): Overlaid distribution of baseline vs user final prices.
  - chart_timeseries():           Percentile band projection over the forecast horizon.

All charts use a dark terminal aesthetic consistent with the Streamlit UI theme.
"""

import numpy as np
import plotly.graph_objects as go

AMBER = "#f0a500"
BLUE  = "#4fa3e0"
BG2   = "#0d1117"
GRID  = "rgba(30,45,61,0.6)"
TEXT  = "#c9d1d9"
MUTED = "#4a5568"


def _base_layout(title: str = "") -> dict:
    """
    Return a base Plotly layout dict with the PETROCAST dark terminal theme.

    Args:
        title (str): Chart title text. Displayed in amber in the top-left. Default "".

    Returns:
        dict: Plotly layout kwargs dict ready for fig.update_layout(**layout).
    """
    return dict(
        title=dict(text=title, font=dict(color=AMBER, size=13, family="Courier New"), x=0.01),
        paper_bgcolor=BG2,
        plot_bgcolor=BG2,
        font=dict(color=TEXT, family="Courier New", size=11),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, color=MUTED),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, color=MUTED),
        margin=dict(l=50, r=20, t=45, b=40),
    )


def _hex_to_rgb(hex_color: str) -> tuple:
    """
    Convert a hex colour string to an (R, G, B) integer tuple.

    Args:
        hex_color (str): Hex colour string, with or without leading '#'.
                         Example: "#f0a500" or "f0a500".

    Returns:
        tuple: (R, G, B) as integers in range 0-255.

    Raises:
        ValueError: If the hex string is not a valid 6-character hex colour.
    """
    h = hex_color.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Expected 6-char hex colour, got '{hex_color}'")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def chart_comparison_histogram(baseline, user, spot_price: float, metric: str):
    """
    Build an overlaid histogram comparing baseline and user simulation final prices.

    Both distributions are binned on the same shared axis (0.5th–99.5th percentile
    range) so the shapes are directly comparable. Vertical lines mark the spot price
    and each scenario's median (P50).

    Args:
        baseline (SimResult): Simulation result for the Polymarket consensus scenario.
        user (SimResult): Simulation result for the user-calibrated scenario.
        spot_price (float): Current spot price in USD/bbl, shown as a dashed line.
        metric (str): Oil metric label, e.g. "WTI Crude", used in the chart title.

    Returns:
        plotly.graph_objects.Figure: Configured Plotly figure ready for st.plotly_chart().

    Raises:
        ValueError: If spot_price is not a positive number.
    """
    if not isinstance(spot_price, (int, float)) or spot_price <= 0:
        raise ValueError(f"spot_price must be a positive number, got {spot_price}")

    all_prices = np.concatenate([baseline.final_prices, user.final_prices])
    lo  = np.percentile(all_prices, 0.5)
    hi  = np.percentile(all_prices, 99.5)
    bins    = np.linspace(lo, hi, 70)
    bc, _   = np.histogram(baseline.final_prices, bins=bins)
    uc, _   = np.histogram(user.final_prices, bins=bins)
    centers = (bins[:-1] + bins[1:]) / 2

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=centers, y=bc, name="Polymarket Baseline",
        marker_color="rgba(79,163,224,0.55)", marker_line_width=0,
        hovertemplate="$%{x:.2f}/bbl<br>%{y:,}<extra>Baseline</extra>",
    ))
    fig.add_trace(go.Bar(
        x=centers, y=uc, name="Your Scenario",
        marker_color="rgba(240,165,0,0.65)", marker_line_width=0,
        hovertemplate="$%{x:.2f}/bbl<br>%{y:,}<extra>User</extra>",
    ))
    fig.add_vline(x=spot_price, line_dash="dash", line_color="rgba(255,255,255,0.2)",
        annotation_text=f"SPOT ${spot_price:.2f}",
        annotation_font_color=MUTED, annotation_font_size=10)
    fig.add_vline(x=baseline.stats["p50"], line_dash="dot", line_color=BLUE,
        annotation_text="Base P50", annotation_font_color=BLUE, annotation_font_size=9)
    fig.add_vline(x=user.stats["p50"], line_dash="dot", line_color=AMBER,
        annotation_text="User P50", annotation_font_color=AMBER, annotation_font_size=9)

    layout = _base_layout(f"DISTRIBUTION · {metric} Final Price (USD/bbl)")
    layout.update(
        barmode="overlay",
        xaxis_title="Price (USD/bbl)",
        yaxis_title="Simulation Count",
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=GRID, borderwidth=1),
    )
    fig.update_layout(**layout)
    return fig


def chart_timeseries(baseline, user, spot_price: float, horizon_months: float, metric: str):
    """
    Build a time-series chart showing percentile bands for both scenarios over the horizon.

    Renders two sets of shaded percentile bands (P5-P95 outer, P25-P75 inner) and
    a median line for both the baseline and user scenarios. A horizontal dashed line
    marks the current spot price.

    Args:
        baseline (SimResult): Simulation result for the Polymarket consensus scenario.
        user (SimResult): Simulation result for the user-calibrated scenario.
        spot_price (float): Current spot price in USD/bbl, shown as a reference line.
        horizon_months (float): Forecast horizon in months, used to scale the x-axis.
        metric (str): Oil metric label, e.g. "WTI Crude", used in the chart title.

    Returns:
        plotly.graph_objects.Figure: Configured Plotly figure ready for st.plotly_chart().

    Raises:
        ValueError: If spot_price or horizon_months is not positive.
    """
    if not isinstance(spot_price, (int, float)) or spot_price <= 0:
        raise ValueError(f"spot_price must be a positive number, got {spot_price}")
    if not isinstance(horizon_months, (int, float)) or horizon_months <= 0:
        raise ValueError(f"horizon_months must be positive, got {horizon_months}")

    steps = baseline.sample_paths.shape[1]
    x     = np.linspace(0, horizon_months, steps)

    def bands(paths):
        """Compute [P5, P25, P50, P75, P95] percentile arrays across all sample paths."""
        return [np.percentile(paths, p, axis=0) for p in [5, 25, 50, 75, 95]]

    b   = bands(baseline.sample_paths)
    u   = bands(user.sample_paths)
    fig = go.Figure()

    for paths, col, label in [(b, BLUE, "Baseline"), (u, AMBER, "User")]:
        r, g, b_val = _hex_to_rgb(col)
        rgba_outer  = f"rgba({r},{g},{b_val},0.08)"
        rgba_inner  = f"rgba({r},{g},{b_val},0.15)"

        # P5-P95 outer band
        fig.add_trace(go.Scatter(x=x, y=paths[4], mode="lines",
            line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=paths[0], mode="lines",
            line=dict(width=0), fill="tonexty", fillcolor=rgba_outer,
            name=f"{label} P5-P95", hoverinfo="skip"))

        # P25-P75 inner band
        fig.add_trace(go.Scatter(x=x, y=paths[3], mode="lines",
            line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=paths[1], mode="lines",
            line=dict(width=0), fill="tonexty", fillcolor=rgba_inner,
            name=f"{label} P25-P75", hoverinfo="skip"))

        # Median line
        fig.add_trace(go.Scatter(x=x, y=paths[2], mode="lines",
            line=dict(color=col, width=2), name=f"{label} Median",
            hovertemplate=f"Month %{{x:.1f}}<br>${{y:.2f}}<extra>{label} P50</extra>"))

    fig.add_hline(y=spot_price, line_dash="dash", line_color="rgba(255,255,255,0.15)",
        annotation_text=f"SPOT ${spot_price:.2f}",
        annotation_font_color=MUTED, annotation_font_size=10)

    layout = _base_layout(f"PRICE PROJECTION · {metric} · {horizon_months:.0f}M Horizon")
    layout.update(
        xaxis_title="Months",
        yaxis_title="Price (USD/bbl)",
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=GRID, borderwidth=1),
        hovermode="x unified",
    )
    fig.update_layout(**layout)
    return fig