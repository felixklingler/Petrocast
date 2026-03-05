"""
Claude AI agent for PETROCAST onboarding.

Provides three functions that call the Anthropic API:
  - summarize_market()            : Explains a Polymarket market in plain English.
  - match_market_to_topic()       : Selects the best market from a candidate list.
  - generate_scenario_commentary(): Writes analyst commentary on simulation results.

All functions degrade gracefully — if the API is unavailable or returns malformed
output, a sensible fallback string is returned instead of raising an exception.
"""

import os
import json
import anthropic
from dotenv import load_dotenv

load_dotenv()

_client = None

SYSTEM_PROMPT = """You are PETROCAST, a quantitative market intelligence assistant specialising
in oil price dynamics and geopolitical risk. Be concise (2-3 sentences max), factual, and
professional. Bloomberg terminal tone — direct, data-driven, no fluff.
When outputting JSON, output ONLY valid JSON with no markdown or preamble."""


def get_client() -> anthropic.Anthropic:
    """
    Return a cached Anthropic API client, creating it on first call.

    Reads ANTHROPIC_API_KEY from environment or .env file. The client is
    cached in the module-level _client variable to avoid repeated initialisation.

    Returns:
        anthropic.Anthropic: Authenticated API client instance.

    Raises:
        ValueError: If ANTHROPIC_API_KEY is not set in the environment.
    """
    global _client
    if _client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. "
                "Add it to your .env file: ANTHROPIC_API_KEY=sk-ant-..."
            )
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


def summarize_market(market: dict) -> str:
    """
    Ask Claude to explain a Polymarket market in plain English for an oil trader.

    Sends the market question, probability, days remaining, and volume to Claude
    and requests a 2-3 sentence explanation of what the market measures and why
    it matters for oil prices.

    Args:
        market (dict): Market data dict containing keys:
                       - "question" (str): The Polymarket question text.
                       - "probability" (float): Current YES probability (0-1).
                       - "days_remaining" (float): Days until market resolution.
                       - "volume" (float): Total USD traded volume.

    Returns:
        str: 2-3 sentence plain-English explanation of the market.
             Falls back to a basic formatted string if the API call fails.
    """
    if not isinstance(market, dict):
        return "Market data unavailable."

    question    = market.get("question", "Unknown market")
    probability = market.get("probability")
    days        = market.get("days_remaining", 0)
    volume      = market.get("volume", 0)

    if probability is None:
        return f"{question} — probability data unavailable."

    prompt = (
        f"Summarize this Polymarket prediction market for a trader focused on oil prices.\n\n"
        f"Market question: {question}\n"
        f"Current YES probability: {probability * 100:.1f}%\n"
        f"Days remaining: {days:.1f}\n"
        f"Volume: ${volume:,.0f}\n\n"
        f"In 2-3 sentences: what is this market measuring, and why does it matter for oil prices?"
    )

    try:
        msg = get_client().messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text.strip()
    except anthropic.AuthenticationError:
        return "API key invalid — check your ANTHROPIC_API_KEY in .env."
    except anthropic.RateLimitError:
        return f"{question} — {probability * 100:.1f}% probability. (Rate limit reached.)"
    except Exception:
        return f"{question} — {probability * 100:.1f}% probability."


def match_market_to_topic(topic_label: str, markets: list) -> int:
    """
    Select the Polymarket market that best represents a given geopolitical topic.

    Sends all candidate markets to Claude and asks it to pick the index of the
    most relevant one for oil price modelling. Falls back to index 0 on any error.

    Args:
        topic_label (str): Human-readable topic name, e.g. "Middle East Conflict Escalation".
        markets (list[dict]): List of market dicts, each containing at minimum:
                              - "question" (str)
                              - "probability" (float)
                              - "volume" (float)

    Returns:
        int: Index into `markets` of the best-matching market.
             Returns 0 if Claude is unavailable or returns an invalid index.
    """
    if not markets:
        return 0
    if len(markets) == 1:
        return 0
    if not isinstance(topic_label, str) or not topic_label.strip():
        return 0

    options = "\n".join(
        f"{i}: {m.get('question', 'Unknown')} "
        f"(prob={m['probability'] * 100:.1f}%, vol=${m.get('volume', 0):,.0f})"
        if m.get("probability") is not None
        else f"{i}: {m.get('question', 'Unknown')} (vol=${m.get('volume', 0):,.0f})"
        for i, m in enumerate(markets)
    )

    prompt = (
        f"Which Polymarket market BEST represents this topic for oil price modelling?\n\n"
        f"Topic: {topic_label}\n\n"
        f"Candidate markets:\n{options}\n\n"
        f"Respond ONLY with a JSON object: "
        f'{{\"best_index\": <integer>, \"reason\": \"<one sentence>\"}}'
    )

    try:
        msg = get_client().messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=100,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw    = msg.content[0].text.strip()
        parsed = json.loads(raw)
        idx    = int(parsed.get("best_index", 0))
        return max(0, min(idx, len(markets) - 1))
    except (json.JSONDecodeError, KeyError, ValueError):
        # Claude returned non-JSON or unexpected structure — default to first market
        return 0
    except Exception:
        return 0


def generate_scenario_commentary(
    metric: str,
    horizon_months: float,
    spot_price: float,
    baseline_stats: dict,
    user_stats: dict,
    topic_overrides: dict,
) -> str:
    """
    Generate a 3-sentence analyst commentary comparing baseline vs user simulation.

    Summarises the direction of divergence between the Polymarket consensus scenario
    and the user-calibrated scenario, highlighting the key probability overrides
    that drove the difference and characterising the resulting risk skew.

    Args:
        metric (str): Oil metric name, e.g. "WTI Crude" or "Brent Crude".
        horizon_months (float): Projection horizon in months.
        spot_price (float): Current spot price in USD/bbl.
        baseline_stats (dict): Stats dict from the Polymarket baseline SimResult.
                               Must contain keys: p5, p50, p95.
        user_stats (dict): Stats dict from the user scenario SimResult.
                           Must contain keys: p5, p50, p95.
        topic_overrides (dict): Mapping of topic_id to override metadata. Each value
                                must contain: "label" (str), "market_prob" (float),
                                "user_prob" (float), "overridden" (bool).

    Returns:
        str: 3-sentence analyst commentary string.
             Falls back to a generic summary if the API call fails.
    """
    if not baseline_stats or not user_stats:
        return "Simulation complete. Compare the distributions above for scenario divergence."

    overrides_text = ""
    for topic, data in topic_overrides.items():
        if data.get("overridden"):
            try:
                overrides_text += (
                    f"\n- {data.get('label', topic)}: "
                    f"Market={data['market_prob'] * 100:.0f}% → "
                    f"User={data['user_prob'] * 100:.0f}%"
                )
            except (KeyError, TypeError):
                continue

    prompt = (
        f"Write a 3-sentence analyst commentary comparing these two {metric} price scenarios "
        f"over {horizon_months:.0f} months from a spot of ${spot_price:.2f}/bbl:\n\n"
        f"Polymarket Baseline:\n"
        f"  Median: ${baseline_stats['p50']:.2f} | "
        f"P5: ${baseline_stats['p5']:.2f} | P95: ${baseline_stats['p95']:.2f}\n\n"
        f"User Scenario:\n"
        f"  Median: ${user_stats['p50']:.2f} | "
        f"P5: ${user_stats['p5']:.2f} | P95: ${user_stats['p95']:.2f}\n\n"
        f"User probability overrides from market consensus:"
        f"{overrides_text if overrides_text else ' None (agreed with all market probabilities)'}\n\n"
        f"Focus on: (1) direction of divergence, (2) key driver from overrides, (3) risk skew."
    )

    try:
        msg = get_client().messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=250,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text.strip()
    except anthropic.AuthenticationError:
        return "API key invalid — commentary unavailable. Check ANTHROPIC_API_KEY in .env."
    except anthropic.RateLimitError:
        return "Rate limit reached — commentary unavailable. Compare distributions above."
    except Exception:
        return "Simulation complete. Compare the distributions above for scenario divergence."