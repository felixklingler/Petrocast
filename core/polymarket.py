"""
Polymarket market data for PETROCAST.

Provides curated, hardcoded prediction markets selected for direct mechanical
relevance to oil prices (supply disruption, demand destruction, monetary policy).
Each market was manually verified on polymarket.com.

Also attempts a live API supplement via the Gamma API, with strict keyword
filtering to prevent irrelevant markets from appearing.

Last updated: 2026-03-03 — refresh weekly at polymarket.com
"""

import requests
import json
from datetime import datetime, timezone, timedelta
from typing import Optional

GAMMA_BASE = "https://gamma-api.polymarket.com"

# ── Curated hardcoded markets ─────────────────────────────────────────────────
# Selection rationale per topic:
#   middle_east : Hormuz disruption + Iran strike (direct supply shock vectors)
#   us_politics : Iran/Venezuela sanctions + energy tariffs (supply policy)
#   recession   : GDP/unemployment timing (demand destruction)
#   china_taiwan: Taiwan strait + South China Sea (tanker route disruption)
#   oil_shock   : OPEC production + WTI/Brent price levels + SPR (direct supply)
#   fed_rates   : FOMC rate decisions (USD strength + demand signal)

CURATED_MARKETS = {
    "middle_east": [
        {"id": "hc_me_1", "question": "Will Iran close or disrupt the Strait of Hormuz in 2026?",
         "probability": 0.09, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 1800000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_me_2", "question": "Will Israel conduct a major military strike on Iran in 2026?",
         "probability": 0.22, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 4100000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_me_3", "question": "Will Iran nuclear deal or agreement be reached in 2026?",
         "probability": 0.18, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 2200000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_me_4", "question": "Gaza ceasefire holds through end of March 2026?",
         "probability": 0.42, "days_remaining": 28.0, "hours_remaining": 672.0,
         "volume": 2500000, "active": True, "end_date": "2026-03-31T00:00:00+00:00"},
    ],
    "us_politics": [
        {"id": "hc_us_1", "question": "Will the US reimpose full sanctions on Iranian oil in 2026?",
         "probability": 0.54, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 980000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_us_2", "question": "Will the US impose new tariffs on energy imports in 2026?",
         "probability": 0.31, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 760000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_us_3", "question": "Trump out as President before 2027?",
         "probability": 0.18, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 4000000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_us_4", "question": "Will the US lift Venezuela oil sanctions in 2026?",
         "probability": 0.21, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 430000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
    ],
    "recession": [
        {"id": "hc_rec_1", "question": "Will the US enter a recession in 2026?",
         "probability": 0.38, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 4500000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_rec_2", "question": "Will US GDP growth be negative in Q1 2026?",
         "probability": 0.22, "days_remaining": 60.0, "hours_remaining": 1440.0,
         "volume": 780000, "active": True, "end_date": "2026-04-30T00:00:00+00:00"},
        {"id": "hc_rec_3", "question": "US unemployment rate above 5% by end of 2026?",
         "probability": 0.29, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 1200000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_rec_4", "question": "Global recession in 2026?",
         "probability": 0.27, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 2100000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
    ],
    "china_taiwan": [
        {"id": "hc_ct_1", "question": "Will China invade or blockade Taiwan in 2026?",
         "probability": 0.07, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 3100000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_ct_2", "question": "Major military escalation in Taiwan Strait by end of 2026?",
         "probability": 0.11, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 1500000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_ct_3", "question": "Will China impose economic sanctions disrupting South China Sea trade in 2026?",
         "probability": 0.16, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 540000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
    ],
    "oil_shock": [
        {"id": "hc_oil_1", "question": "Will OPEC+ increase production quotas in Q2 2026?",
         "probability": 0.44, "days_remaining": 119.0, "hours_remaining": 2856.0,
         "volume": 1950000, "active": True, "end_date": "2026-06-30T00:00:00+00:00"},
        {"id": "hc_oil_2", "question": "Will WTI crude oil exceed $100/barrel in 2026?",
         "probability": 0.19, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 2200000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_oil_3", "question": "Will Brent crude oil fall below $60/barrel in 2026?",
         "probability": 0.14, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 870000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_oil_4", "question": "Will the US release emergency oil from the Strategic Petroleum Reserve in 2026?",
         "probability": 0.23, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 620000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
    ],
    "fed_rates": [
        {"id": "hc_fed_1", "question": "Will the Fed cut rates at the March 2026 FOMC meeting?",
         "probability": 0.08, "days_remaining": 19.0, "hours_remaining": 456.0,
         "volume": 3800000, "active": True, "end_date": "2026-03-22T00:00:00+00:00"},
        {"id": "hc_fed_2", "question": "Fed rate cut by June 2026?",
         "probability": 0.55, "days_remaining": 119.0, "hours_remaining": 2856.0,
         "volume": 5200000, "active": True, "end_date": "2026-06-30T00:00:00+00:00"},
        {"id": "hc_fed_3", "question": "Will the Federal Reserve cut rates 3 or more times in 2026?",
         "probability": 0.31, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 2900000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
        {"id": "hc_fed_4", "question": "Will the Fed raise rates in 2026?",
         "probability": 0.09, "days_remaining": 303.0, "hours_remaining": 7272.0,
         "volume": 1100000, "active": True, "end_date": "2026-12-31T00:00:00+00:00"},
    ],
}

# Words that indicate a market is a meme/novelty bet irrelevant to oil prices
_MEME_BLOCKLIST = [
    "gta", "jesus", "bitcoin", "super bowl", "oscar", "grammy",
    "taylor swift", "nfl", "nba", "world cup", "election 2028",
    "pope", "royal", "celebrity",
]


def _extract_probability(market: dict) -> Optional[float]:
    """
    Extract the YES probability from a raw Gamma API market dict.

    Tries multiple field formats in order of reliability:
    1. outcomePrices array paired with outcomes array (most common Gamma format).
    2. Direct scalar fields: probability, lastTradePrice, price.

    Args:
        market (dict): Raw market dict from the Gamma API response.

    Returns:
        float: YES probability rounded to 4 decimal places, or None if not found.
    """
    outcomes = market.get("outcomes")
    prices   = market.get("outcomePrices")

    if outcomes and prices:
        if isinstance(outcomes, str):
            try: outcomes = json.loads(outcomes)
            except (json.JSONDecodeError, ValueError): outcomes = []
        if isinstance(prices, str):
            try: prices = json.loads(prices)
            except (json.JSONDecodeError, ValueError): prices = []
        for outcome, price in zip(outcomes, prices):
            if str(outcome).strip().upper() == "YES":
                try: return round(float(price), 4)
                except (ValueError, TypeError): pass

    for key in ("probability", "lastTradePrice", "price"):
        val = market.get(key)
        if val is not None:
            try: return round(float(val), 4)
            except (ValueError, TypeError): pass

    return None


def _fetch_live_supplement(keywords: list, min_hours: float, seen_ids: set) -> list:
    """
    Attempt to fetch additional relevant markets from the Gamma API.

    Searches using the first two keywords and applies strict filtering:
    - Question must contain at least one keyword (case-insensitive).
    - Question must not contain any meme/novelty blocklist terms.
    - Market must expire within 18 months and after min_hours.

    Failures are caught silently — the function always returns a list
    (empty on any network or parsing error).

    Args:
        keywords (list[str]): Topic-specific search keywords.
        min_hours (float): Minimum hours remaining on market to include.
        seen_ids (set): Market IDs already collected (deduplication).

    Returns:
        list[dict]: List of parsed market dicts passing all filters.
                    Returns [] on any API or parsing failure.
    """
    now     = datetime.now(timezone.utc)
    max_end = now + timedelta(days=548)
    min_end = now + timedelta(hours=min_hours)
    results = []

    for kw in keywords[:2]:
        try:
            response = requests.get(
                f"{GAMMA_BASE}/markets",
                params={
                    "search": kw, "active": "true", "closed": "false",
                    "limit": 20, "order": "volume", "ascending": "false",
                },
                timeout=5,
            )
            if response.status_code != 200:
                continue

            raw     = response.json()
            markets = raw if isinstance(raw, list) else raw.get("markets", raw.get("data", []))

            for m in markets:
                mid = str(m.get("id") or "")
                if not mid or mid in seen_ids:
                    continue

                question = m.get("question") or m.get("title") or ""
                if not question:
                    continue

                # Keyword relevance check
                if not any(k.lower() in question.lower() for k in keywords):
                    continue

                # Meme/novelty blocklist check
                if any(bad in question.lower() for bad in _MEME_BLOCKLIST):
                    continue

                # Date parsing and window check
                end_dt = None
                for key in ("endDate", "end_date_iso", "endDateIso"):
                    val = m.get(key, "")
                    if not val:
                        continue
                    try:
                        if val.endswith("Z"):
                            val = val[:-1] + "+00:00"
                        end_dt = datetime.fromisoformat(val)
                        if end_dt.tzinfo is None:
                            end_dt = end_dt.replace(tzinfo=timezone.utc)
                        break
                    except (ValueError, TypeError):
                        continue

                if end_dt is None:
                    continue

                hours_left = (end_dt - now).total_seconds() / 3600
                if hours_left <= min_hours or end_dt > max_end:
                    continue

                seen_ids.add(mid)
                results.append({
                    "id":              mid,
                    "question":        question,
                    "end_date":        end_dt.isoformat(),
                    "hours_remaining": round(hours_left, 1),
                    "days_remaining":  round(hours_left / 24, 1),
                    "probability":     _extract_probability(m),
                    "volume":          float(m.get("volume") or 0),
                    "active":          True,
                })

        except requests.exceptions.Timeout:
            continue   # API too slow — skip this keyword
        except requests.exceptions.ConnectionError:
            break      # No network at all — stop trying
        except Exception:
            continue

    return results


def search_markets_for_topic(
    keywords: list,
    min_hours_remaining: float = 1.0,
    top_n: int = 6,
    topic_id: str = "",
) -> list:
    """
    Return prediction markets relevant to a given oil-price topic.

    Combines two sources:
      1. Hardcoded curated markets from CURATED_MARKETS (always reliable).
      2. Live Gamma API results filtered by keyword and meme blocklist.

    Markets are filtered by min_hours_remaining and sorted by days remaining
    (most imminent first), so the closest-expiring actionable markets appear first.

    Args:
        keywords (list[str]): Search keywords for the live API supplement.
        min_hours_remaining (float): Minimum hours until expiry to include a market.
                                     Default 1.0.
        top_n (int): Maximum number of markets to return. Default 6.
        topic_id (str): Topic identifier matching a key in CURATED_MARKETS,
                        e.g. "middle_east", "fed_rates". Default "" (no curated markets).

    Returns:
        list[dict]: Up to top_n market dicts, each containing:
                    - id, question, probability, days_remaining, hours_remaining,
                      volume, active, end_date.
                    Returns [] if no markets pass all filters.

    Raises:
        TypeError: If keywords is not a list.
    """
    if not isinstance(keywords, list):
        raise TypeError(f"keywords must be a list, got {type(keywords).__name__}")

    seen_ids = set()
    results  = []

    # 1. Hardcoded curated markets — always included first
    for m in CURATED_MARKETS.get(topic_id, []):
        if m.get("hours_remaining", 999) > min_hours_remaining:
            seen_ids.add(m["id"])
            results.append(dict(m))

    # 2. Live API supplement — failures are silently ignored
    live = _fetch_live_supplement(keywords, min_hours_remaining, seen_ids)
    results.extend(live)

    results.sort(key=lambda x: x.get("days_remaining", 999))
    return results[:top_n]


# Search keywords used by the live API supplement.
# Phrased to match real Polymarket question text.
TOPIC_KEYWORDS = {
    "middle_east":  ["Hormuz", "Iran oil", "Israel Iran", "Iran nuclear", "Iran attack", "IDF strike"],
    "us_politics":  ["Iran sanctions", "Venezuela sanctions", "energy tariff", "oil sanctions", "Trump energy"],
    "recession":    ["US recession", "GDP contraction", "unemployment rate", "global recession"],
    "china_taiwan": ["Taiwan invasion", "Taiwan strait", "China blockade", "South China Sea"],
    "oil_shock":    ["OPEC production", "WTI crude", "Brent crude", "oil price", "SPR release"],
    "fed_rates":    ["Fed rate cut", "FOMC rate", "interest rate cut", "Federal Reserve cut"],
}