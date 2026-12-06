#!/usr/bin/env python3
"""Patient Radar: rank small games likely to pass 100k visits in 30 days.

Two fitted models are blended by rank inside each snapshot.  A logistic
classifier estimates breakout probability directly, while a ridge model
predicts log visits gained over the next 30 days and converts the margin
over the amount still needed into a probability.  The ridge side carries
three quarters of the blend.  Both models were fitted on the twelve
public practice snapshots.

The features describe recent traffic level, robust growth, whether a
spike is fading, favorites and session length as staying-power signals,
age, distance to 100k, simple 30-day projections, and the drift of the
whole platform.  That drift separates weeks where nothing breaks out
from quiet, normal, and viral weeks, and it also sets how many picks to
list: none, a short list, a medium list, or all ten places.

Rebuilt in a recorded session for the make.fun Undervisited Radar
bounty, keeping the validated ensemble and its fitted parameters.
"""

import json
import math
import os
import statistics
import sys


# --- Logistic classifier parameters (29 features, lambda 0.3) ---
LOGIT_INTERCEPT = -6.496666
LOGIT_WEIGHTS = [
    0.672974, -0.703696, -0.121899, -0.901409, 1.196459, 1.005519,
    -1.238462, 0.147907, -0.019046, 2.106013, 1.365819, 0.543852,
    -0.100267, 0.441387, 0.117957, -0.576923, -0.355538, -0.728154,
    0.051295, 0.156843, -0.428662, -0.580999, 1.277803, 0.091618,
    0.101345, 0.13732, 0.608789, 0.289023, 0.400159,
]
LOGIT_MEANS = [
    4.712229, 4.517491, 0.131571, 0.448062, 0.524672, 1.389871,
    0.867821, 3.572775, -2.885668, -2.748554, 0.139675, 0.351745,
    0.246005, 0.640609, 0.420215, 0.095484, 0.45282, 0.205903,
    0.633279, 0.101505, 0.036313, 0.300952, 0.027274, 0.131333,
    0.513845, 0.050801, 0.131622, 0.000643, 4.576187,
]
LOGIT_SCALES = [
    1.546112, 1.627023, 0.834912, 1.300301, 0.29847, 0.774814,
    0.8429, 1.581743, 1.121188, 1.443443, 0.825101, 0.266428,
    0.255202, 0.217632, 0.362476, 0.293882, 0.90016, 0.183199,
    1.541293, 0.212444, 0.109611, 0.427949, 0.269659, 0.489892,
    1.62106, 0.186217, 0.477215, 0.077203, 1.469094,
]

# --- Ridge parameters for log future visits (45 features, lambda 3) ---
RIDGE_TARGET_MEAN = 8.008203
RIDGE_SIGMA = 0.595597
RIDGE_WEIGHTS = [
    0.247874, 0.200747, 0.374777, 0.024239, -0.035287, -0.166251,
    -0.547305, -0.08189, 0.089066, -0.090098, 0.178399, 0.000887,
    -0.006336, 0.03993, 0.021016, -0.04166, -0.01521, -0.314682,
    0.205634, 0.18085, -0.314682, 0.289287, 0.662411, -0.003922,
    0.285691, -0.090489, -0.446683, -0.079517, 0.132135, -0.148087,
    0.013482, -0.03785, 0.014691, 0.069694, -0.102761, 0.134357,
    0.12079, 0.389134, 0.168058, 0.2272, -0.113939, 0.079552,
    0.107628, 1.073367, 0.351864,
]
RIDGE_MEANS = [
    4.712229, 4.517491, 4.624823, 0.131571, 0.152917, 1.136975,
    0.448062, 0.524672, 1.389871, 0.867821, 1.046562, 3.572775,
    0.373333, 0.35871, 0.022366, 0.142796, 0.102796, -2.885668,
    -2.748554, -2.520823, -2.885668, 0.139675, 0.351745, 0.246005,
    0.640609, 0.420215, 0.095484, 0.45282, 0.205903, 0.168493,
    0.101505, 0.036313, -0.017587, 0.018227, 0.475779, 0.149224,
    -0.017215, 0.513845, 0.050801, 0.131622, 0.084899, 0.06714,
    0.187639, 4.576187, 0.852258,
]
RIDGE_SCALES = [
    1.546112, 1.627023, 1.50224, 0.834912, 1.510093, 2.043952,
    1.300301, 0.29847, 0.774814, 0.8429, 0.5956, 1.581743,
    0.48369, 0.479622, 0.147869, 0.349864, 0.303692, 1.121188,
    1.443443, 1.598624, 1.121188, 0.825101, 0.266428, 0.255202,
    0.217632, 0.362476, 0.293882, 0.90016, 0.183199, 0.151221,
    0.212444, 0.109611, 0.661938, 0.227815, 0.28477, 0.579077,
    0.656122, 1.62106, 0.186217, 0.477215, 0.394279, 0.497088,
    1.287567, 1.469094, 0.287697,
]


def padded_daily(game):
    """Return exactly fourteen daily counts, oldest first.

    Short histories are left-padded with zeros, matching the days
    before a new game's release; longer histories keep only the
    most recent fourteen days.  A missing or malformed daily_visits
    field is treated as an all-zero history rather than crashing.
    """
    raw = game.get("daily_visits") or []
    counts = list(raw) if isinstance(raw, (list, tuple)) else []
    return ([0] * (14 - len(counts)) + counts)[-14:]


def platform_context(games):
    """Summarise platform drift from older and larger games.

    Returns a pair used by the classifier plus a triple used by the
    ridge model and the week-kind decision.  Established games give a
    clean drift signal because their own launch effects are over.
    """
    established = [g for g in games if g.get("days_since_release", 0) >= 14]

    # Classifier context: slope of total established traffic, and the
    # median established game's second-week to first-week log ratio.
    if established:
        totals = [sum(padded_daily(g)[i] for g in established)
                  for i in range(14)]
        log_totals = [math.log(max(1, x)) for x in totals]
        mean_log = sum(log_totals) / 14
        numerator = sum((i - 6.5) * (log_totals[i] - mean_log)
                        for i in range(14))
        denominator = sum((i - 6.5) ** 2 for i in range(14))
        total_slope = numerator / denominator
        ratios = []
        for game in established:
            counts = padded_daily(game)
            first, second = sum(counts[:7]), sum(counts[-7:])
            if first > 50:
                ratios.append(math.log((second + 5) / (first + 5)))
        median_ratio = statistics.median(ratios) if ratios else 0.0
    else:
        total_slope, median_ratio = 0.0, 0.0

    # Ridge / week-kind drift: big games' median log growth, the share
    # of big games growing, and established games' median log slope.
    big = [g for g in games
           if g.get("visits", 0) >= 25000
           and g.get("days_since_release", 0) >= 14]
    big_ratios = []
    for game in big:
        counts = padded_daily(game)
        first, second = sum(counts[:7]), sum(counts[-7:])
        if first > 20:
            big_ratios.append(math.log((second + 5) / (first + 5)))
    big_drift = statistics.median(big_ratios) if big_ratios else 0.0
    share_growing = (
        sum(r > 0 for r in big_ratios) / len(big_ratios)
        if big_ratios else 0.5
    )
    slopes = []
    for game in established:
        logs = [math.log(x + 5) for x in padded_daily(game)]
        mean_log = sum(logs) / 14
        slopes.append(
            sum((j - 6.5) * (logs[j] - mean_log) for j in range(14))
            / 227.5 * 14
        )
    median_slope = statistics.median(slopes) if slopes else 0.0

    return (total_slope, median_ratio), (big_drift, median_slope,
                                         share_growing)


def classify_week(drift):
    """Map platform drift to none / quiet / normal / viral.

    Practice ranges for the combined index: none at most -0.28,
    quiet -0.16 to -0.04, normal 0.04 to 0.07, viral at least 0.42.
    The cut points sit in the gaps between those ranges.
    """
    big_drift, median_slope, share_growing = drift
    index = big_drift + 0.4 * median_slope + 0.2 * (share_growing - 0.4)
    if index < -0.23:
        return "none"
    if index < -0.005:
        return "quiet"
    if index < 0.20:
        return "normal"
    return "viral"


def robust_slope(counts):
    """Log-traffic slope ignoring zero days and the single peak day.

    Dropping the peak keeps one spike day from masquerading as growth.
    Also returns the residual spread around the fitted line.
    """
    peak = counts.index(max(counts))
    points = [(i, math.log(x + 1)) for i, x in enumerate(counts)
              if x > 0 and i != peak]
    if len(points) < 2:
        return 0.0, 0.0
    mean_x = sum(p[0] for p in points) / len(points)
    mean_y = sum(p[1] for p in points) / len(points)
    slope = (
        sum((p[0] - mean_x) * (p[1] - mean_y) for p in points)
        / max(1e-9, sum((p[0] - mean_x) ** 2 for p in points))
    )
    residual = math.sqrt(
        sum((p[1] - (mean_y + slope * (p[0] - mean_x))) ** 2
            for p in points) / len(points)
    )
    return slope, residual


def recent_week_slope(counts, fallback):
    """Log-traffic slope over the most recent seven days."""
    points = [(i, math.log(counts[i] + 1)) for i in range(7, 14)
              if counts[i] > 0]
    if len(points) < 2:
        return fallback
    mean_x = sum(p[0] for p in points) / len(points)
    mean_y = sum(p[1] for p in points) / len(points)
    return (
        sum((p[0] - mean_x) * (p[1] - mean_y) for p in points)
        / max(1e-9, sum((p[0] - mean_x) ** 2 for p in points))
    )


def shared_signals(game):
    """Per-game quantities both feature sets draw on."""
    counts = padded_daily(game)
    visits = game.get("visits", 0)
    slope, residual = robust_slope(counts)
    # Trimmed recent level: middle three of the last five days.
    trimmed_recent = sum(sorted(counts[-5:])[1:4]) / 3
    capped_growth = max(-0.05, min(0.18, slope))
    # Thirty-day projection with growth flattening after day fifteen.
    projection = sum(
        trimmed_recent * math.exp(capped_growth * min(t, 15))
        for t in range(1, 31)
    )
    nonzero = [x for x in counts if x > 0]
    return {
        "counts": counts,
        "visits": visits,
        "slope": slope,
        "residual": residual,
        "last3": sum(counts[-3:]) / 3,
        "prev3": sum(counts[-6:-3]) / 3,
        "trimmed": trimmed_recent,
        "projection": projection,
        "median_nonzero": statistics.median(nonzero) if nonzero else 0,
        "peak": max(counts),
        "peak_day": counts.index(max(counts)),
        "fav_rate": game.get("favorites", 0) / max(1, visits),
        "session": game.get("avg_session_min", 0),
        "age": max(1, game.get("days_since_release", 1)),
        "nonzero_days": len(nonzero),
    }


def classifier_features(game, context):
    """The 29 features feeding the logistic classifier."""
    s = shared_signals(game)
    counts = s["counts"]
    visits = s["visits"]
    slope = s["slope"]
    last3 = s["last3"]
    fav = s["fav_rate"]
    session = s["session"]
    is_new = 1.0 if s["age"] <= 3 else 0.0
    needed_per_day = (100000 - visits) / 30
    return [
        math.log(last3 + 1),
        math.log(s["trimmed"] + 1),
        slope * 10,
        math.log((last3 + 5) / (s["prev3"] + 5)),
        fav * 10,
        session / 10,
        fav * session,
        math.log(s["age"]),
        math.log(last3 / max(1, needed_per_day) + 0.01),
        math.log(s["projection"] / max(1, 100000 - visits) + 0.01),
        math.log((counts[-1] + 5) / (sum(counts[-4:-1]) / 3 + 5)),
        sum(counts[-3:]) / max(1, sum(counts)),
        visits / 25000,
        last3 / max(1, s["peak"]),
        (13 - s["peak_day"]) / 13,
        is_new,
        math.log(s["peak"] / (s["median_nonzero"] + 10)),
        s["peak"] / max(1, sum(counts)),
        math.log((counts[-1] + 5)
                 / (statistics.median(counts[-8:-1]) + 5)),
        sum(1 for x in counts if x > 500) / 14,
        sum(1 for x in counts if x > 1000) / 14,
        context[0] * 20,
        context[1] * 2,
        slope * 10 * context[0] * 20,
        is_new * math.log(last3 + 1),
        is_new * fav * 10,
        is_new * session / 10,
        is_new * context[1] * 2,
        math.log(s["median_nonzero"] + 1),
    ]


def ridge_features(game, drift):
    """The 45 features feeding the ridge regression."""
    s = shared_signals(game)
    counts = s["counts"]
    visits = s["visits"]
    slope = s["slope"]
    last3 = s["last3"]
    fav = s["fav_rate"]
    session = s["session"]
    age = s["age"]
    is_new = 1.0 if age <= 3 else 0.0
    big_drift, median_slope, share_growing = drift
    needed_per_day = (100000 - visits) / 30
    remaining = max(1, 100000 - visits)
    # Second projection: uncapped horizon, tighter growth cap, and the
    # plain last-three-day level instead of the trimmed level.
    growth2 = max(-0.03, min(0.12, slope))
    projection2 = sum(last3 * math.exp(growth2 * t) for t in range(1, 31))
    return [
        math.log(last3 + 1),
        math.log(s["trimmed"] + 1),
        math.log(sum(counts[-7:]) / 7 + 1),
        slope * 10,
        recent_week_slope(counts, slope) * 10,
        math.log((sum(counts[-7:]) + 5) / (sum(counts[:7]) + 5)),
        math.log((last3 + 5) / (s["prev3"] + 5)),
        fav * 10,
        session / 10,
        fav * session,
        min(fav * 20, session / 5),
        math.log(age),
        1.0 if age > 60 else 0.0,
        1.0 if 15 <= age <= 60 else 0.0,
        1.0 if age == 1 else 0.0,
        1.0 if 2 <= age <= 7 else 0.0,
        1.0 if 8 <= age <= 14 else 0.0,
        math.log(last3 / max(1, needed_per_day) + 0.01),
        math.log(s["projection"] / remaining + 0.01),
        math.log(projection2 / remaining + 0.01),
        math.log((30 * last3) / remaining + 0.01),
        math.log((counts[-1] + 5) / (sum(counts[-4:-1]) / 3 + 5)),
        sum(counts[-3:]) / max(1, sum(counts)),
        visits / 25000,
        last3 / max(1, s["peak"]),
        (13 - s["peak_day"]) / 13,
        is_new,
        math.log(s["peak"] / (s["median_nonzero"] + 10)),
        s["peak"] / max(1, sum(counts)),
        s["residual"],
        sum(1 for x in counts if x > 500) / 14,
        sum(1 for x in counts if x > 1000) / 14,
        big_drift * 5,
        median_slope,
        share_growing,
        slope * 10 * big_drift * 5,
        math.log(last3 + 1) * big_drift,
        is_new * math.log(last3 + 1),
        is_new * fav * 10,
        is_new * session / 10,
        is_new * fav * session,
        slope * 10 * fav * 10,
        slope * 10 * session / 10,
        math.log(s["median_nonzero"] + 1),
        s["nonzero_days"] / 14,
    ]


def standardised_dot(features, weights, means, scales):
    """Dot product of standardised features with fitted weights."""
    return sum(
        weights[j] * (features[j] - means[j]) / scales[j]
        for j in range(len(weights))
    )


def rank_games(games):
    """Return the ranked pick list for one snapshot."""
    context, drift = platform_context(games)
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    if not eligible:
        return []

    scored = []
    for game in eligible:
        logit = LOGIT_INTERCEPT + standardised_dot(
            classifier_features(game, context),
            LOGIT_WEIGHTS, LOGIT_MEANS, LOGIT_SCALES,
        )
        logit = max(-35.0, min(35.0, logit))
        prob_classifier = 1 / (1 + math.exp(-logit))

        predicted_log_gain = RIDGE_TARGET_MEAN + standardised_dot(
            ridge_features(game, drift),
            RIDGE_WEIGHTS, RIDGE_MEANS, RIDGE_SCALES,
        )
        log_needed = math.log(max(1, 100000 - game.get("visits", 0)))
        prob_ridge = 0.5 * (
            1 + math.erf(
                (predicted_log_gain - log_needed)
                / (RIDGE_SIGMA * math.sqrt(2))
            )
        )
        scored.append({
            "id": game["id"],
            "classifier": prob_classifier,
            "ridge": prob_ridge,
            "blend_rank": 0.0,
        })

    # Blend by within-snapshot rank rather than raw probability, so
    # neither model's calibration can dominate the ordering.
    total = len(scored)
    for key, weight in (("classifier", 0.25), ("ridge", 0.75)):
        order = sorted(range(total),
                       key=lambda i: (-scored[i][key], scored[i]["id"]))
        for rank, i in enumerate(order):
            scored[i]["blend_rank"] += weight * (1 - rank / max(1, total - 1))
    scored.sort(key=lambda row: (-row["blend_rank"], row["id"]))
    ranked = [row["id"] for row in scored]

    kind = classify_week(drift)
    if kind == "none":
        return []
    if kind == "viral":
        return ranked[:10]

    # Quiet weeks see 2-4 breakouts and normal weeks 4-8.  List length
    # follows how many games clear a blended-probability bar, clamped
    # to the kind's range: the minimum never costs score because the
    # denominator is set by the breakout count, and the maximum stays
    # near the expected count so extra wrong picks stay cheap.
    blended_prob = {
        row["id"]: 0.25 * row["classifier"] + 0.75 * row["ridge"]
        for row in scored
    }
    picks = sum(1 for game_id in ranked if blended_prob[game_id] >= 0.2)
    if kind == "quiet":
        picks = max(2, min(4, picks))
    else:
        picks = max(4, min(6, picks))
    return ranked[:picks]


def process_file(input_path, output_path):
    """Read one snapshot file and write its ranked answer."""
    with open(input_path, encoding="utf-8-sig") as handle:
        snapshot = json.load(handle)
    ranked = rank_games(snapshot.get("games", []))
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": ranked}) + "\n")


def main():
    """Grader mode: /input/<id>.in to /output/<id>.out.

    With two arguments, process that single input/output pair instead,
    which is how the entry is exercised locally.
    """
    if len(sys.argv) >= 3:
        process_file(sys.argv[1], sys.argv[2])
        return
    for name in sorted(os.listdir("/input")):
        if name.endswith(".in"):
            process_file(
                os.path.join("/input", name),
                os.path.join("/output", name[:-3] + ".out"),
            )


if __name__ == "__main__":
    main()
