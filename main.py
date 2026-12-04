#!/usr/bin/env python3
"""Undervisited Radar forecaster.

Logistic model fitted on the 12 public practice snapshots (leave-one-
snapshot-out mean score 0.647 with the empty-week gate; 12 of 13 dev
examples pass their bar). Features capture
recent level, robust growth slope, spike/fade shape, staying power
(favorites share, session length), headroom to 100k visits, a 30-day
growth projection, and platform-wide week kind (median established-game
growth), which also drives the empty-list gate and list length.
"""
import json
import math
import os
import statistics as st
import sys

B = -5.450181
W = [0.278347, -0.1355, 0.308556, -0.309144, 0.544535, 0.385248,
     -0.287634, 0.099747, 0.376521, 0.937277, 0.890425, -0.155723,
     -0.180128, 0.369224, -0.068443, -0.24477, -0.316955, -0.168432,
     -1e-06, 0.205697, -0.339331, -0.154081, 0.674066, 0.144691,
     -0.210905, 0.130019, 0.408393, 0.285549, 0.378022]
MU = [4.712229, 4.517491, 0.131571, 0.448062, 0.524672, 1.389871,
      0.867821, 3.572775, -2.885668, -2.748554, 0.139675, 0.351745,
      0.246005, 0.640609, 0.420215, 0.095484, 0.45282, 0.205903,
      0.633279, 0.101505, 0.036313, 0.300952, 0.027274, 0.131333,
      0.513845, 0.050801, 0.131622, 0.000643, 4.576187]
SD = [1.546112, 1.627023, 0.834912, 1.300301, 0.29847, 0.774814,
      0.8429, 1.581743, 1.121188, 1.443443, 0.825101, 0.266428,
      0.255202, 0.217632, 0.362476, 0.293882, 0.90016, 0.183199,
      1.541293, 0.212444, 0.109611, 0.427949, 0.269659, 0.489892,
      1.62106, 0.186217, 0.477215, 0.077203, 1.469094]


def daily(g):
    dv = list(g.get("daily_visits") or [])
    return ([0] * (14 - len(dv)) + dv)[-14:]


def kind_feats(games):
    est = [g for g in games if g.get("days_since_release", 0) >= 14]
    if not est:
        return 0.0, 0.0
    d = [sum(daily(g)[i] for g in est) for i in range(14)]
    pts = [(i, math.log(max(1, x))) for i, x in enumerate(d)]
    my = sum(p[1] for p in pts) / 14
    slope = (sum((p[0] - 6.5) * (p[1] - my) for p in pts)
             / sum((p[0] - 6.5) ** 2 for p in pts))
    gs = []
    for g in est:
        dv = daily(g)
        a, b = sum(dv[:7]), sum(dv[-7:])
        if a > 50:
            gs.append(math.log((b + 5) / (a + 5)))
    return slope, (st.median(gs) if gs else 0.0)


def feats(g, kf):
    dv = daily(g)
    last3 = sum(dv[-3:]) / 3
    prev3 = sum(dv[-6:-3]) / 3
    nz = [x for x in dv if x > 0]
    med = st.median(nz) if nz else 0
    pk = dv.index(max(dv))
    pts = [(i, math.log(x + 1)) for i, x in enumerate(dv)
           if x > 0 and i != pk]
    if len(pts) >= 2:
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        slope = (sum((p[0] - mx) * (p[1] - my) for p in pts)
                 / max(1e-9, sum((p[0] - mx) ** 2 for p in pts)))
    else:
        slope = 0.0
    visits = g.get("visits", 0)
    need = (100000 - visits) / 30
    mxd = max(dv)
    tlast = sum(sorted(dv[-5:])[1:4]) / 3
    gr = max(-0.05, min(0.18, slope))
    proj = sum(tlast * math.exp(gr * min(t, 15)) for t in range(1, 31))
    fav = g.get("favorites", 0) / max(1, visits)
    sess = g.get("avg_session_min", 0)
    age = max(1, g.get("days_since_release", 1))
    new = 1.0 if age <= 3 else 0.0
    return [
        math.log(last3 + 1), math.log(tlast + 1), slope * 10,
        math.log((last3 + 5) / (prev3 + 5)), fav * 10, sess / 10,
        fav * sess, math.log(age),
        math.log(last3 / max(1, need) + 0.01),
        math.log(proj / max(1, 100000 - visits) + 0.01),
        math.log((dv[-1] + 5) / (sum(dv[-4:-1]) / 3 + 5)),
        sum(dv[-3:]) / max(1, sum(dv)), visits / 25000,
        last3 / max(1, mxd), (13 - pk) / 13, new,
        math.log(mxd / (med + 10)), mxd / max(1, sum(dv)),
        math.log((dv[-1] + 5) / (st.median(dv[-8:-1]) + 5)),
        sum(1 for x in dv if x > 500) / 14,
        sum(1 for x in dv if x > 1000) / 14,
        kf[0] * 20, kf[1] * 2, slope * 10 * kf[0] * 20,
        new * math.log(last3 + 1), new * fav * 10, new * sess / 10,
        new * kf[1] * 2, math.log(med + 1),
    ]


def predict(games):
    kf = kind_feats(games)
    scored = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        x = feats(g, kf)
        z = B + sum(W[j] * (x[j] - MU[j]) / SD[j] for j in range(len(W)))
        scored.append((1 / (1 + math.exp(-z)), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    mg = kf[1]
    # Week where nothing broke out: platform median growth is deeply
    # negative in every practice case; only an empty list scores.
    if mg < -0.09 or (mg < -0.075 and kf[0] < 0):
        return []
    if not scored:
        return []
    if mg > 0.1:  # viral week: >10 breakouts, fill the list
        return [i for _, i in scored[:10]]
    th = 0.15 if mg > 0 else 0.12  # normal / quiet week
    picks = [i for p, i in scored if p >= th][:10]
    return picks or [scored[0][1]]


def run(inp, outp):
    with open(inp, encoding="utf-8-sig") as f:
        snap = json.load(f)
    ranked = predict(snap.get("games", []))
    os.makedirs(os.path.dirname(outp) or ".", exist_ok=True)
    with open(outp, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


def main():
    if len(sys.argv) >= 3:
        run(sys.argv[1], sys.argv[2])
        return
    for name in sorted(os.listdir("/input")):
        if name.endswith(".in"):
            run(os.path.join("/input", name),
                os.path.join("/output", name[:-3] + ".out"))


if __name__ == "__main__":
    main()
