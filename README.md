# Patient Radar

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout" (https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` reads a snapshot from `/input/<id>.in` and writes a ranked list
of at most 10 eligible game ids to `/output/<id>.out`. It is an ensemble
of a logistic breakout classifier and a ridge regression on log visits
gained over the following 30 days, both fitted on the 12 public practice
snapshots and blended 25/75 by within-snapshot rank. Features cover
recent level, robust growth, spike/fade shape, staying power, age
structure, headroom to 100,000 visits, 30-day projections, and platform
week kind read from established games' median growth. Weeks where
nothing broke out get an empty list; viral weeks fill all 10 places;
quiet/normal list length follows the blended probability with
kind-based clamps. Leave-one-snapshot-out mean score 0.740; 12 of 13
dev examples pass their bar.
