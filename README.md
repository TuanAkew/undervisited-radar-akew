# Patient Radar

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout":
https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

## What it does

`main.py` reads one snapshot from `/input/<id>.in` and writes a ranked
list of at most ten eligible game ids (under 25,000 total visits) to
`/output/<id>.out`: the games likeliest to pass 100,000 visits within
the following 30 days, likeliest first. With two command-line arguments
it processes that single input/output pair instead.

## How it works

Two models fitted on the twelve public practice snapshots are blended
by within-snapshot rank, 25% logistic breakout classifier and 75% ridge
regression on log visits gained over the next 30 days. Features cover
recent traffic level, robust growth slope with the peak day removed,
spike/fade shape, favorites share and session length as staying-power
signals, age structure, headroom to 100,000 visits, 30-day projections,
and platform drift read from established and large games.

That drift also identifies the kind of week. Weeks where nothing broke
out get an empty list, viral weeks fill all ten places, and quiet or
normal weeks list as many games as clear a blended-probability bar,
clamped to the range expected for that kind of week.

Leave-one-snapshot-out mean score on the practice snapshots is 0.740,
and 12 of the 13 dev examples pass their bar. The program is
deterministic: two runs on the same snapshot write identical bytes.
