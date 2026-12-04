# Patient Radar

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout" (https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` reads a snapshot from `/input/<id>.in` and writes a ranked list
of at most 10 eligible game ids to `/output/<id>.out`. It is a logistic
model fitted on the 12 public practice snapshots, with features for
recent level, robust growth, spike/fade shape, staying power, headroom
to 100,000 visits, a 30-day projection, and platform week kind. Weeks
where the platform median growth is deeply negative get an empty list;
viral weeks fill all 10 places.
