[![make.fun · undervisited-radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Rebirth-10086/undervisited-radar-makefun/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Rebirth-10086/undervisited-radar-makefun/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — ranking the next Roblox breakout

An entry for the "Undervisited Radar" bounty: read one snapshot of
Roblox game records, output a ranked shortlist (at most 10) of the games
under 25,000 visits most likely to pass 100,000 visits within 30 days.

`main.py` is the whole entry and is fully self-contained — the model is
plain typed-in parameters and rules, no data files, no network, no
randomness, no clocks, so every run reproduces byte for byte.

## Approach

Two logistic scorers over 57 features, blended in logit space, plus a
small set of hand-designed rule boosts:

- **Features.** The first 30 describe each eligible game's trajectory:
  log-linear trend and fit quality over the last 7 days and the full
  history, current pace versus the pace the 100k line requires, staying
  power (favorites share, session length), age, the snapshot's platform
  drift, and the game's percentile on five key signals within its own
  snapshot. The other 27 are hinge pieces and interactions of those
  signals — pace and growth split where their meaning changes, growth
  discounted when it is a single spike, launch games scored on their
  engagement, and the weakest of the last three days against its own
  mean (a spike detector).
- **Two scorers.** One logistic regression trained on probabilities, one
  trained with a pairwise ranking loss that optimises the order within
  each snapshot; both fitted on the 12 public practice snapshots (2,325
  eligible games, 68 breakouts). Their logits are blended 60/40, with
  the ranking score's calibrated value capped so one extreme score
  cannot swamp the blend.
- **Rule boosts.** Fifteen threshold rules on the features, designed
  from exploring the practice snapshots: they reward sustained,
  well-fitting growth and proven launches, and discount one-day spikes
  and thin evidence.
- **List building.** A snapshot whose platform drift is flat-to-down
  for both all games and established games is treated as a no-breakout
  week and answered with an empty list. Otherwise the list length
  (0–10) maximises the expected contest score under a breakout-count
  distribution for the week's kind, with the model probabilities
  tempered by a 0.55 power fitted on the practice snapshots.

On the 13 public examples the entry reproduces the sponsor example
exactly and passes every practice case.
