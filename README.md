[![make.fun · undervisited-radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Rebirth-10086/undervisited-radar-makefun/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Rebirth-10086/undervisited-radar-makefun/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — ranking the next Roblox breakout

An entry for make.fun's "Undervisited Radar" bounty. `main.py` reads the
snapshot mounted in `/input` and writes a ranked shortlist of up to 10 games
under 25,000 visits — the ones it expects to pass 100,000 visits within the
next 30 days — to `/output/<same-id>.out`.

Approach: each eligible game is scored by an ensemble of a gradient-boosted
tree model (`model.py`, 350 depth-3 trees) and a logistic regression,
weighted 0.7/0.3, both trained offline on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts). The 30 features per game capture what separates breakouts
from look-alikes in the practice data:

- **Trajectory, spike-proofed**: a log-linear fit over the last 7 days gives
  the recent growth slope, the fitted current level, and the fit's R² —
  smooth growers have high R², one-day spikes that are already fading have
  low R², and both slope and R² are shrunk when a game has only a few days
  of history (a two-point fit always looks perfect).
- **Pace**: current daily visits versus the daily pace the 100k line
  requires from this game's starting visits.
- **Staying power**: favorites share and average session length, which the
  simulation ties to how long growth lasts.
- **Context**: the game's age, how much of its traffic is recent, and the
  snapshot's platform drift (all games and established games separately);
  five features are the game's percentile on key signals within its own
  snapshot.

Two decisions sit on top of the ranking. A snapshot whose platform drift is
flat-to-down on both measures is called a no-breakout week and answered with
an empty list (the only way to score there). Otherwise the list length is
chosen to maximize the expected contest score under a breakout-count
distribution for the week's kind, inferred from its drift — long lists pay
off in viral weeks, short ones in quiet weeks.

The program is pure Python 3.13 standard library, deterministic (no
randomness, no clocks), and runs in a fraction of the 2-second case limit.
