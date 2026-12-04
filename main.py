"""Undervisited Radar: rank the Roblox games likeliest to break out.

Reads the one snapshot mounted in /input and writes {"ranked": [...]} to
/output/<same-id>.out.

Model: an ensemble of (a) a gradient-boosted tree ensemble and (b) a
logistic regression, weighted 0.7/0.3, both trained on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts) to estimate each eligible game's
probability of reaching 100,000 visits within 30 days. Features describe
the game's recent trajectory (log-linear trend and fit quality over the
last 7 days and the full history), its current pace versus the pace the
100k line requires, staying power (favorites share, session length), age,
and the snapshot's platform drift; five features are the game's percentile
on key signals within its own snapshot. A snapshot whose platform drift
is flat-to-down for both all games and established games is treated as a
no-breakout week and answered with an empty list. Otherwise the list
length (0-10) is chosen to maximize the expected contest score under a
breakout-count distribution for the week's kind (from its drift).
Deterministic: no randomness, no clocks.
"""

import json
import math
import os

# ---------------------------------------------------------------- model data
# Logistic-regression parameters (features standardized with MU/SD).
LOG_W = [0.120752,-0.919192,-0.001477,1.150100,0.436291,-0.218831,0.206401,-0.137187,-0.366470,-0.234993,-0.105040,0.229652,-0.676844,0.244222,0.498912,-0.228718,-0.308621,0.946572,0.086962,0.840340,-0.294038,-0.195584,-0.086547,-0.812338,-0.529297,-0.048468,0.218045,0.477152,0.589444,0.646448]
LOG_B = -4.524056
MU = [4.712229,0.014650,0.355487,0.004067,0.015986,0.037476,0.524672,1.389871,3.572775,0.547756,0.852258,0.098538,0.033797,1.352264,1.098380,2.103781,8.060291,4.727005,0.095484,4.727516,0.121102,0.867821,0.513845,0.320000,0.267957,0.500000,0.500000,0.500000,0.500000,0.500000]
SD = [1.546112,0.140735,0.302377,0.096888,0.100175,0.786936,0.298470,0.774814,1.581743,0.369869,0.287697,0.155201,0.126521,0.341341,0.229769,1.228010,1.314990,1.558874,0.293882,1.571009,0.862818,0.842900,1.621060,0.466476,0.442895,0.290169,0.290169,0.290169,0.290169,0.290169]

# Gradient-boosted trees live in model.py beside this file (fitted weights
# as text data). If it cannot be loaded, the logistic model alone is used.
GBM_BASE = 0.0
GBM_LR = 0.0
GBM_TREES = []

_HERE = os.path.dirname(os.path.abspath(__file__))
try:
    with open(os.path.join(_HERE, "model.py"), "r", encoding="utf-8") as _fh:
        _ns = {}
        exec(compile(_fh.read(), "model.py", "exec"), _ns)
    GBM_BASE = _ns["BASE"]
    GBM_LR = _ns["LR"]
    GBM_TREES = _ns["TREES"]
except Exception:
    pass

# ---------------------------------------------------------------- features

def _fit(seg):
    """Log-linear fit of log(v+1) over the segment: (slope, fitted last, R^2)."""
    n = len(seg)
    if n < 2:
        return 0.0, float(seg[-1] if seg else 0), 0.0
    ys = [math.log(v + 1) for v in seg]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in range(n))
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in enumerate(ys))
    slope = sxy / sxx if sxx else 0.0
    r2 = (sxy * sxy) / (sxx * syy) if sxx and syy else 0.0
    fit_last = math.exp(my + slope * (n - 1 - mx)) - 1
    return slope, fit_last, r2


def _base_features(g, dall, dest):
    d = g["daily_visits"]
    n = len(d)
    start = 0
    while start < n and d[start] == 0:
        start += 1
    seg = d[start:]
    m = len(seg)
    s7, lf7, r27 = _fit(seg[-7:])
    sf, _, _ = _fit(seg)
    rel = min(1.0, m / 5.0)
    rel2 = min(1.0, max(0, m - 1) / 4.0)
    s7s = s7 * rel
    r27s = r27 * rel2
    last3 = sum(d[-3:]) / len(d[-3:])
    last7 = sum(d[-7:]) / len(d[-7:])
    first7 = sum(seg[:7]) / max(1, min(7, m)) if m else 0.0
    favr = g["favorites"] / g["visits"] if g["visits"] else 0.0
    need = (100000 - g["visits"]) / 30.0
    pace = last3 / need if need > 0 else 9.0
    pace_c = min(pace, 1.2)
    recent = sum(d) / g["visits"] if g["visits"] else 0.0
    mx = max(d) if d else 0
    ll3 = math.log(last3 + 1)
    launch = 1.0 if m <= 3 else 0.0
    return [
        ll3,                                            # 0 log last-3-days mean
        s7s,                                            # 1 recent slope (shrunk)
        r27s,                                           # 2 recent fit R^2 (shrunk)
        s7s * r27s,                                     # 3 effective growth
        sf,                                             # 4 full-history slope
        math.log(last7 / first7) if first7 > 0 else 0.0,  # 5 log growth last7/first7
        favr * 10,                                      # 6 favorites share x10
        g["avg_session_min"] / 10.0,                    # 7 session length /10
        math.log(g["days_since_release"]),              # 8 log age
        min(recent, 1.5),                               # 9 share of visits in window
        m / 14.0,                                       # 10 visible history length
        pace_c,                                         # 11 pace vs required pace
        pace_c * pace_c,                                # 12 pace squared
        dall,                                           # 13 platform drift (all)
        dest,                                           # 14 platform drift (established)
        (mx / last7) if last7 > 0 else 0.0,             # 15 spike ratio
        math.log(g["visits"] + 1),                      # 16 log visits
        math.log(lf7 + 1),                              # 17 log fitted level
        launch,                                         # 18 brand-new launch
        math.log((seg[-1] if seg else 0) + 1),          # 19 log last day
        ll3 * s7s,                                      # 20 level x growth
        (favr * 10) * (g["avg_session_min"] / 10.0),    # 21 staying-power product
        launch * ll3,                                   # 22 launch x level
        1.0 if g["days_since_release"] > 90 else 0.0,   # 23 old game
        1.0 if (recent > 0.999 and g["days_since_release"] <= 14) else 0.0,  # 24 all traffic recent
    ]


def _percentiles(base, idx):
    order = sorted(range(len(base)), key=lambda i: base[i][idx])
    out = [0.0] * len(base)
    denom = max(1, len(base) - 1)
    for rank, i in enumerate(order):
        out[i] = rank / denom
    return out


def _drift(games, established_only):
    pool = [g for g in games if g["visits"] >= 25000] if established_only else games
    if not pool:
        return 1.0
    f = sum(sum(g["daily_visits"][:3]) for g in pool)
    l = sum(sum(g["daily_visits"][-3:]) for g in pool)
    return l / f if f else 0.0


# ---------------------------------------------------------------- prediction

def _tree_predict(node, x):
    while isinstance(node, tuple):
        feat, thr, left, right = node
        node = left if x[feat] <= thr else right
    return node


def _probabilities(feat_rows):
    probs = []
    for x in feat_rows:
        if GBM_TREES:
            f = GBM_BASE
            for t in GBM_TREES:
                f += GBM_LR * _tree_predict(t, x)
            pg = 1.0 / (1.0 + math.exp(-f)) if -700 < f < 700 else (0.0 if f <= -700 else 1.0)
        else:
            pg = None
        if LOG_W is not None:
            z = LOG_B + sum(w * ((xi - m) / s) for w, xi, m, s in zip(LOG_W, x, MU, SD))
            pl = 1.0 / (1.0 + math.exp(-z)) if -700 < z < 700 else (0.0 if z <= -700 else 1.0)
        else:
            pl = None
        if pg is not None and pl is not None:
            probs.append(0.7 * pg + 0.3 * pl)
        elif pg is not None:
            probs.append(pg)
        elif pl is not None:
            probs.append(pl)
        else:
            probs.append(0.0)
    return probs


# ---------------------------------------------------------------- list build

_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
_DENSUM = [0.0] + [sum(_W[:i]) for i in range(1, 11)]


def _bdist(dall):
    if dall < 1.28:
        return ((2, 0.4), (3, 0.35), (4, 0.25))
    if dall < 1.45:
        return ((4, 0.25), (5, 0.25), (6, 0.2), (7, 0.15), (8, 0.15))
    return ((10, 1.0),)


def _build_list(ids, ps, dall):
    bd = _bdist(dall)
    inv_den = []
    for k in range(11):
        s = 0.0
        for bcount, pb in bd:
            m = max(k, min(bcount, 10))
            s += pb / _DENSUM[m]
        inv_den.append(s)
    cum = 0.0
    best_k = 0
    best_v = -1.0
    for k in range(0, min(10, len(ps)) + 1):
        if k > 0:
            cum += ps[k - 1] * _W[k - 1]
        v = cum * inv_den[k]
        if v > best_v:
            best_v = v
            best_k = k
    return ids[:best_k]


def rank_snapshot(games):
    dall = _drift(games, False)
    dest = _drift(games, True)
    if dall < 1.09 and dest < 0.95:
        return []
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    base = [_base_features(g, dall, dest) for g in elig]
    p_last3 = _percentiles(base, 0)
    p_s7 = _percentiles(base, 1)
    p_favr = _percentiles(base, 6)
    p_sess = _percentiles(base, 7)
    p_fit = _percentiles(base, 17)
    feats = [b + [p_last3[i], p_s7[i], p_favr[i], p_sess[i], p_fit[i]]
             for i, b in enumerate(base)]
    probs = _probabilities(feats)
    order = sorted(range(len(elig)), key=lambda i: (-probs[i], elig[i]["id"]))
    ids = [elig[i]["id"] for i in order]
    ps = [probs[i] for i in order]
    return _build_list(ids, ps, dall)


def main():
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap["games"])
        out_name = fn[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
