"""Undervisited Radar: rank the Roblox games likeliest to break out.

Reads the one snapshot mounted in /input and writes {"ranked": [...]} to
/output/<same-id>.out.

Model: two logistic scorers over 57 features, blended in logit space,
plus a small set of hand-designed rule boosts. Both scorers were trained
on the 12 public practice snapshots (2,325 eligible games, 68 breakouts)
to estimate each eligible game's probability of reaching 100,000 visits
within 30 days: one by ordinary logistic regression, one by a pairwise
ranking loss that optimises the order within each snapshot. The first 30
features describe the game's recent trajectory (log-linear trend and fit
quality over the last 7 days and the full history), its current pace
versus the pace the 100k line requires, staying power (favorites share,
session length), age, and the snapshot's platform drift; five of them are
the game's percentile on key signals within its own snapshot. The other
27 are hinge pieces and interactions of those signals (pace and growth
split at the points where their meaning changes, growth discounted when
it is one spike, launch games scored on their engagement, the weakest of
the last three days against its own mean). The rule boosts are fifteen
threshold rules on those features, designed from the same exploration:
they reward sustained, well-fitting growth and proven launches, and
discount one-day spikes and thin evidence. A snapshot whose platform
drift is flat-to-down for both all games and established games is
treated as a no-breakout week and answered with an empty list. Otherwise
the list length (0-10) is chosen to maximize the expected contest score
under a breakout-count distribution for the week's kind (from its
drift), with the model probabilities tempered by a 0.55 power fitted on
the practice snapshots. Deterministic: no randomness, no clocks.
"""

import json
import math
import os

# ---------------------------------------------------------------- model data
# Feature standardization (shared by both scorers).
MU = [4.712228744,0.01465004979,0.3554874996,0.004067141153,0.0159856382,0.03747620958,0.5246721001,1.389870968,3.572774634,0.5477555832,0.8522580645,0.09853814179,0.03379717988,1.352263626,1.098380173,2.103781078,8.060290588,4.727005416,0.09548387097,4.727516067,0.1211017817,0.8678214958,0.513845103,0.32,0.2679569892,0.5,0.5,0.5,0.5,0.5,1.775515526,0.3282655511,4.689517827,0.02271091692,0.09121759862,0.006415934278,0.0009046088847,-0.004852660915,0.008919802068,-0.001829926766,0.01647997655,4.705404733,0.0216006835,0.3958642101,0.005366225643,-0.00129908449,0.6392041734,0.04720984863,0.04655371864,0.513845103,0.084899201,0.0006654469976,-0.002359244084,0.008590122808,0.003860949145,0.7593596836,3.500658584]
SD = [1.546112428,0.1407345457,0.3023769601,0.0968882446,0.1001753811,0.7869364739,0.2984697493,0.7748135707,1.581743116,0.3698692073,0.2876971381,0.1552012065,0.1265207569,0.3413410043,0.2297686757,1.228009909,1.31499021,1.558873602,0.2938821215,1.571008579,0.8628176687,0.8428996266,1.621060192,0.4664761516,0.4428950679,0.2901689996,0.2901689996,0.2901689996,0.2901689996,0.2901689996,0.4939750201,0.8878909986,1.506613098,0.125037098,0.1218006655,0.04688481703,0.01325921687,0.07860128549,0.03658742814,0.1034912086,0.06396463738,1.52267343,0.1114579719,0.7456045035,0.0537829715,0.08050330153,1.185368021,0.1720518462,0.1699599272,1.621060192,0.3942790443,0.05828781384,0.04169888021,0.06542062025,0.6043663459,0.2406081358,1.595657299]

# Logistic-regression scorer (probability trained).
W_LR = [0.09364560852,-0.1315861912,-0.1933520148,0.08962741377,0.4109393171,-0.01225335516,0.1156729984,0.02977525098,-0.0837499623,-0.1354041065,-0.1514153818,0.164464842,-0.04655012588,0.1574907066,0.2831954089,0.1099812449,0.0605265906,0.1849580197,-0.119360577,0.182834362,0.1351682283,-0.2188235131,-0.008256075977,-0.2303793012,-0.3235173441,0.09833638128,-0.3796929672,0.4774887343,0.4011839299,0.1503114616,-0.3026372471,0.320482243,0.124664086,-0.3441691007,0.2482451405,-0.1075162372,0.02485800734,0.1406243139,-0.06476019713,0.1176823529,-0.4799184835,0.2006943739,-0.154908762,0.2217411165,0.4664663242,-0.2037693103,0.1370501971,0.06694714867,0.1659424456,-0.008256075977,0.03399826153,-0.1633785574,-0.06591895034,0.7145210025,-0.3484626207,0.2965201689,0.2491464585]
B_LR = -4.9636271

# Pairwise ranking scorer (same features, ranking trained). Its logit is
# calibrated with a 4x slope and a -1 shift before blending.
W_RN = [0.1047759342,-0.3534665566,-0.7161683878,0.2177543705,0.6583040267,0.4859729579,-1.440630259,0.5493350063,-0.1836006554,-0.9232765222,-0.417027402,0.3161775021,0.1806207729,0.0,0.0,0.5055337263,-0.09588279406,0.2841714648,-1.540492504,1.090117209,-0.3084832476,-0.9298865601,0.631439943,-1.364313726,-0.3285037847,-0.1084262059,-0.7920837358,2.530735288,0.4016850396,-0.3554228124,0.2222140105,0.5755574227,0.1474719267,-0.4813592389,0.529368029,-0.07347361879,-0.9021235093,0.1748030286,0.2011099531,0.7774525282,-2.035569376,0.3271031439,-0.4942120362,0.8183135044,1.249680209,-0.5728172069,0.2965985788,0.1389188057,-1.046036783,0.631439943,0.5877846826,-0.4857414622,-0.1038029957,0.5232728751,-0.7528745946,0.9434066895,0.240529463]

# Hand-designed rule boosts on the blended logit: (feature, threshold,
# direction, delta) with direction 1 for >= and -1 for <=. Feature indices
# refer to the 57-vector built by _expand (see its comments).
RULES = [
    (35, 0.0, -1, -1.0),      # pace at most 0.5: the mid-pace hinge is empty
    (44, 0.0, 1, 1.5),        # real growth when the week is not one spike
    (5, 1.1272471791, 1, 1.0),      # last week at least tripled the first week
    (29, 0.9020214271, 1, 0.5),      # fitted level in the snapshot's top decile
    (28, 0.9020214271, 1, -0.5),     # but session length alone in the top decile
    (27, 0.9527272727, 1, -1.0),     # favorites share at the very top: often a fad
    (55, 0.9375, 1, -1.0),    # last 3 days too even: level likely padded
    (19, 7.1464569706, 1, -1.25),   # very high last day on its own is discounted
    (1, 0.2798900313, 1, 1.0),      # steep recent slope
]
# Conjunctive boosts: (feature, threshold, feature, threshold, delta),
# both comparisons are >=.
CONJ = [
    (1, 0.0547748793, 17, 6.7426613762, 1.0),    # growing and already at a real level
    (0, 6.6560404177, 55, 0.8995137763, 1.0),     # high recent level, evenly sustained
    (6, 0.9202008403, 7, 1.83, 1.0),       # loved and played long: staying power
    (17, 5.9348005982, 19, 5.9026333334, -1.0),  # high level but flat last day: fading
    (0, 6.6560404177, 1, 0.1618657121, -0.5),     # high level, slope all in the spike
]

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


def _min3r(g):
    """Weakest of the last 3 days against their mean (spike detector)."""
    last3v = g["daily_visits"][-3:]
    mean3 = sum(last3v) / 3.0
    return (min(last3v) / mean3) if mean3 > 0 else 0.0


def _expand(row, min3r):
    """The 57-vector: the 30 row features plus hinges and interactions."""
    ll3, s7s, eff, lg75 = row[0], row[1], row[3], row[5]
    favr, sess, lage = row[6], row[7], row[8]
    pace, spike, lfit = row[11], row[15], row[17]
    launch, llast, stay = row[18], row[19], row[21]
    old, allrec = row[23], row[24]
    p_favr, p_sess, p_fit = row[27], row[28], row[29]
    low_spike = 1.0 if spike < 2.5 else 0.0
    return row + [
        min(spike, 2.5), max(0.0, spike - 2.5),             # 30, 31 spike hinge
        min(ll3, 7.0), max(0.0, ll3 - 7.0),                 # 32, 33 level hinge
        min(pace, 0.5), max(0.0, min(pace, 1.0) - 0.5),
        max(0.0, pace - 1.0),                               # 34-36 pace hinges
        min(eff, 0.1), max(0.0, eff - 0.1),                 # 37, 38 growth hinge
        min(s7s, 0.15), max(0.0, s7s - 0.15),               # 39, 40 slope hinge
        min(lfit, 7.0), max(0.0, lfit - 7.0),               # 41, 42 fitted hinge
        max(0.0, 3.0 - lage),                               # 43 young game
        eff * low_spike, eff * (1.0 - low_spike),           # 44, 45 growth x spike
        ll3 * pace,                                         # 46 level x pace
        launch * p_favr, launch * p_sess,                   # 47, 48 launch engagement
        launch * ll3, launch * stay,                        # 49, 50 launch level/power
        old * eff, allrec * eff, p_fit * eff,               # 51-53 growth contexts
        lg75 * (1.0 if spike >= 3.0 else 0.0),              # 54 growth but spiky
        min3r, min3r * ll3,                                 # 55, 56 sustained level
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

def _sig(z):
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _probabilities(feat_rows):
    probs = []
    for x in feat_rows:
        z_lr = B_LR + sum(w * ((xi - m) / s) for w, xi, m, s in zip(W_LR, x, MU, SD))
        z_rn = sum(w * ((xi - m) / s) for w, xi, m, s in zip(W_RN, x, MU, SD))
        # The ranking logit's calibrated value is capped at +/-30, so one
        # extreme ranking score cannot swamp the blend.
        cal = max(-30.0, min(30.0, 4.0 * z_rn - 1.0))
        z = 0.6 * z_lr + 0.4 * cal
        for feat, thr, direction, delta in RULES:
            if (direction == 1 and x[feat] >= thr) or (direction == -1 and x[feat] <= thr):
                z += delta
        for f1, t1, f2, t2, delta in CONJ:
            if x[f1] >= t1 and x[f2] >= t2:
                z += delta
        probs.append(_sig(z))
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
    feats = [_expand(b + [p_last3[i], p_s7[i], p_favr[i], p_sess[i], p_fit[i]],
                     _min3r(elig[i]))
             for i, b in enumerate(base)]
    probs = _probabilities(feats)
    order = sorted(range(len(elig)), key=lambda i: (-probs[i], elig[i]["id"]))
    ids = [elig[i]["id"] for i in order]
    ps = [probs[i] ** 0.55 for i in order]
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
