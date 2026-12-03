#!/usr/bin/env python3
"""
Controlled-stream illustration of the recovery protocol (Section V-E).

Reproduces every number, table row and figure coordinate of Section V-E.
Requires numpy and scipy.  Run  python ve_simulation.py  (under one minute).
The feature correlation can be changed with  --rho  (for example  --rho 0.0 --no-extras).
The reported numbers were produced with Python 3.13, numpy 2.5 and scipy 1.18.

Fixed design
  Stream    24,000 observations, 6 features, normal data ~ N(0, Sigma) with
            Sigma_ij = rho^|i-j| (rho = 0.5).
  Changes   sudden mean shift of +2 in features 0-2 at t = 8,000; gradual
            change that multiplies the standard deviation of features 3-5 by
            1.8, mixed in linearly (probability (t-14,000)/2,000 of drawing
            from the new concept) between t = 14,000 and t = 16,000.
  Anomalies each observation is an anomaly with probability 3 %; two distinct
            random features are offset by +5 or -5 (random sign), in units of
            the standard deviation of the initial concept.
  Detector  Mahalanobis distance to the current mean and covariance, alarm above
            the 99.5 % quantile of chi^2 with 6 degrees of freedom.  All fits use
            all observations in their window, anomalies included, and no labels.
  Policies  static: initial fit on observations 0-1,999, never updated.
            scheduled: refit on the latest 2,000 observations every 2,000.
            continuous: exponentially weighted mean and covariance, lambda = 0.002,
            updated after each observation is scored.
            triggered: Page-Hinkley test (delta = 0.01, threshold 20) on the
            alarm indicator; after an alarm, refit on the next 1,000 observations
            and restart the test.
  Metric    m_t = F1 over the last W observations before t, every 100 observations.
  Protocol  pre-change level = mean of m_t over the 2,000 observations before the
            change; Delta, T_rec and sigma_post as in Eqs. (degradation),
            (recovery) and (stability) with H_d = 2,000, H_s = 1,000, eps = 0.08.
            For the sudden change the evaluation horizon ends at t = 14,000, for
            the gradual change at the end of the stream.
  Oracle    detector fitted on 2,000 independent observations of the concept,
            level = mean windowed F1 on 10,000 further observations of that concept.
  Seeds     streams use seeds 0 ... 29, oracle samples use seed 10,000 + 10*seed
            + concept.
"""
import argparse
import numpy as np
from scipy.stats import chi2

N, D = 24_000, 6
T_INIT = 2_000
T_SUDDEN, T_G0, T_G1 = 8_000, 14_000, 16_000
SHIFT, SCALE = 2.0, 1.8
ANOM_RATE, ANOM_OFFSET = 0.03, 5.0
THR = chi2.ppf(0.995, D)
LAMBDA = 0.002
SCHED_EVERY = 2_000
PH_DELTA, PH_H, COLLECT = 0.01, 20.0, 1_000
STEP = 100
H_D, H_S, PRE = 2_000, 1_000, 2_000
POLICIES = ['static', 'scheduled', 'continuous', 'triggered']


def sigma(rho):
    i = np.arange(D)
    return rho ** np.abs(i[:, None] - i[None, :])


def add_anomalies(rng, x):
    anom = rng.random(len(x)) < ANOM_RATE
    for i in np.flatnonzero(anom):
        f = rng.choice(D, 2, replace=False)
        x[i, f] += rng.choice([-1.0, 1.0], 2) * ANOM_OFFSET
    return anom


def make_stream(seed, chol):
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    z = rng.standard_normal((N, D)) @ chol.T
    mu = np.zeros((N, D))
    mu[t >= T_SUDDEN, :3] = SHIFT
    new = rng.random(N) < np.clip((t - T_G0) / (T_G1 - T_G0), 0, 1)
    sc = np.ones((N, D))
    sc[new, 3:] = SCALE
    x = mu + z * sc
    return x, add_anomalies(rng, x)


def fit(x):
    return x.mean(0), np.linalg.inv(np.cov(x.T))


def alarm(x, m, P):
    d = x - m
    return np.einsum('...i,ij,...j->...', d, P, d) > THR


def run_policy(x, policy):
    """Returns the alarm indicator, the number of updates and the Page-Hinkley trigger times."""
    m, P = fit(x[:T_INIT])
    alarms = np.zeros(N, dtype=bool)
    updates = 0
    if policy == 'continuous':
        C = np.linalg.inv(P)
    ph_n, ph_mean, ph_cum, ph_min, refit_at = 0, 0.0, 0.0, 0.0, None
    triggers = []
    for t in range(T_INIT, N):
        if policy == 'scheduled' and (t - T_INIT) % SCHED_EVERY == 0 and t > T_INIT:
            m, P = fit(x[t - SCHED_EVERY:t])
            updates += 1
        if policy == 'triggered' and t == refit_at:
            m, P = fit(x[t - COLLECT:t])
            updates += 1
            refit_at = None
            ph_n, ph_mean, ph_cum, ph_min = 0, 0.0, 0.0, 0.0
        a = alarm(x[t], m, P)
        alarms[t] = a
        if policy == 'continuous':
            d = x[t] - m
            m = m + LAMBDA * d
            C = (1 - LAMBDA) * C + LAMBDA * np.outer(d, d)
            P = np.linalg.inv(C)
            updates += 1
        elif policy == 'triggered' and refit_at is None:
            ph_n += 1
            ph_mean += (float(a) - ph_mean) / ph_n
            ph_cum += float(a) - ph_mean - PH_DELTA
            ph_min = min(ph_min, ph_cum)
            if ph_cum - ph_min > PH_H:
                refit_at = t + 1 + COLLECT
                triggers.append(t)
    return alarms, updates, triggers


def windowed_f1(alarms, anom, W, start):
    ts = np.arange(start + W, len(alarms) + 1, STEP)
    c = lambda v: np.concatenate([[0], np.cumsum(v)])
    tp, fp, fn = c(alarms & anom), c(alarms & ~anom), c(~alarms & anom)
    TP, FP, FN = tp[ts] - tp[ts - W], fp[ts] - fp[ts - W], fn[ts] - fn[ts - W]
    return ts, 2 * TP / np.maximum(2 * TP + FP + FN, 1)


def recovery(ts, f, td, end, eps, level=None):
    pre = f[(ts >= td - PRE) & (ts <= td)].mean() if level is None else level
    delta = pre - f[(ts >= td) & (ts <= td + H_D)].min()
    k = H_S // STEP
    trec = sigma_post = None
    for i in np.flatnonzero((ts >= td) & (ts + H_S <= end)):
        if (f[i:i + k + 1] >= pre - eps).all():
            trec = int(ts[i] - td)
            sigma_post = float(np.std(f[i:i + k + 1]))
            break
    return pre, delta, trec, sigma_post


def oracle_level(seed, concept, chol, W):
    rng = np.random.default_rng(10_000 + 10 * seed + concept)
    n = T_INIT + 10_000
    mu = np.zeros((n, D))
    sc = np.ones((n, D))
    if concept >= 1:
        mu[:, :3] = SHIFT
    if concept >= 2:
        sc[:, 3:] = SCALE
    x = mu + (rng.standard_normal((n, D)) @ chol.T) * sc
    anom = add_anomalies(rng, x)
    m, P = fit(x[:T_INIT])
    al = alarm(x, m, P)
    al[:T_INIT] = False
    return windowed_f1(al, anom, W, T_INIT)[1].mean()


def simulate(seeds, rho):
    chol = np.linalg.cholesky(sigma(rho))
    out = []
    for s in range(seeds):
        x, anom = make_stream(s, chol)
        runs = {p: run_policy(x, p) for p in POLICIES}
        out.append(dict(anom=anom, runs=runs, chol=chol, seed=s))
    return out


def evaluate(sim, W=1000, eps=0.08):
    res = {p: dict(upd=[], agg=[], s=[], g=[], go=[]) for p in POLICIES}
    orc = dict(pre=[], sudden=[], gradual=[])
    for r in sim:
        o = {c: oracle_level(r['seed'], c, r['chol'], W) for c in (0, 1, 2)}
        orc['pre'].append(o[0]); orc['sudden'].append(o[1]); orc['gradual'].append(o[2])
        for p in POLICIES:
            al, upd, _ = r['runs'][p]
            a, y = al[T_INIT:], r['anom'][T_INIT:]
            tp, fp, fn = (a & y).sum(), (a & ~y).sum(), (~a & y).sum()
            ts, f = windowed_f1(al, r['anom'], W, T_INIT)
            q = res[p]
            q['upd'].append(upd); q['agg'].append(2 * tp / (2 * tp + fp + fn))
            q['s'].append(recovery(ts, f, T_SUDDEN, T_G0, eps))
            if p != 'static':
                q['g'].append(recovery(ts, f, T_G0, N, eps))
                q['go'].append(recovery(ts, f, T_G0, N, eps, level=o[2]))
    return res, orc


def num(v, d=3):
    return f'{np.mean(v):.{d}f} $\\pm$ {np.std(v):.{d}f}'


def obs(v):
    return f'{int(round(v)):,}'.replace(',', '{,}')


def trec(vals):
    v = [t for t in vals if t is not None]
    if not v:
        return 'n.r. (0)'
    return f'{obs(np.mean(v))} $\\pm$ {obs(np.std(v))} ({len(v)})'


def report(res, orc, seeds):
    print('\n% Oracle levels (mean, sd over seeds)')
    for k, v in orc.items():
        print(f'%   {k}: {np.mean(v):.3f} ({np.std(v):.3f})')
    print('\n% Table tab:case rows')
    for p in POLICIES:
        q = res[p]
        row = [p, f'{np.mean(q["upd"]):,.0f}'.replace(',', '{,}'), num(q['agg']),
               num([d[1] for d in q['s']]), trec([d[2] for d in q['s']])]
        if p == 'static':
            row += ['--', '--', '--']
        else:
            row += [num([d[1] for d in q['g']]), trec([d[2] for d in q['g']]),
                    trec([d[2] for d in q['go']])]
        print(' & '.join(row) + r' \\')
    print('\n% sigma_post (sudden / gradual vs pre-change level), mean over recovered seeds')
    for p in POLICIES[1:]:
        s = [d[3] for d in res[p]['s'] if d[3] is not None]
        g = [d[3] for d in res[p]['g'] if d[3] is not None]
        print(f'%   {p}: sudden {np.mean(s):.3f} ({len(s)}), gradual {np.mean(g) if g else float("nan"):.3f} ({len(g)})')
    print('\n% pre-change levels (mean m_pre) sudden / gradual')
    for p in POLICIES:
        print(f'%   {p}: {np.mean([d[0] for d in res[p]["s"]]):.3f}',
              f'{np.mean([d[0] for d in res[p]["g"]]):.3f}' if p != 'static' else '')


def sensitivity(sim):
    print('\n% Table tab:case-sens  (sudden mean T_rec (n) for W; gradual seeds recovered for eps)')
    rows = {p: [] for p in POLICIES[1:]}
    for W in (500, 1000, 2000):
        res, _ = evaluate(sim, W=W)
        for p in POLICIES[1:]:
            v = [d[2] for d in res[p]['s'] if d[2] is not None]
            rows[p].append(f'{obs(np.mean(v))} ({len(v)})')
    for eps in (0.05, 0.08, 0.10):
        res, _ = evaluate(sim, W=1000, eps=eps)
        for p in POLICIES[1:]:
            rows[p].append(str(sum(d[2] is not None for d in res[p]['g'])))
    for p in POLICIES[1:]:
        print(p, ' & '.join(rows[p]) + r' \\')


def triggers(sim):
    tr = [r['runs']['triggered'][2] for r in sim]
    print('\n% Page-Hinkley triggers of the triggered policy')
    print('%   triggers per stream (set):', sorted({len(t) for t in tr}))
    if all(len(t) == 2 for t in tr):
        a = [t[0] - T_SUDDEN for t in tr]
        b = [t[1] - T_G0 for t in tr]
        print(f'%   first trigger {np.median(a):.0f} observations after the sudden change (min {min(a)}, max {max(a)})')
        print(f'%   second trigger {np.median(b):.0f} observations after the start of the gradual change (min {min(b)}, max {max(b)})')


def figure(sim, seed=0, W=1000):
    r = sim[seed]
    print(f'\n% Figure coordinates, seed {seed}, W = {W}, every 200 observations')
    for p in POLICIES:
        ts, f = windowed_f1(r['runs'][p][0], r['anom'], W, T_INIT)
        keep = (ts % 200) == 0
        print(p, ' '.join(f'({t},{v:.3f})' for t, v in zip(ts[keep], f[keep])))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=30)
    ap.add_argument('--rho', type=float, default=0.5)
    ap.add_argument('--no-extras', action='store_true', help='skip the sensitivity table and figure data')
    a = ap.parse_args()
    sim = simulate(a.seeds, a.rho)
    res, orc = evaluate(sim)
    report(res, orc, a.seeds)
    if not a.no_extras:
        triggers(sim)
        sensitivity(sim)
        figure(sim)