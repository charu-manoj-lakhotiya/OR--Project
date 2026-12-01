"""
Budget allocation across healthcare projects under funding uncertainty.

Two operations-research techniques on the SAME portfolio problem:
  A) Two-stage stochastic MILP with recourse (+ optional CVaR risk term)
  B) Robust MILP with Bertsimas-Sim "budget of uncertainty" on quarterly funding

Decision (here-and-now): which projects to fund and in which quarter each starts.
Uncertainty: the amount of money actually released each quarter.
"""
import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

# ----------------------------------------------------------------------------
# 1. Data  (cost in INR crore, benefit in thousand QALYs, duration in quarters)
# ----------------------------------------------------------------------------
PROJECTS = [
    # name,                               cost, dur, benefit, rural, mandatory
    ("Emergency & trauma centre upgrade",   80, 4, 480, 0, 1),
    ("Childhood vaccination drive",         40, 4, 420, 1, 1),
    ("Rural primary health centres",       110, 6, 640, 1, 0),
    ("Maternal & newborn outreach",         55, 4, 380, 1, 0),
    ("TB screening & treatment",            45, 4, 330, 1, 0),
    ("Dialysis network expansion",          95, 5, 370, 0, 0),
    ("Cancer screening programme",          70, 4, 300, 0, 0),
    ("Telemedicine hubs",                   35, 3, 210, 1, 0),
    ("Mental health services",              50, 4, 240, 0, 0),
    ("Electronic health records",           60, 5, 180, 0, 0),
    ("Nurse & community-worker training",   30, 4, 250, 1, 0),
    ("Diabetes & hypertension clinics",     65, 5, 360, 0, 0),
    ("Ambulance fleet renewal",             75, 3, 280, 0, 0),
    ("Clean-water / clinic linkage",        40, 4, 260, 1, 0),
]
J = len(PROJECTS)
NAME = [p[0] for p in PROJECTS]
COST = np.array([p[1] for p in PROJECTS], float)
DUR = np.array([p[2] for p in PROJECTS], int)
BEN = np.array([p[3] for p in PROJECTS], float)
RURAL = np.array([p[4] for p in PROJECTS], int)
MAND = np.array([p[5] for p in PROJECTS], int)

T = 8                      # quarters (2 fiscal years)
FBAR = np.full(T, 55.0)    # nominal quarterly funding release (INR crore)
GAMMA_DISC = 0.97          # benefit discount per quarter of delayed start
RURAL_SHARE = 0.30         # equity: >=30% of committed spend to rural projects
PI = 6.0                   # penalty (kQALY) per INR-crore of outstanding deficit per quarter (~ forgone benefit per crore + sunk-cost waste)
DMAX = 0.30                # robust model: max cut to any quarter = 30% of nominal


# ----------------------------------------------------------------------------
# 2. Funding scenarios (correlated, skewed to the downside)
# ----------------------------------------------------------------------------
def gen_scenarios(n, seed):
    rng = np.random.default_rng(seed)
    common = rng.standard_normal((n, 1))          # fiscal-stress factor
    idio = rng.standard_normal((n, T))
    q = np.clip(0.07 + 0.10 * common + 0.07 * idio, -0.05, 0.50)  # shortfall fraction
    return FBAR[None, :] * (1 - q)                # (n, T) funding actually released


# ----------------------------------------------------------------------------
# 3. Tiny MILP builder on top of scipy.optimize.milp (HiGHS)
# ----------------------------------------------------------------------------
class Model:
    def __init__(self):
        self.lb, self.ub, self.integ, self.c = [], [], [], []
        self.rows, self.cols, self.vals = [], [], []
        self.clo, self.chi = [], []

    def var(self, lb=0.0, ub=np.inf, integer=False, obj=0.0):
        self.lb.append(lb); self.ub.append(ub)
        self.integ.append(1 if integer else 0); self.c.append(obj)
        return len(self.lb) - 1

    def con(self, coefs, lo=-np.inf, hi=np.inf):
        r = len(self.clo)
        for k, v in coefs.items():
            if v != 0:
                self.rows.append(r); self.cols.append(k); self.vals.append(v)
        self.clo.append(lo); self.chi.append(hi)

    def solve(self, time_limit=120, gap=1e-4):
        n, m = len(self.lb), len(self.clo)
        A = coo_matrix((self.vals, (self.rows, self.cols)), shape=(m, n)).tocsr()
        res = milp(c=np.array(self.c), integrality=np.array(self.integ),
                   bounds=Bounds(self.lb, self.ub),
                   constraints=LinearConstraint(A, self.clo, self.chi),
                   options={"time_limit": time_limit, "mip_rel_gap": gap})
        return res


def add_portfolio(m):
    """Shared first-stage structure: start-time binaries, equity, mandatory projects.
    Returns x[j][t] variable ids, and per-quarter spend expressions."""
    x = {}
    for j in range(J):
        for t in range(0, T - DUR[j] + 1):                    # must finish inside horizon
            x[j, t] = m.var(0, 1, True, obj=-BEN[j] * GAMMA_DISC ** t)  # minimise -benefit
        starts = {x[j, t]: 1 for t in range(0, T - DUR[j] + 1)}
        m.con(starts, lo=1 if MAND[j] else -np.inf, hi=1)     # start at most once
    # equity: rural spend >= 30% of total committed spend
    eq = {}
    for (j, t), v in x.items():
        eq[v] = COST[j] * (RURAL[j] - RURAL_SHARE)
    m.con(eq, lo=0)
    # spend rate per quarter
    spend = [dict() for _ in range(T)]
    for (j, t0), v in x.items():
        for tau in range(t0, t0 + DUR[j]):
            spend[tau][v] = spend[tau].get(v, 0) + COST[j] / DUR[j]
    cum = []
    for t in range(T):
        d = {}
        for tau in range(t + 1):
            for v, a in spend[tau].items():
                d[v] = d.get(v, 0) + a
        cum.append(d)
    return x, cum


def extract(res, x):
    sel = {}
    for (j, t), v in x.items():
        if res.x[v] > 0.5:
            sel[j] = t
    return sel


# ----------------------------------------------------------------------------
# 4. Technique A: two-stage stochastic programme with recourse (+CVaR)
# ----------------------------------------------------------------------------
def solve_stochastic(F, beta=0.0, alpha=0.9, pi=PI, time_limit=120):
    """
    Stage 1: portfolio + start quarters x.
    Stage 2 (per scenario s): outstanding deficit g[t,s] >= cumSpend_t - cumFunding_ts,
    financed by bridge loans / service disruption at cost pi per crore-quarter.
    max  sum b x  - pi * [ (1-beta) E[D] + beta * CVaR_alpha(D) ],  D_s = sum_t g[t,s]
    """
    S = F.shape[0]
    p = 1.0 / S
    m = Model()
    x, cum = add_portfolio(m)
    cumF = np.cumsum(F, axis=1)
    gs = {}
    for s in range(S):
        for t in range(T):
            gs[t, s] = m.var(0, np.inf, False, obj=pi * (1 - beta) * p)
            c = dict(cum[t]); c[gs[t, s]] = -1
            m.con(c, hi=cumF[s, t])
    if beta > 0:
        eta = m.var(-np.inf, np.inf, False, obj=pi * beta)
        for s in range(S):
            u = m.var(0, np.inf, False, obj=pi * beta * p / (1 - alpha))
            c = {gs[t, s]: 1 for t in range(T)}
            c[eta] = -1; c[u] = -1
            m.con(c, hi=0)
    res = m.solve(time_limit)
    return extract(res, x), res


# ----------------------------------------------------------------------------
# 5. Technique B: robust optimisation, budget of uncertainty (Bertsimas-Sim)
# ----------------------------------------------------------------------------
def solve_robust(Gamma, dmax=DMAX, time_limit=120):
    """
    Funding in quarter tau is F_tau = Fbar_tau - d_tau * z_tau, 0<=z<=1, sum z <= Gamma.
    Require cumulative spend <= cumulative funding for every quarter, for ALL z.
    Dualising the inner max gives (for each t):
        cumSpend_t + Gamma*lam_t + sum_{tau<=t} mu_{t,tau} <= sum_{tau<=t} Fbar_tau
        lam_t + mu_{t,tau} >= d_tau,  lam, mu >= 0
    Gamma = 0 is the nominal (deterministic) plan.
    """
    d = dmax * FBAR
    m = Model()
    x, cum = add_portfolio(m)
    cumFbar = np.cumsum(FBAR)
    for t in range(T):
        lam = m.var(0, np.inf)
        mus = [m.var(0, np.inf) for _ in range(t + 1)]
        c = dict(cum[t]); c[lam] = Gamma
        for mu in mus:
            c[mu] = 1
        m.con(c, hi=cumFbar[t])
        for tau in range(t + 1):
            m.con({lam: 1, mus[tau]: 1}, lo=d[tau])
    res = m.solve(time_limit)
    return extract(res, x), res


# ----------------------------------------------------------------------------
# 6. Out-of-sample evaluation of any plan
# ----------------------------------------------------------------------------
def plan_profile(sel):
    spend = np.zeros(T)
    for j, t0 in sel.items():
        spend[t0:t0 + DUR[j]] += COST[j] / DUR[j]
    return spend


def evaluate(sel, Ftest, pi=PI):
    benefit = sum(BEN[j] * GAMMA_DISC ** t for j, t in sel.items())
    cs = np.cumsum(plan_profile(sel))
    gap = np.maximum(cs[None, :] - np.cumsum(Ftest, axis=1), 0)   # (n,T)
    D = gap.sum(axis=1)
    net = benefit - pi * D
    k = max(1, int(0.1 * len(net)))
    return dict(
        planned_benefit=benefit,
        committed_cost=float(sum(COST[j] for j in sel)),
        n_projects=len(sel),
        mean_net=float(net.mean()),
        cvar10_net=float(np.sort(net)[:k].mean()),      # mean of worst 10% outcomes
        p_deficit=float((D > 1e-9).mean()),
        mean_deficit=float(D.mean()),
    )
