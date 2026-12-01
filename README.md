[README.md](https://github.com/user-attachments/files/35664216/README.md)[Uploading# FundWise OR: Healthcare Budget Allocation Under Funding Uncertainty

Operations Research project. Problem statement:

> Design and develop any two operations research techniques to allocate budgets across healthcare projects under funding uncertainty.

We choose which healthcare projects to fund, and in which quarter each one starts, when the money actually released each quarter is uncertain. Two techniques are applied to the **same** portfolio and compared on the **same** unseen funding scenarios.

| # | Technique | Idea |
|---|-----------|------|
| 1 | **Two-stage stochastic MILP with CVaR** | Stage 1 picks projects and start quarters. Stage 2 charges a penalty for any deficit in each scenario. The objective mixes expected deficit and CVaR (worst 10%) with a weight `beta`. |
| 2 | **Robust MILP, budget of uncertainty** (Bertsimas and Sim) | Quarterly funding can fall by up to 30%, in at most `Gamma` quarters at full strength. The plan must stay within budget for every such case (solved through its LP-dual robust counterpart). |

## Problem data

* 14 healthcare projects, total cost INR 850 crore, against INR 440 crore of nominal funding (8 quarters x INR 55 crore).
* Each project has a cost, duration, benefit (thousand QALYs), a rural flag and a mandatory flag. Two projects are mandatory.
* At least 30% of committed spend must go to rural projects.
* Benefit is discounted 3% per quarter of delayed start.
* The project data is **synthetic and illustrative**, not real hospital data. Edit `PROJECTS` in `healthcare_budget_or.py` to use your own.

## Formulation

**Technique 1 (stochastic).** `x[j,t] = 1` if project `j` starts in quarter `t`.

```
max  sum_j,t  b_j * gamma^t * x[j,t]  -  pi * [ (1-beta) * E[D] + beta * CVaR_alpha(D) ]
s.t. cumSpend_t(x) - g[t,s] <= cumFunding[t,s]        for every scenario s, quarter t
     D_s = sum_t g[t,s],  g >= 0
     sum_t x[j,t] <= 1 (= 1 if mandatory),  rural share >= 30%
```

**Technique 2 (robust).** Funding is `F_t = Fbar_t - d_t * z_t`, with `0 <= z_t <= 1` and `sum z_t <= Gamma`. For each quarter `t`:

```
cumSpend_t(x) + Gamma*lambda_t + sum_{tau<=t} mu[t,tau] <= sum_{tau<=t} Fbar_tau
lambda_t + mu[t,tau] >= d_tau,   lambda, mu >= 0
```

`Gamma = 0` is the nominal (deterministic) plan.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
python run_experiments.py      # solves all models, writes results.json
python make_figure.py          # writes healthcare_budget_results.png
```

Everything is seeded, so results are reproducible. Models are solved with SciPy's `milp` (HiGHS), so no commercial solver is needed.

## Files

| File | Purpose |
|------|---------|
| `healthcare_budget_or.py` | Data, scenario generator, both models, evaluation |
| `run_experiments.py` | Runs nominal, robust (Gamma 1-4) and stochastic (beta 0, 0.5, 1) at penalty pi = 3, 6, 10 |
| `make_figure.py` | Comparison figure |
| `results.json` | Metrics and selected plans for every run |

## Results (penalty pi = 6, 5,000 unseen scenarios)

| Plan | Committed (INR cr) | Planned benefit | P(deficit) | Mean net | Worst-10% net |
|------|-------------------:|----------------:|-----------:|---------:|--------------:|
| Nominal (Gamma=0) | 435 | 2,825 | 79% | 2,049 | 300 |
| Robust Gamma=1 | 420 | 2,647 | 60% | 2,184 | 709 |
| Robust Gamma=2 | 400 | 2,616 | 44% | 2,355 | 1,175 |
| Robust Gamma=3 | 390 | 2,528 | 33% | 2,391 | 1,565 |
| Robust Gamma=4 | 360 | 2,364 | 14% | 2,323 | 1,973 |
| Stochastic beta=0 | 435 | 2,736 | 74% | 2,449 | 1,628 |
| Stochastic beta=0.5 | 390 | 2,463 | 33% | 2,388 | 1,962 |
| Stochastic beta=1 | 355 | 2,282 | 12% | 2,263 | 2,092 |

Net = planned benefit - pi x expected deficit (units: thousand QALYs).

* The nominal plan runs into a funding deficit in 79% of scenarios.
* At equal deficit risk (33%), stochastic beta=0.5 has a worst-10% outcome about 25% better than robust Gamma=3.
* Stochastic beta=0 has the highest mean net value at pi = 3, 6 and 10.

![Results](healthcare_budget_results.png)

## Limitations

* Synthetic data and scenarios.
* The stochastic model is trained on scenarios from the same generator used for testing, while the robust model uses only the cut bound and Gamma. This favours the stochastic model.
* The deficit penalty `pi` is an assumption. If it is too low (e.g. 1.5), the stochastic model over-commits.
* Recourse is a simple deficit penalty, not full re-planning.
 README.md…]()
