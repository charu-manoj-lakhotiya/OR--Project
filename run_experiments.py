import json, time
import numpy as np
from healthcare_budget_or import *

Ftrain = gen_scenarios(200, seed=1)
Ftest = gen_scenarios(5000, seed=999)       # unseen scenarios
plans, rows = {}, []

def record(label, sel, secs, family, pi=PI):
    ev = evaluate(sel, Ftest, pi)
    ev.update(label=label, family=family, pi=pi, secs=round(secs, 1))
    rows.append(ev); plans[f"{label}|pi={pi}"] = {NAME[j]: int(t) + 1 for j, t in sel.items()}
    print(f"{label:22s} pi={pi:<4} ben={ev['planned_benefit']:7.1f} cost={ev['committed_cost']:4.0f} "
          f"net={ev['mean_net']:7.1f} cvar10={ev['cvar10_net']:7.1f} "
          f"P(def)={ev['p_deficit']:.2f} E[def]={ev['mean_deficit']:6.1f}")

for pi in [3.0, 6.0, 10.0]:
    print(f"\n=== penalty pi = {pi} ===")
    for G in [0, 1, 2, 3, 4]:
        t0 = time.time(); sel, _ = solve_robust(G)
        record("Nominal (G=0)" if G == 0 else f"Robust G={G}", sel, time.time()-t0, "robust", pi)
    for beta in [0.0, 0.5, 1.0]:
        t0 = time.time(); sel, _ = solve_stochastic(Ftrain, beta=beta, pi=pi)
        record(f"Stochastic beta={beta}", sel, time.time()-t0, "stochastic", pi)

json.dump(dict(rows=rows, plans=plans), open("results.json", "w"), indent=1)
