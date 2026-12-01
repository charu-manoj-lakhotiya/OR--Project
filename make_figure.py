import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from healthcare_budget_or import NAME, COST, DUR, T

R = json.load(open("results.json")); rows = [r for r in R["rows"] if r["pi"] == 6.0]
BLUE, ORANGE, GREY, INK = "#0072B2", "#D55E00", "#8a8f98", "#222"
fig, ax = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.25]})
fig.patch.set_facecolor("white")

# --- Panel 1: risk / reward frontier (out-of-sample, 5,000 unseen scenarios)
a = ax[0]
for fam, col, mk in [("robust", BLUE, "o"), ("stochastic", ORANGE, "s")]:
    rr = sorted([r for r in rows if r["family"] == fam], key=lambda r: r["p_deficit"])
    a.plot([r["p_deficit"] for r in rr], [r["cvar10_net"] for r in rr], "-", color=col, lw=2, alpha=.6)
    a.scatter([r["p_deficit"] for r in rr], [r["cvar10_net"] for r in rr], s=90, color=col, marker=mk,
              edgecolor="white", linewidth=2, zorder=3,
              label="Robust (budget of uncertainty Γ)" if fam == "robust" else "Two-stage stochastic (CVaR weight β)")
    for r in rr:
        t = r["label"].replace("Robust ", "").replace("Stochastic ", "").replace("Nominal (G=0)", "Γ=0 nominal").replace("G=", "Γ=").replace("beta=", "β=")
        a.annotate(t, (r["p_deficit"], r["cvar10_net"]), textcoords="offset points",
                   xytext=(8, -12 if fam == "robust" else 8), fontsize=9, color=INK)
a.set_xlabel("Probability a funding deficit occurs (out-of-sample)")
a.set_ylabel("Net benefit in the worst 10% of scenarios (kQALY)")
a.set_title("Protection vs. downside outcome (penalty π = 6)", loc="left", fontsize=12, color=INK)
a.legend(frameon=False, loc="lower left"); a.grid(alpha=.25)
for s in ("top", "right"): a.spines[s].set_visible(False)

# --- Panel 2: schedules of two comparable-risk plans
g = ax[1]
P = R["plans"]
pick = [("Stochastic β=0.5", "Stochastic beta=0.5|pi=6.0", ORANGE), ("Robust Γ=3", "Robust G=3|pi=6.0", BLUE)]
names = sorted(set(k for _, key, _ in pick for k in P[key]), key=lambda n: NAME.index(n))
y = {n: i for i, n in enumerate(names)}
for k, (lab, key, col) in enumerate(pick):
    for n, q in P[key].items():
        j = NAME.index(n)
        g.barh(y[n] + (-0.2 if k == 0 else 0.2), DUR[j], left=q - 1, height=0.36, color=col, alpha=.9,
               edgecolor="white", linewidth=1.5, label=lab if n == list(P[key])[0] else None)
g.set_yticks(range(len(names))); g.set_yticklabels(names, fontsize=9); g.invert_yaxis()
g.set_xticks(np.arange(0, T + 1)); g.set_xlim(0, T); g.set_xlabel("Quarter (0 = start of fiscal horizon)")
g.set_title("Project selection & start quarters", loc="left", fontsize=12, color=INK)
g.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2); g.grid(axis="x", alpha=.25)
for s in ("top", "right"): g.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("healthcare_budget_results.png", dpi=160)
