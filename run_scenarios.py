# run_scenarios.py
# Runs every case on the poster and saves the results.
#
#   Scenario B: solar + batteries + gas, no nuclear (today's law)
#   Scenario C: SMRs allowed (moratorium lifted), plus solar, batteries, gas
#
# Each one under two clean energy targets:
#   "90% annual"  -> SB 1020's 2035 target, counted over the whole year
#   "100% hourly" -> true 24/7 clean power, every hour
#
# Then we sweep the SMR cost to find the break-even: the most an SMR can cost
# and still make the data center's power cheaper.
#
# Takes about 15-20 minutes. Results go to results/.

import os
import pickle

import pandas as pd

import assumptions as A
from model import solve_case
from solar_profile import load_solar_profile

os.makedirs("results", exist_ok=True)

solar_cf, timestamps = load_solar_profile()
solar_cf = list(solar_cf)
targets = ["90% annual", "100% hourly"]

# ---------------- main cases at the reference SMR cost ----------------
main_cases = {}
for target in targets:
    for scenario, smr_allowed in [("B", False), ("C", True)]:
        result = solve_case(solar_cf, target, smr_allowed=smr_allowed)
        main_cases[(scenario, target)] = result
        print(f"Scenario {scenario}, {target}: ${result['cost_per_mwh']:.1f}/MWh")

# ---------------- SMR cost sweep ----------------
# more points near where each break-even turned out to be
sweep_costs = {
    "90% annual": [60, 80, 100, 120, 140, 150, 155, 160, 165, 170, 180, 200, 250, 300],
    "100% hourly": [60, 80, 100, 140, 180, 220, 260, 280, 300, 310, 320, 340, 360],
}

sweep_rows = []
for target in targets:
    no_smr_cost = main_cases[("B", target)]["cost_per_mwh"]
    for smr_cost in sweep_costs[target]:
        result = solve_case(solar_cf, target, smr_allowed=True, smr_cost=smr_cost)
        sweep_rows.append({
            "clean_target": target,
            "smr_cost": smr_cost,
            "cost_smr_allowed": result["cost_per_mwh"],
            "cost_no_smr": no_smr_cost,
            "smr_mw_built": result["smr_mw"],
        })
        print(f"  sweep {target}, SMR ${smr_cost}: ${result['cost_per_mwh']:.1f}/MWh, "
              f"{result['smr_mw']:.0f} MW SMR")

# ---------------- save ----------------
summary = []
for (scenario, target), r in main_cases.items():
    summary.append({
        "scenario": scenario,
        "clean_target": target,
        "cost_per_mwh": round(r["cost_per_mwh"], 1),
        "solar_mw": round(r["solar_mw"]),
        "battery_mw": round(r["battery_mw"]),
        "battery_mwh": round(r["battery_mwh"]),
        "smr_mw": round(r["smr_mw"]),
        "gas_mw": round(r["gas_mw"]),
        "gas_share": round(r["gas_share"], 3),
        "co2_tons_per_year": round(r["co2_tons"]),
    })

pd.DataFrame(summary).to_csv("results/main_results.csv", index=False)
pd.DataFrame(sweep_rows).to_csv("results/smr_cost_sweep.csv", index=False)
with open("results/hourly_results.pkl", "wb") as f:
    pickle.dump({"main_cases": main_cases, "timestamps": timestamps}, f)

print(f"\nReference SMR cost used: ${A.smr_reference_cost():.0f}/MWh")
print("Saved to results/")
