# model.py
# The optimization model: what's the cheapest way to power a 300 MW data center
# every hour of the year?
#
# The model decides two things at once:
#   1. how much to BUILD: MW of solar, battery MW and MWh, MW of SMR, MW of gas
#   2. how to RUN it in each of the 8,760 hours
#
# and it has to follow these rules:
#   - load is met every single hour
#   - the battery can't give back more than it stored (we track its charge hour by hour)
#   - the SMR runs at most 93% of the year
#   - the clean energy target is met (90% over the year, or 100% in every hour)
#   - reliability: if one SMR module trips offline, there's still enough backup
#
# It's a linear program, written with PuLP and solved with the HiGHS solver.

import pulp

import assumptions as A


def solve_case(solar_cf, clean_target="90% annual", smr_allowed=True, smr_cost=None):
    """
    solar_cf:      list of hourly solar capacity factors (0 to 1), one per hour
    clean_target:  "90% annual" or "100% hourly"
    smr_allowed:   False = today's moratorium, True = moratorium lifted
    smr_cost:      all-in SMR cost in $/MWh (defaults to the AEO2025 reference)
    """
    if smr_cost is None:
        smr_cost = A.smr_reference_cost()
    cost = A.yearly_costs(smr_cost)

    hours = range(len(solar_cf))
    load = A.LOAD_MW
    gas_allowed = clean_target != "100% hourly"

    model = pulp.LpProblem("data_center_power", pulp.LpMinimize)

    # ------------------------------------------------------------------
    # What to build (one number each)
    # ------------------------------------------------------------------
    solar_mw = pulp.LpVariable("solar_mw", lowBound=0)
    battery_mw = pulp.LpVariable("battery_mw", lowBound=0)
    battery_mwh = pulp.LpVariable("battery_mwh", lowBound=0)
    smr_mw = pulp.LpVariable("smr_mw", lowBound=0, upBound=None if smr_allowed else 0)
    ct_mw = pulp.LpVariable("gas_peaker_mw", lowBound=0, upBound=None if gas_allowed else 0)
    cc_mw = pulp.LpVariable("gas_combined_cycle_mw", lowBound=0, upBound=None if gas_allowed else 0)

    # ------------------------------------------------------------------
    # How to run it (one number per hour)
    # ------------------------------------------------------------------
    solar_used = pulp.LpVariable.dicts("solar_used", hours, lowBound=0)
    charge = pulp.LpVariable.dicts("charge", hours, lowBound=0)
    discharge = pulp.LpVariable.dicts("discharge", hours, lowBound=0)
    stored = pulp.LpVariable.dicts("stored", hours, lowBound=0)
    smr_gen = pulp.LpVariable.dicts("smr_gen", hours, lowBound=0)
    ct_gen = pulp.LpVariable.dicts("ct_gen", hours, lowBound=0)
    cc_gen = pulp.LpVariable.dicts("cc_gen", hours, lowBound=0)

    # ------------------------------------------------------------------
    # Objective: total cost per year
    # ------------------------------------------------------------------
    build_cost = (
        cost["solar_per_mw"] * solar_mw
        + cost["battery_per_mw"] * battery_mw
        + cost["battery_per_mwh"] * battery_mwh
        + cost["smr_per_mw"] * smr_mw
        + cost["ct_per_mw"] * ct_mw
        + cost["cc_per_mw"] * cc_mw
    )
    running_cost = pulp.lpSum(
        cost["smr_running"] * smr_gen[h]
        + cost["ct_running"] * ct_gen[h]
        + cost["cc_running"] * cc_gen[h]
        # a penny per MWh of charging stops the model from charging and
        # discharging in the same hour (which would be pointless)
        + 0.01 * charge[h]
        for h in hours
    )
    model += build_cost + running_cost

    # ------------------------------------------------------------------
    # Hourly rules
    # ------------------------------------------------------------------
    # one-way efficiency, so that charging then discharging loses 15% total
    efficiency = A.BATTERY_ROUND_TRIP_EFFICIENCY ** 0.5
    last_hour = len(solar_cf) - 1

    for h in hours:
        # meet the load exactly
        model += (solar_used[h] + discharge[h] - charge[h]
                  + smr_gen[h] + ct_gen[h] + cc_gen[h] == load)

        # can't use more solar than the sun provides (the rest is curtailed)
        model += solar_used[h] <= solar_cf[h] * solar_mw

        # battery bookkeeping: what's stored now = what was stored last hour
        # + what we charged - what we discharged. Hour 0 links to the last hour of
        # the year so the battery doesn't start the year full for free.
        previous = last_hour if h == 0 else h - 1
        model += stored[h] == stored[previous] + efficiency * charge[h] - (1 / efficiency) * discharge[h]

        # stay inside the sizes we built
        model += charge[h] <= battery_mw
        model += discharge[h] <= battery_mw
        model += stored[h] <= battery_mwh
        model += smr_gen[h] <= smr_mw
        model += ct_gen[h] <= ct_mw
        model += cc_gen[h] <= cc_mw

    # ------------------------------------------------------------------
    # Yearly rules
    # ------------------------------------------------------------------
    total_load = load * len(solar_cf)

    # SMR runs at most 93% of the year (time off for refueling and maintenance)
    model += pulp.lpSum(smr_gen[h] for h in hours) <= A.SMR_MAX_CAPACITY_FACTOR * len(solar_cf) * smr_mw

    # 90% clean: gas can make at most 10% of the year's electricity
    # (in the 100% hourly case gas capacity is already fixed at zero above)
    if clean_target == "90% annual":
        model += pulp.lpSum(ct_gen[h] + cc_gen[h] for h in hours) <= 0.10 * total_load

    # Reliability ("N-1"): with one SMR module offline, backup must still cover the load.
    # A battery only counts up to what it can deliver for 4 hours, which is how
    # CAISO counts batteries toward resource adequacy.
    battery_firm_mw = pulp.LpVariable("battery_firm_mw", lowBound=0)
    model += battery_firm_mw <= battery_mw
    model += battery_firm_mw <= 0.25 * battery_mwh

    lost_module = A.SMR_MODULE_MW if smr_allowed else 0
    model += smr_mw - lost_module + battery_firm_mw + ct_mw + cc_mw >= load

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------
    model.solve(pulp.HiGHS(msg=False))
    if pulp.LpStatus[model.status] != "Optimal":
        raise RuntimeError(f"model didn't solve: {pulp.LpStatus[model.status]}")

    return summarize(locals(), cost, hours, total_load)


def summarize(v, cost, hours, total_load):
    """Pull the numbers we care about out of the solved model."""
    def value(x):
        return x.value() or 0.0

    def hourly(var):
        return [value(var[h]) for h in hours]

    result = {
        "solar_mw": value(v["solar_mw"]),
        "battery_mw": value(v["battery_mw"]),
        "battery_mwh": value(v["battery_mwh"]),
        "smr_mw": value(v["smr_mw"]),
        "gas_mw": value(v["ct_mw"]) + value(v["cc_mw"]),
        "smr_cost": v["smr_cost"],
    }

    charge, discharge = hourly(v["charge"]), hourly(v["discharge"])
    ct, cc = hourly(v["ct_gen"]), hourly(v["cc_gen"])
    result["hourly"] = {
        "solar": hourly(v["solar_used"]),
        "battery": [d - c for d, c in zip(discharge, charge)],   # negative = charging
        "smr": hourly(v["smr_gen"]),
        "gas": [a + b for a, b in zip(ct, cc)],
    }

    # cost of each resource, in $ per MWh the data center uses
    gas_cost = (value(v["ct_mw"]) * cost["ct_per_mw"] + value(v["cc_mw"]) * cost["cc_per_mw"]
                + sum(ct) * cost["ct_running"] + sum(cc) * cost["cc_running"])
    result["cost_breakdown"] = {
        "SMR": (result["smr_mw"] * cost["smr_per_mw"] + sum(result["hourly"]["smr"]) * cost["smr_running"]) / total_load,
        "Gas": gas_cost / total_load,
        "Battery": (result["battery_mw"] * cost["battery_per_mw"]
                    + result["battery_mwh"] * cost["battery_per_mwh"]) / total_load,
        "Solar": result["solar_mw"] * cost["solar_per_mw"] / total_load,
    }
    result["cost_per_mwh"] = sum(result["cost_breakdown"].values())

    result["gas_share"] = sum(result["hourly"]["gas"]) / total_load
    fuel_mmbtu = (sum(ct) * A.CT_HEAT_RATE + sum(cc) * A.CC_HEAT_RATE) / 1000
    result["co2_tons"] = fuel_mmbtu * A.TONS_CO2_PER_MMBTU
    return result
