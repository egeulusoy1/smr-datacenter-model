# wecc_market.py
# Phase 2, network version: hourly prices at every substation, for all 8,760 hours of 2025.
#
# market_impact.py treats California as one market with one price. Here we use the WECC240
# network (a reduced 240-bus model of the western grid, from our instructor) so that prices
# can differ by location when lines and transmission paths fill up.
#
# Every hour is a DC optimal power flow (a linear program solved with HiGHS):
#   minimize   cost of running gas plants + imports + penalties for unserved load
#   subject to power balance at every substation,
#              line limits and WECC path limits (Path 15, Path 26, COI, SCIT, ...) from the
#              model author's market-model data, with his hurdle rates on lines between regions
#
# Inputs (from build_wecc_inputs.py, which uses real data):
#   - California demand each hour (EIA-930: CAISO + LADWP + SMUD/BANC + IID + TID),
#     spread over substations the same way the WECC240 case spreads its load
#   - every 2025 California power plant (EIA-860) at the substation nearest its real
#     location; solar, wind, hydro, nuclear, geothermal and batteries follow their actual
#     2025 hourly output pattern (EIA-930), gas plants are dispatched by the model
#   - gas plant costs: EIA-923 heat rates, 2025 delivered gas prices, $32/ton carbon
#   - imports: California's net imports each hour as in 2025 (EIA-930), supplied by the
#     out-of-state generators in WECC240; the two DC lines into Los Angeles run at the
#     author's fixed schedules (Pacific DC Intertie 2,774 MW, Intermountain 1,864 MW delivered)
#
# Cases: Today, +300 MW at Metcalf (San Jose), +12.7 GW across PG&E substations
# Outputs: results/wecc_*.csv, charts/wecc_*.png
# Run:     python wecc_market.py   (about 10-15 minutes for 3 cases x 8,760 hours)

import os
import sys
import time

import highspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

import market_impact as M          # gas prices, carbon price, VOM, chart style
from wecc_case import load_case

os.makedirs("results", exist_ok=True)
os.makedirs("charts", exist_ok=True)

BASE_MVA = 100
AVAILABILITY = M.AVAILABILITY       # 90% of gas capacity available
SHED_COST = 10_000.0                # $/MWh: cutting existing customers (a typical "value of lost
                                    # load"; makes cutting customers the very last resort)
DC_UNSERVED_COST = 1000.0           # $/MWh: new data center load that can't be delivered
                                    # (cut before existing customers; CAISO's soft cap)
PRICE_CAP = 2000.0                  # $/MWh: CAISO hard energy bid cap (FERC Order 831); the
                                    # $10,000 penalty steers the model, but reported prices are capped
IMPORT_DEVIATION_COST = 500.0       # $/MWh penalty if paths can't carry 2025's import level
OUT_OF_STATE_COST = 20.0            # $/MWh for out-of-state supply (imports price-takers)
OTHER_CF = 0.6                      # biomass, landfill gas etc. run at a steady 60%
SOLAR_SETS_PRICE_SHARE = M.SOLAR_SETS_PRICE_SHARE   # same calibrated rule as market_impact.py:
# when CAISO solar is more than 50% of demand, solar is in surplus (being curtailed), gas
# stays at its actual 2025 level (must-run), and new load first soaks up the surplus solar
DATA_CENTER_BUS = 3303              # METCALF 230 kV, San Jose
# DC lines into Los Angeles at fixed schedules, as the model author does ("optimization of DC
# lines' schedules is not common in market simulation modeling"): a load at the sending end
# and a generator (negative load) at the receiving end, every hour.
DC_SEND = {4010: 3133.542, 2604: 2050.781}      # Celilo (Oregon), Intermountain (Utah)
DC_RECEIVE = {2619: 2773.83, 2600: 1863.906}    # Sylmar, Adelanto (Los Angeles)
DC_DELIVERED = sum(DC_RECEIVE.values())
UTAH_BUSES = {2604, 2634}         # Intermountain is in area 2 of the case but sits in Utah
SCIT_SUMMER_MW = 10_800           # author: SCIT limit is 10,800 MW in June and July-September
TRANS_BAY_CABLE = (3204, 3105, 400.0)        # 400 MW DC cable Pittsburg -> San Francisco (Potrero),
                                             # in service since 2010 but not in WECC240

# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------
bus, gen, branch = load_case()
bus = bus.reset_index(drop=True)
idx = {b: i for i, b in enumerate(bus.bus)}
n_bus = len(bus)
ref = idx[3933]

limits = pd.read_csv("wecc_data/branch_limits.csv")
branch = branch.reset_index(drop=True)
branch["limit_mw"] = limits.limit_mw.to_numpy()
branch["hurdle_rate"] = limits.hurdle_rate.to_numpy()
branch["y"] = BASE_MVA / branch.x
branch["circuit"] = limits.circuit.to_numpy()
branch["from_name"] = branch.fbus.map(bus.set_index("bus").name)
branch["to_name"] = branch.tbus.map(bus.set_index("bus").name)

is_ca = (bus.area == 2) & ~bus.bus.isin([2000, 2030]) & ~bus.bus.isin(UTAH_BUSES)
# the DC line ends are fixed schedules, not customer load
dc_fixed = np.zeros(len(bus))
for b_, mw in DC_SEND.items():
    dc_fixed[bus.index[bus.bus == b_][0]] = mw
for b_, mw in DC_RECEIVE.items():
    dc_fixed[bus.index[bus.bus == b_][0]] = -mw
bus.loc[bus.bus.isin(list(DC_SEND) + list(DC_RECEIVE)), "Pd"] = 0.0
bus["region"] = np.select(
    [bus.bus.between(3101, 3305), bus.bus.between(3000, 3999) | bus.bus.between(8000, 8999),
     bus.bus.between(2600, 2638), bus.bus.between(2000, 2599)],
    ["SF Bay Area", "Rest of N. California", "LADWP (Los Angeles)", "SCE / SDG&E"], "Outside California")
bus.loc[~is_ca, "region"] = "Outside California"

# California load shares: the WECC240 case's own split of load across substations
ca_load_base = bus.Pd.where(is_ca & (bus.Pd > 0), 0.0)
ca_share = (ca_load_base / ca_load_base.sum()).to_numpy()
outside_load = bus.Pd.where(~is_ca, 0.0).to_numpy()            # held at the case values

# ----------------------------------------------------------------------------
# Generators
# ----------------------------------------------------------------------------
ca_gens = pd.read_csv("wecc_data/ca_generators_2025.csv")
gas = ca_gens[ca_gens.fuel == "gas"].reset_index(drop=True)
gas["cap"] = gas.capacity_mw * AVAILABILITY
gas["vom"] = gas.type.map(M.VARIABLE_OM)

fixed_cap = ca_gens[ca_gens.fuel != "gas"].pivot_table(index="bus", columns="fuel", values="capacity_mw",
                                                         aggfunc="sum", fill_value=0)
fixed_cap = fixed_cap.reindex(bus.bus, fill_value=0)

out_gens = gen[(gen.status == 1) & (~gen.bus.map(dict(zip(bus.bus, is_ca))))].reset_index(drop=True)
out_gens = out_gens[out_gens.Pmax > 0.5].reset_index(drop=True)

hourly = pd.read_csv("wecc_data/hourly_2025.csv", parse_dates=["time"])
hourly["month"] = (hourly.time - pd.Timedelta(hours=1)).dt.month
PEAK_CA_DEMAND = hourly.ca_demand_mw.max()
_caiso = pd.read_csv("market_data/caiso_hourly_2025.csv")
_ca_solar_cap = ca_gens[ca_gens.fuel == "solar"].capacity_mw.sum()
_caiso_solar_cap = ca_gens[(ca_gens.fuel == "solar") & (ca_gens.balancing_area == "CISO")].capacity_mw.sum()
hourly["solar_surplus_mw"] = (np.maximum(_caiso.solar - SOLAR_SETS_PRICE_SHARE * _caiso.demand, 0)
                              * _ca_solar_cap / _caiso_solar_cap).to_numpy()
_cap_by_fuel = ca_gens[ca_gens.fuel != "gas"].groupby("fuel").capacity_mw.sum()


def fixed_base_total(row):
    """California-wide output of solar, wind, hydro, nuclear, geothermal, batteries, other."""
    c = _cap_by_fuel
    return (c.get("solar", 0) * row.cf_solar + c.get("wind", 0) * row.cf_wind + c.get("hydro", 0) * row.cf_hydro
            + c.get("nuclear", 0) * row.cf_nuclear + c.get("geothermal", 0) * row.cf_geothermal
            + c.get("battery", 0) * row.battery_per_mw + c.get("other", 0) * OTHER_CF)

# ----------------------------------------------------------------------------
# Build the LP once; each hour only changes bounds (and gas costs each month)
# ----------------------------------------------------------------------------
def build(extra_load):
    """extra_load: {bus number: MW} of new data center load (flat, every hour)."""
    cols = []          # (kind, bus index, cost, lower, upper)
    for i in range(n_bus):
        cols.append(("theta", i, 0.0, -np.inf if i != ref else 0.0, np.inf if i != ref else 0.0))
    gas_start = len(cols)
    for _, g in gas.iterrows():
        cols.append(("gas", idx[g.bus], 0.0, 0.0, g.cap))
    out_start = len(cols)
    for k, g in out_gens.iterrows():
        cols.append(("out", idx[g.bus], OUT_OF_STATE_COST + k * 1e-4, 0.0, g.Pmax))
    spill_start = len(cols)
    for i in range(n_bus):                 # spilling surplus solar/wind/hydro at CA buses
        cols.append(("spill", i, 0.0, 0.0, 0.0))
    shed_start = len(cols)
    for i in range(n_bus):                 # cutting existing customers
        cols.append(("shed", i, SHED_COST, 0.0, 0.0))
    dc_start = len(cols)
    dc_buses = [idx[b] for b, mw in extra_load.items() if mw > 0]
    for i in dc_buses:
        cols.append(("dc", i, DC_UNSERVED_COST, 0.0, 0.0))
    hvdc_start = len(cols)
    tbc = len(cols)
    cols.append(("tbc", -1, 0.0, 0.0, TRANS_BAY_CABLE[2]))
    imp_start = len(cols)
    cols.append(("imp_up", -1, IMPORT_DEVIATION_COST, 0.0, np.inf))
    cols.append(("imp_dn", -1, IMPORT_DEVIATION_COST, 0.0, np.inf))
    hurdle_start = len(cols)
    hurdled = branch[branch.hurdle_rate > 0]
    for _, br in hurdled.iterrows():        # flow = forward - backward, each charged the hurdle rate
        cols.append(("fwd", -1, br.hurdle_rate, 0.0, np.inf))
        cols.append(("bwd", -1, br.hurdle_rate, 0.0, np.inf))
    n_col = len(cols)
    floor_row = None

    rows, cidx, vals = [], [], []
    # balance rows 0..n_bus-1: injections - flows out = load - fixed
    for _, br in branch.iterrows():
        i, j, y = idx[br.fbus], idx[br.tbus], br.y
        for r, c, v in [(i, i, -y), (i, j, y), (j, j, -y), (j, i, y)]:
            rows.append(r); cidx.append(c); vals.append(v)
    for c in range(gas_start, hvdc_start):
        kind, i = cols[c][0], cols[c][1]
        rows.append(i); cidx.append(c); vals.append(-1.0 if kind == "spill" else 1.0)
    rows += [idx[TRANS_BAY_CABLE[0]], idx[TRANS_BAY_CABLE[1]]]; cidx += [tbc, tbc]; vals += [-1.0, 1.0]
    r = n_bus
    # import row: out-of-state supply + import slack - outside load = target net imports
    for c in range(out_start, spill_start):
        rows.append(r); cidx.append(c); vals.append(1.0)
    rows += [r, r]; cidx += [imp_start, imp_start + 1]; vals += [-1.0, 1.0]
    for i in np.where(~is_ca.to_numpy())[0]:
        rows.append(r); cidx.append(shed_start + i); vals.append(1.0)
    r += 1
    # line limits
    limited = branch[branch.limit_mw.notna()]
    line_rows = []
    for _, br in limited.iterrows():
        i, j, y = idx[br.fbus], idx[br.tbus], br.y
        rows += [r, r]; cidx += [i, j]; vals += [y, -y]
        line_rows.append((r, br.limit_mw))
        r += 1
    # transmission paths (interfaces)
    itf = pd.read_csv("wecc_data/interfaces.csv")
    key = {(a, b, c): k for k, (a, b, c) in enumerate(zip(branch.fbus, branch.tbus, branch.circuit))}
    itf_rows = []
    for name, d in itf.groupby("interface", sort=False):
        for _, l in d.iterrows():
            br = branch.loc[key[(int(l.fbus), int(l.tbus), int(l.circuit))]]
            i, j = idx[br.fbus], idx[br.tbus]
            rows += [r, r]; cidx += [i, j]; vals += [l.coefficient * br.y, -l.coefficient * br.y]
        lo = d.min_mw.iloc[0] if pd.notna(d.min_mw.iloc[0]) else -np.inf
        itf_rows.append((r, name, lo, d.max_mw.iloc[0]))
        r += 1
    # hurdle-rate lines: flow on the line = forward part - backward part
    hurdle_rows = []
    for k, (_, br) in enumerate(hurdled.iterrows()):
        i, j, y = idx[br.fbus], idx[br.tbus], br.y
        rows += [r, r, r, r]; cidx += [i, j, hurdle_start + 2 * k, hurdle_start + 2 * k + 1]
        vals += [y, -y, -1.0, 1.0]
        hurdle_rows.append(r)
        r += 1
    # must-run gas floor (only active in surplus-solar hours)
    floor_row = r
    for c in range(gas_start, out_start):
        rows.append(r); cidx.append(c); vals.append(1.0)
    r += 1
    n_row = r
    A = coo_matrix((vals, (rows, cidx)), shape=(n_row, n_col)).tocsc()

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n_col, n_row
    lp.col_cost_ = np.array([c[2] for c in cols])
    lp.col_lower_ = np.array([c[3] for c in cols])
    lp.col_upper_ = np.array([c[4] for c in cols])
    row_lo = np.zeros(n_row); row_hi = np.zeros(n_row)
    for rr, lim in line_rows:
        row_lo[rr], row_hi[rr] = -lim, lim
    for rr, _, lo, hi in itf_rows:
        row_lo[rr], row_hi[rr] = lo, hi
    row_lo[floor_row], row_hi[floor_row] = 0.0, np.inf
    lp.row_lower_, lp.row_upper_ = row_lo, row_hi
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    h.passModel(lp)
    return {"h": h, "gas_start": gas_start, "out_start": out_start, "spill_start": spill_start,
            "shed_start": shed_start, "dc_start": dc_start, "hvdc_start": hvdc_start, "dc_buses": dc_buses, "imp_start": imp_start,
            "n_col": n_col, "floor_row": floor_row, "scit_row": next(rr for rr, nm, _, _ in itf_rows if nm.startswith("Southern California Import")), "scit_base": next(hi for rr, nm, _, hi in itf_rows if nm.startswith("Southern California Import")), "line_rows": line_rows, "itf_rows": itf_rows, "extra": extra_load}


def run_year(extra_load, label):
    m = build(extra_load)
    h = m["h"]
    extra = np.zeros(n_bus)
    for b, mw in extra_load.items():
        extra[idx[b]] += mw
    caps = fixed_cap.to_numpy()
    fuels = list(fixed_cap.columns)
    col = {f: caps[:, fuels.index(f)] if f in fuels else np.zeros(n_bus) for f in
           ["solar", "wind", "hydro", "nuclear", "geothermal", "battery", "other"]}

    n_h = len(hourly)
    lmp = np.zeros((n_h, n_bus), dtype=np.float32)
    load_out = np.zeros((n_h, n_bus), dtype=np.float32)
    gas_mw = np.zeros(n_h); fuel_mmbtu = np.zeros(n_h); shed = np.zeros(n_h); dc_unserved = np.zeros(n_h)
    spill = np.zeros(n_h); imp_dev = np.zeros(n_h); shed_by_bus = np.zeros(n_bus); dc_by_bus = np.zeros(n_bus)
    line_binding = np.zeros(len(m["line_rows"])); itf_binding = np.zeros(len(m["itf_rows"]))
    current_month = None
    t0 = time.time()
    for t, row in enumerate(hourly.itertuples()):
        if row.month != current_month:
            current_month = row.month
            fuel_cost = M.gas_price[row.month] + M.CARBON_PRICE * M.CO2_PER_MMBTU
            costs = (gas.heat_rate / 1000 * fuel_cost + gas.vom).to_numpy() + np.arange(len(gas)) * 1e-6
            h.changeColsCost(len(gas), np.arange(m["gas_start"], m["gas_start"] + len(gas)), costs)
            scit = SCIT_SUMMER_MW if row.month in (6, 7, 8, 9) else m["scit_base"]
            h.changeRowsBounds(1, np.array([m["scit_row"]]), np.array([-np.inf]), np.array([scit]))

        fixed = (col["solar"] * row.cf_solar + col["wind"] * row.cf_wind + col["hydro"] * row.cf_hydro
                 + col["nuclear"] * row.cf_nuclear + col["geothermal"] * row.cf_geothermal
                 + col["battery"] * row.battery_per_mw + col["other"] * OTHER_CF)
        # surplus-solar hours: extra (curtailable) solar at solar substations, gas held at its
        # actual level, same rule as the statewide model
        if row.solar_surplus_mw > 0:
            fixed = fixed + col["solar"] / col["solar"].sum() * row.solar_surplus_mw
            gas_floor = max(row.ca_demand_mw - row.ca_net_imports_mw - fixed_base_total(row), 0)
        else:
            gas_floor = 0.0
        h.changeRowsBounds(1, np.array([m["floor_row"]]), np.array([gas_floor]), np.array([np.inf]))
        ca_load = ca_share * row.ca_demand_mw
        # out-of-state load follows the same daily/seasonal shape (the case is a summer peak)
        out_load = outside_load * row.ca_demand_mw / PEAK_CA_DEMAND
        load = ca_load + extra + out_load + dc_fixed
        rhs = load - fixed
        # out-of-state generation covers out-of-state load, the DC lines' sending ends, and the
        # AC part of California's imports (total imports minus what the DC lines deliver)
        rhs_import = row.ca_net_imports_mw - DC_DELIVERED + out_load.sum() + sum(DC_SEND.values())

        h.changeRowsBounds(n_bus, np.arange(n_bus), rhs, rhs)
        h.changeRowsBounds(1, np.array([n_bus]), np.array([rhs_import]), np.array([rhs_import]))
        surplus = np.maximum(fixed, 0)
        h.changeColsBounds(n_bus, np.arange(m["spill_start"], m["spill_start"] + n_bus), np.zeros(n_bus), surplus)
        base_load = ca_load + out_load
        h.changeColsBounds(n_bus, np.arange(m["shed_start"], m["shed_start"] + n_bus), np.zeros(n_bus),
                           np.maximum(base_load, 0))
        if m["dc_buses"]:
            k = len(m["dc_buses"])
            h.changeColsBounds(k, np.arange(m["dc_start"], m["dc_start"] + k), np.zeros(k),
                               extra[m["dc_buses"]])
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            h.clearSolver()                    # occasionally a warm start stalls; solve from scratch
            h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError(f"hour {t}: {h.modelStatusToString(h.getModelStatus())}")
        sol = h.getSolution()
        x = np.array(sol.col_value); dual = np.array(sol.row_dual)
        lmp[t] = np.minimum(dual[:n_bus], PRICE_CAP)   # market prices can't exceed CAISO's hard cap
        load_out[t] = load
        g = x[m["gas_start"]:m["out_start"]]
        gas_mw[t] = g.sum(); fuel_mmbtu[t] = (g * gas.heat_rate.to_numpy() / 1000).sum()
        spill[t] = x[m["spill_start"]:m["shed_start"]].sum()
        shed_now = x[m["shed_start"]:m["dc_start"]]
        shed[t] = shed_now[is_ca.to_numpy()].sum()
        shed_by_bus += shed_now
        dc_now = x[m["dc_start"]:m["hvdc_start"]]
        dc_unserved[t] = dc_now.sum()
        dc_by_bus[m["dc_buses"]] += dc_now
        imp_dev[t] = x[m["imp_start"]] + x[m["imp_start"] + 1]
        flows = np.array(sol.row_value)
        for k, (rr, lim) in enumerate(m["line_rows"]):
            if abs(flows[rr]) >= lim * 0.999:
                line_binding[k] += 1
        for k, (rr, _, lo, hi) in enumerate(m["itf_rows"]):
            if flows[rr] >= hi * 0.999 or (np.isfinite(lo) and flows[rr] <= lo * 0.999):
                itf_binding[k] += 1
        if t % 1000 == 0:
            print(f"  {label}: hour {t:>5} of {n_h}  ({time.time() - t0:.0f} s)", flush=True)
    return {"lmp": lmp, "load": load_out, "gas_mw": gas_mw, "fuel_mmbtu": fuel_mmbtu, "shed": shed,
            "dc_unserved": dc_unserved, "spill": spill, "shed_by_bus": shed_by_bus, "dc_by_bus": dc_by_bus, "imp_dev": imp_dev,
            "line_binding": line_binding, "itf_binding": itf_binding, "model": m}


# ----------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------
pge = bus[bus.bus.between(3101, 3926) & (bus.Pd > 0)].set_index("bus").Pd
CASES = {
    "Today": {},
    "+300 MW at Metcalf (San Jose)": {DATA_CENTER_BUS: 300.0},
    "+12.7 GW across PG&E": (pge / pge.sum() * 12_700).to_dict(),
}

if __name__ == "__main__":
    only_hours = int(sys.argv[1]) if len(sys.argv) > 1 else None     # for quick tests
    if only_hours:
        hourly = hourly.iloc[:only_hours]

    results = {name: run_year(extra, name) for name, extra in CASES.items()}
    base = results["Today"]
    ca = is_ca.to_numpy()
    existing_load = base["load"]                       # everyone else's load (no data center)

    summary = []
    for name, r in results.items():
        added = sum(CASES[name].values())
        row = {"case": name, "data_center_mw": added}
        for reg in ["SF Bay Area", "Rest of N. California", "SCE / SDG&E", "LADWP (Los Angeles)"]:
            sel = (bus.region == reg).to_numpy()
            row[f"avg_price | {reg}"] = (r["lmp"][:, sel] * existing_load[:, sel]).sum() / existing_load[:, sel].sum()
        row["avg_price | California"] = (r["lmp"][:, ca] * existing_load[:, ca]).sum() / existing_load[:, ca].sum()
        row["avg_price | Metcalf"] = r["lmp"][:, idx[DATA_CENTER_BUS]].mean()
        dp = r["lmp"][:, ca] - base["lmp"][:, ca]
        row["cost_to_other_CA_customers_musd"] = (dp * existing_load[:, ca]).sum() / 1e6
        # "normal" hours: nobody (customers or data center) goes unserved in either case, so
        # prices reflect generation costs and congestion rather than shortage penalties
        normal = (base["shed"] < 1) & (r["shed"] < 1) & (r["dc_unserved"] < 1)
        row["normal_hours"] = int(normal.sum())
        row["avg_price_change_normal_hours"] = ((dp[normal] * existing_load[normal][:, ca]).sum()
                                                / existing_load[normal][:, ca].sum()) if normal.any() else np.nan
        row["cost_to_other_CA_customers_normal_hours_musd"] = (dp[normal] * existing_load[normal][:, ca]).sum() / 1e6
        row["hours_with_customers_cut"] = int((r["shed"] > 1).sum())
        row["customer_load_cut_mwh"] = r["shed"].sum()
        row["data_center_served_pct"] = 100 * (1 - r["dc_unserved"].sum() / (added * len(hourly))) if added else np.nan
        row["hours_data_center_not_fully_served"] = int((r["dc_unserved"] > 1).sum())
        row["max_data_center_unserved_mw"] = r["dc_unserved"].max()
        row["extra_co2_million_tons"] = (r["fuel_mmbtu"] - base["fuel_mmbtu"]).sum() * M.CO2_PER_MMBTU / 1e6
        row["hours_imports_off_target"] = int((r["imp_dev"] > 1).sum())
        summary.append(row)
    summary = pd.DataFrame(summary).round(2)
    shed_where = pd.DataFrame({name: pd.Series(r["shed_by_bus"], index=bus.bus) for name, r in results.items()})
    shed_where.insert(0, "name", bus.set_index("bus").name)
    shed_where = shed_where[shed_where.iloc[:, 1:].sum(axis=1) > 0.5].round(1)
    shed_where.to_csv("results/wecc_customer_cuts_by_substation.csv")
    print("\nCustomer load cut (MWh/yr) by substation:\n", shed_where.to_string())
    summary.to_csv("results/wecc_summary.csv", index=False)

    # how often each line and path is at its limit
    m = base["model"]
    limited = branch[branch.limit_mw.notna()].reset_index(drop=True)
    lines = limited[["fbus", "tbus", "circuit", "from_name", "to_name", "limit_mw"]].copy()
    for name, r in results.items():
        lines[f"hours_at_limit | {name}"] = r["line_binding"].astype(int)
    lines = lines.sort_values("hours_at_limit | +12.7 GW across PG&E", ascending=False)
    lines.to_csv("results/wecc_line_congestion.csv", index=False)
    paths = pd.DataFrame({"path": [p[1] for p in m["itf_rows"]], "limit_mw": [p[3] for p in m["itf_rows"]]})
    for name, r in results.items():
        paths[f"hours_at_limit | {name}"] = r["itf_binding"].astype(int)
    paths = paths.sort_values("hours_at_limit | +12.7 GW across PG&E", ascending=False)
    paths.to_csv("results/wecc_path_congestion.csv", index=False)

    # hourly regional prices
    out = pd.DataFrame({"time": hourly.time})
    for name, r in results.items():
        for reg in ["SF Bay Area", "SCE / SDG&E"]:
            sel = (bus.region == reg).to_numpy()
            out[f"{reg} | {name}"] = ((r["lmp"][:, sel] * existing_load[:, sel]).sum(1)
                                      / existing_load[:, sel].sum(1)).round(2)
        out[f"Metcalf | {name}"] = r["lmp"][:, idx[DATA_CENTER_BUS]].round(2)
    out.to_csv("results/wecc_hourly_prices.csv", index=False)

    # check against real prices: NP15 ~ PG&E substations, SP15 ~ SCE/SDG&E substations
    ice = pd.read_csv("market_data/ice_prices_2025.csv", parse_dates=["date"])
    pk = pd.DataFrame({"date": (hourly.time - pd.Timedelta(hours=1)).dt.normalize(),
                       "he": (hourly.time.dt.hour - 1) % 24 + 1})
    np15 = ((bus.region == "SF Bay Area") | (bus.region == "Rest of N. California")).to_numpy()
    sp15 = (bus.region == "SCE / SDG&E").to_numpy()
    for hub, sel in [("NP15", np15), ("SP15", sp15)]:
        pk[hub] = (base["lmp"][:, sel] * existing_load[:, sel]).sum(1) / existing_load[:, sel].sum(1)
    on = pk[pk.he.between(7, 22) & (pk.date.dt.dayofweek < 6)].groupby("date")[["NP15", "SP15"]].mean()
    check = ice.merge(on.stack().rename("model").reset_index().rename(columns={"level_1": "hub"}),
                      on=["date", "hub"])
    validation = check.groupby("hub").apply(lambda d: pd.Series({
        "days": len(d), "actual_avg": d.price.mean(), "model_avg": d.model.mean(),
        "correlation": np.corrcoef(d.price, d.model)[0, 1]})).round(2)
    validation.to_csv("results/wecc_validation.csv")

    pd.set_option("display.width", 220)
    print("\n", summary.T.to_string())
    print("\nValidation (2025 on-peak, by day):\n", validation)
    print("\nPaths most often at their limit:\n", paths.head(8).to_string(index=False))
    print("\nLines most often at their limit:\n", lines.head(10).to_string(index=False))

    # where the 12.7 GW can't be delivered
    big = results["+12.7 GW across PG&E"]
    dc_where = pd.DataFrame({"name": bus.name, "region": bus.region,
                             "data_center_mw": [CASES["+12.7 GW across PG&E"].get(b, 0) for b in bus.bus],
                             "unserved_mwh": big["dc_by_bus"]})
    dc_where = dc_where[dc_where.data_center_mw > 0]
    dc_where["served_pct"] = 100 * (1 - dc_where.unserved_mwh / (dc_where.data_center_mw * len(hourly)))
    dc_where.sort_values("served_pct").round(1).to_csv("results/wecc_12gw_delivery_by_substation.csv", index=False)

    # ------------------------------------------------------------------------
    # Sweep: how much of a data center's energy can the grid deliver, by size?
    # ------------------------------------------------------------------------
    sweep = []
    for gw in [1, 2, 4, 6, 9, 12.7]:
        for where, extra in [("Spread across PG&E", (pge / pge.sum() * gw * 1000).to_dict()),
                             ("All at Metcalf (San Jose)", {DATA_CENTER_BUS: gw * 1000})]:
            r = run_year(extra, f"sweep {gw} GW {where}")
            sweep.append({"where": where, "size_gw": gw,
                          "energy_delivered_pct": 100 * (1 - r["dc_unserved"].sum() / (gw * 1000 * len(hourly))),
                          "hours_fully_served": int((r["dc_unserved"] < 1).sum()),
                          "max_shortfall_gw": r["dc_unserved"].max() / 1000})
    sweep.append({"where": "All at Metcalf (San Jose)", "size_gw": 0.3,
                  "energy_delivered_pct": summary.loc[1, "data_center_served_pct"],
                  "hours_fully_served": len(hourly) - int(summary.loc[1, "hours_data_center_not_fully_served"]),
                  "max_shortfall_gw": summary.loc[1, "max_data_center_unserved_mw"] / 1000})
    sweep = pd.DataFrame(sweep).sort_values(["where", "size_gw"]).round(2)
    sweep.to_csv("results/wecc_deliverability_sweep.csv", index=False)
    print("\nDeliverability by size:\n", sweep.to_string(index=False))

    # ------------------------------------------------------------------------
    # Charts
    # ------------------------------------------------------------------------
    COLORS = {"Today": "#9a9a9a", "+300 MW at Metcalf (San Jose)": "#257de0", "+12.7 GW across PG&E": "#f47230"}

    fig, ax = plt.subplots(figsize=(11, 6.5))
    for where, color in [("Spread across PG&E", "#f47230"), ("All at Metcalf (San Jose)", "#257de0")]:
        d = sweep[sweep["where"] == where]
        ax.plot(d.size_gw, d.hours_fully_served / len(hourly) * 100, color=color, lw=2.6, marker="o", ms=6,
                label=where)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 105)
    ax.set_xlabel("New data center load (GW, running 24/7)", color=M.GRAY_TEXT)
    ax.set_ylabel("Hours of 2025 the grid could serve all of it (%)", color=M.GRAY_TEXT)
    ax.grid(color=M.GRID)
    ax.legend(frameon=False, fontsize=13, loc="lower left")
    M.add_title(ax, "How much data center load California's grid can deliver")
    M.save(fig, "wecc_deliverability.png")

    ca_paths = ["Path 15", "Path 26", "Northwest Import (COI)", "LADWP to CAISO", "Bay Area", "San Francisco Area",
                "North Bay Area", "Southern California Import Transmission (SCIT)", "South of Lugo Corridor",
                "Fresno Area", "SDGE Area", "AZ+NV+LA Import", "Arizona to California", "S.Nevada to CAISO"]
    top = paths[paths.path.isin(ca_paths)].head(7).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    y = np.arange(len(top)); hgt = 0.26
    for k, (name, color) in enumerate(COLORS.items()):
        ax.barh(y + (1 - k) * hgt, top[f"hours_at_limit | {name}"], hgt, color=color, label=name)
    ax.set_yticks(y, [f"{p} ({lim:,.0f} MW)" for p, lim in zip(top.path, top.limit_mw)], fontsize=13)
    ax.set_xlabel("Hours in 2025 at the path's limit", color=M.GRAY_TEXT)
    ax.grid(axis="x", color=M.GRID)
    ax.legend(frameon=False, fontsize=12, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_title("California transmission paths that fill up", loc="left", fontsize=19, fontweight="bold",
                 color=M.DARK_TEXT, pad=44)
    M.save(fig, "wecc_path_congestion.png")
    print("Saved results/wecc_*.csv and charts/wecc_*.png")
