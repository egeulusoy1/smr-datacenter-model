# Can SMRs power California's data centers?

Modeling code for our ENERGY 276 poster (Ege Ulusoy, Benjamin Tang).

The model finds the cheapest way to power a 300 MW data center every hour of 2035,
comparing a system with no nuclear (solar + batteries + gas, today's law) against one
where small modular reactors (SMRs) are allowed.

## How to run

```
pip install pandas numpy matplotlib "pulp>=2.9,<3" highspy
python run_scenarios.py    # all cases + SMR cost sweep, about 15-20 min
python make_charts.py      # poster charts -> charts/
```

## Files

| File | What it does |
|---|---|
| `assumptions.py` | Every cost and performance number, with sources |
| `solar_profile.py` | Turns EIA-930 CAISO solar data into an hourly profile |
| `model.py` | The optimization model (PuLP + HiGHS) |
| `run_scenarios.py` | Runs every case and the SMR cost sweep, saves `results/` |
| `make_charts.py` | Makes the four poster charts |
| `ciso_hourly_raw.csv` | Hourly CAISO data pulled from EIA-930 |

## Results (2035, 300 MW flat load)

| Case | $/MWh |
|---|---|
| No SMR, 90% clean (annual) | 128 |
| SMR allowed, 90% clean (annual) | 99 |
| No SMR, 100% clean (every hour) | 288 |
| SMR allowed, 100% clean (every hour) | 108 |

Break-even SMR cost: about $165/MWh at 90% clean, about $320/MWh at 100% hourly clean.

## Phase 2: Market impact (grid supply)

What happens to CAISO wholesale prices if the data center buys from the grid
(Scenario A) instead of supplying itself on site (Scenarios B and C)?

### Statewide model (`market_impact.py`)

A merit-order model of CAISO: every CAISO gas generator (EIA-860), sorted by running
cost (EIA-923 heat rates and 2025 delivered gas prices, plus the $32/ton carbon price from
`assumptions.py`). For every hour of 2025 the price is the cost of the last gas unit needed
to cover what gas actually supplied (EIA-930). When solar is more than 50% of demand,
surplus solar sets the price (~$0). The data center's flat load is added and each hour is
re-cleared.

```
python build_market_inputs.py   # once; raw EIA files go in raw_data/ (links in the file)
python market_impact.py         # results/market_*.csv, charts/market_*.png (~10 sec)
```

Check against real prices (2025 day-ahead on-peak, by day): model $37 vs. actual $42 at
NP15, $35 vs. $29 at SP15; correlation 0.62 at both.

| | Today | +300 MW (our data center) | +12.7 GW (PG&E pipeline) |
|---|---|---|---|
| Avg. wholesale price ($/MWh) | 39.6 | 40.4 | 71.8 (excl. shortage hours) |
| Price change ($/MWh) | | +0.76 | +33.8 (excl. shortage hours) |
| Extra cost to other customers ($/yr) | | $171M | $6.9B (excl. shortage hours) |
| Hours gas runs out (price at $1,000 cap) | 0 | 0 | 616 (up to 9.0 GW short) |
| Extra CO2 from gas (Mt/yr) | | 0.8 | 49 |

### Network model (`wecc_market.py`), all 8,760 hours

Uses the WECC240 transmission network (`wecc/wecc240.m`, from our instructor) so prices can
differ by location, solving a DC optimal power flow for every hour of 2025. Transmission is
modeled the way the model's author describes for market studies (J. Price, CAISO, IEEE PES
2011 paper 2011GM0942; data notes in `raw_data/WECC240_Price_2011.xls`):

- **Path limits** set congestion: the 28 WECC interfaces in his data (Path 15, Path 26, COI,
  SCIT, Bay Area, ...), with SCIT at 10,800 MW in June-September as he specifies.
- **Line limits** only where his data gives a rating (183 branches). He notes the per-line
  limits "often do not apply" and advises using the path limits for market studies. The
  MATPOWER file's ratings (added later by NREL for dynamic studies) are kept in
  `wecc_data/branch_limits.csv` for reference but not used.
- **Hurdle rates** of $3/MWh on the 40 lines he flags between regions (to reflect the West's
  separate markets).
- **DC lines** at his fixed schedules (Pacific DC Intertie 2,774 MW and Intermountain
  1,864 MW delivered to Los Angeles).

Replaced with real data: generators (2025 EIA-860 fleet at the substation nearest each plant,
within its own utility; substation coordinates from OpenStreetMap), hourly demand and output
(EIA-930, CAISO plus LADWP, BANC/SMUD, IID, TID), gas costs (EIA-923). Added: Trans Bay Cable
(400 MW, not in WECC240).

```
python build_wecc_inputs.py   # once: places plants, builds limits and hourly inputs -> wecc_data/
python wecc_market.py         # ~5 min: 3 cases x 8,760 hours + size sweep -> results/wecc_*, charts/wecc_*
```

Check against real prices (2025 on-peak, by day): model $37 vs. actual $42 at NP15
(correlation 0.62), $35 vs. $29 at SP15 (0.64). No California customers go unserved in 2025.

| | Today | +300 MW at Metcalf | +12.7 GW across PG&E |
|---|---|---|---|
| Price change, other CA customers | | +$0.74/MWh | not meaningful (shortages) |
| Extra cost to other CA customers | | $172M/yr | |
| Data center energy delivered | | 100% | 96% (up to 5.0 GW short) |
| Hours the data center is fully served | | 8,760 of 8,760 | 3 of 8,760 |
| Hours Path 15 at its limit | 1,970 | 1,992 | 3,109 |
| Hours LADWP-CAISO at its limit | 69 | 89 | 5,859 |
| Extra CO2 (Mt/yr) | | 0.8 | 47 |

The statewide model gives +$0.76/MWh and $171M/yr for the 300 MW, so the two models agree.

How much the grid can deliver (`results/wecc_deliverability_sweep.csv`): at one substation
(Metcalf), up to 4 GW is fully served >99% of hours, 6 GW 73%, 9 GW never. Spread across
PG&E: 6 GW 89% of hours, 9 GW 38%, 12.7 GW almost never.

### Assumptions (checked Nov 29, 2026)

| Assumption | Value | Basis |
|---|---|---|
| Carbon price | $32/ton | `assumptions.py` (CARB Aug 2026 auction), same in all models |
| Gas price | monthly, $3.60-5.57/MMBtu | EIA-923 2025 delivered cost to CA plants |
| Heat rates | plant-level | EIA-923 2025 (default by type if missing/implausible) |
| CO2 per MMBtu gas | 0.05306 t | EPA emission factor |
| Gas availability | 90% | Our assumption (outages, maintenance) |
| Variable O&M | CC $3.49, CT $4.17 (AEO2025); steam $4.50, engines $6, fuel cells $3 | Last three are our assumption |
| Solar sets price above 50% of demand | calibrated | Fit to 2025 ICE prices |
| Shortage price (statewide) | $1,000/MWh | CAISO soft offer cap (FERC Order 831) |
| Price cap (network) | $2,000/MWh | CAISO hard cap; model uses $10,000 internally so existing customers are cut last and data center load ($1,000) first |
| Imports | 2025 hourly level, fixed | EIA-930; out-of-state supply at a flat $20/MWh (our assumption) |
| Transmission (network) | path limits, his line limits, hurdle rates, DC schedules | Model author's market-model data (Price 2011) |
| PG&E pipeline | 12.7 GW | PG&E Q2 2026 earnings (only 490 MW has signed agreements; PG&E expects 1.8 GW online by 2030) |
| Data center location | Metcalf 230 kV (San Jose) | Our assumption |

Limits: DC power flow (no losses or voltage limits); reduced 240-bus network whose path
limits the author tuned to reproduce congestion in his study period; outside California,
load follows California's hourly shape, and Four Corners (NM) load can't be served within
this dataset (left unserved; doesn't affect California results); in the 12.7 GW case the
paths can't carry 2025's import level in 209 hours; 2025 fleet, not 2035.
