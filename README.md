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
