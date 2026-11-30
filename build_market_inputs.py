# build_market_inputs.py
# Phase 2 data prep: turns the raw EIA downloads into three small CSVs that
# market_impact.py reads. Only needs to be run once (takes a few minutes because
# the EIA files are large). The small CSVs are saved in market_data/.
#
# Raw files (download from EIA, put them in raw_data/):
#   eia8602025.zip                 EIA-860 2025: every generator, its size and technology
#                                  https://www.eia.gov/electricity/data/eia860/
#   f923_2025.zip                  EIA-923 2025: each plant's fuel burn, output and fuel cost
#                                  https://www.eia.gov/electricity/data/eia923/
#   CISO.xlsx                      EIA-930: CAISO hourly demand and generation by fuel
#                                  https://www.eia.gov/electricity/gridmonitor/
#   ice_electric-2025final.xlsx    ICE daily wholesale prices (NP15, SP15)
#                                  https://www.eia.gov/electricity/wholesale/
#
# Outputs (market_data/):
#   gas_units.csv          every CAISO gas generator: capacity, heat rate, CHP flag
#   gas_price_monthly.csv  average delivered gas price to California plants, by month
#   caiso_hourly_2025.csv  CAISO hourly demand and generation by fuel, 2025
#   ice_prices_2025.csv    NP15 / SP15 daily on-peak prices, 2025

import os
import zipfile

import numpy as np
import pandas as pd

RAW = "raw_data"
OUT = "market_data"
os.makedirs(OUT, exist_ok=True)


def read_from_zip(zip_path, name_contains, **kwargs):
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if name_contains in n)
        with z.open(name) as f:
            return pd.read_excel(f, **kwargs)


# Typical heat rates (Btu/kWh), used when a plant's EIA-923 numbers are missing or
# implausible. CC and CT match assumptions.py / AEO2025; the others are typical values.
DEFAULT_HEAT_RATE = {"CC": 7200, "CT": 10500, "ST": 11000, "IC": 9500, "FC": 7500}
# Range of believable heat rates by type; anything outside gets the default.
HEAT_RATE_RANGE = {"CC": (6000, 9500), "CT": (8000, 15000), "ST": (8500, 15000),
                   "IC": (7500, 13000), "FC": (6000, 10000)}


def unit_type(prime_mover):
    if prime_mover in ("CA", "CT", "CS") and prime_mover != "GT":
        return "CC"
    return {"GT": "CT", "ST": "ST", "IC": "IC", "FC": "FC"}.get(prime_mover, "CT")


# ---------------------------------------------------------------------------
# 1. Gas generators in CAISO (EIA-860)
# ---------------------------------------------------------------------------
gens = read_from_zip(f"{RAW}/eia8602025.zip", "3_1_Generator", sheet_name="Operable", header=1)
plants = read_from_zip(f"{RAW}/eia8602025.zip", "2___Plant", header=1)
gens = gens.merge(plants[["Plant Code", "Balancing Authority Code"]], on="Plant Code", how="left")

gas = gens[(gens["Balancing Authority Code"] == "CISO") & (gens["Energy Source 1"] == "NG")].copy()
gas["capacity_mw"] = pd.to_numeric(gas["Summer Capacity (MW)"], errors="coerce").fillna(
    pd.to_numeric(gas["Nameplate Capacity (MW)"], errors="coerce"))
gas["type"] = gas["Prime Mover"].map(unit_type)
gas["chp"] = gas["Associated with Combined Heat and Power System"].eq("Y")
gas = gas[gas["capacity_mw"] > 0]

# ---------------------------------------------------------------------------
# 2. Heat rates from EIA-923 (fuel burned for electricity / electricity made)
# ---------------------------------------------------------------------------
p1 = read_from_zip(f"{RAW}/f923_2025.zip", "Schedules_2_3_4_5", sheet_name="Page 1 Generation and Fuel Data", header=5)
p1.columns = [c.replace("\n", " ") for c in p1.columns]
p1 = p1[(p1["Reported Fuel Type Code"] == "NG")]
p1["type"] = p1["Reported Prime Mover"].map(unit_type)
fuel = p1.groupby(["Plant Id", "type"])[["Elec Fuel Consumption MMBtu", "Net Generation (Megawatthours)"]].sum()
# For combined cycles the steam part (CA) burns no fuel itself, so the plant-level
# total for all CC parts together gives the right heat rate.
fuel["heat_rate"] = fuel["Elec Fuel Consumption MMBtu"] / fuel["Net Generation (Megawatthours)"] * 1000
fuel = fuel["heat_rate"].replace([np.inf, -np.inf], np.nan).rename("heat_rate_923").reset_index()

gas = gas.merge(fuel, left_on=["Plant Code", "type"], right_on=["Plant Id", "type"], how="left")
low = gas["type"].map(lambda t: HEAT_RATE_RANGE[t][0])
high = gas["type"].map(lambda t: HEAT_RATE_RANGE[t][1])
ok = gas["heat_rate_923"].between(low, high)
gas["heat_rate"] = np.where(ok, gas["heat_rate_923"], gas["type"].map(DEFAULT_HEAT_RATE))
gas["heat_rate_source"] = np.where(ok, "EIA-923", "default")

gas_units = gas[["Plant Code", "Plant Name", "Generator ID", "Technology", "type", "chp",
                 "capacity_mw", "heat_rate", "heat_rate_source", "Operating Year"]]
gas_units.to_csv(f"{OUT}/gas_units.csv", index=False)
print(f"gas units: {len(gas_units)}, {gas_units.capacity_mw.sum():,.0f} MW, "
      f"{ok.mean():.0%} with EIA-923 heat rates")

# ---------------------------------------------------------------------------
# 3. Delivered gas price to California power plants, by month (EIA-923 page 5)
# ---------------------------------------------------------------------------
p5 = read_from_zip(f"{RAW}/f923_2025.zip", "Schedules_2_3_4_5", sheet_name="Page 5 Fuel Receipts and Costs", header=4)
p5.columns = [c.replace("\n", " ") for c in p5.columns]
p5 = p5[(p5["Plant State"] == "CA") & (p5["ENERGY_SOURCE"] == "NG")].copy()
p5["FUEL_COST"] = pd.to_numeric(p5["FUEL_COST"], errors="coerce")       # cents per MMBtu
p5["mmbtu"] = pd.to_numeric(p5["QUANTITY"], errors="coerce") * pd.to_numeric(p5["Average Heat Content"], errors="coerce")
p5 = p5.dropna(subset=["FUEL_COST", "mmbtu"])
monthly = p5.groupby("MONTH").apply(lambda m: np.average(m["FUEL_COST"], weights=m["mmbtu"]) / 100)
monthly.rename("gas_price_per_mmbtu").reset_index().rename(columns={"MONTH": "month"}).to_csv(
    f"{OUT}/gas_price_monthly.csv", index=False)
print("delivered gas price by month ($/MMBtu):", monthly.round(2).to_dict())

# ---------------------------------------------------------------------------
# 4. CAISO hourly data, 2025 (EIA-930)
# ---------------------------------------------------------------------------
hourly = pd.read_excel(f"{RAW}/CISO.xlsx", sheet_name="Published Hourly Data")
hourly["Local time"] = pd.to_datetime(hourly["Local time"])
hourly = hourly[hourly["Local time"].dt.year == 2025]
keep = {"Local time": "time", "Adjusted demand": "demand", "Adjusted total interchange": "interchange",
        "Adjusted NG Gen": "gas", "Adjusted NUC Gen": "nuclear", "Adjusted SUN Gen": "solar",
        "Adjusted WND Gen": "wind", "Adjusted WAT Gen": "hydro", "Adjusted GEO Gen": "geothermal",
        "Adjusted OIL Gen": "oil", "Adjusted COL Gen": "coal", "Adjusted OTH Gen": "other_incl_batteries"}
hourly = hourly[list(keep)].rename(columns=keep).sort_values("time")
hourly["net_imports"] = -hourly["interchange"]   # EIA: negative interchange = imports
hourly.drop(columns="interchange").to_csv(f"{OUT}/caiso_hourly_2025.csv", index=False)
print(f"CAISO hours: {len(hourly)}")

# ---------------------------------------------------------------------------
# 5. ICE daily on-peak prices, NP15 and SP15
# ---------------------------------------------------------------------------
ice = pd.read_excel(f"{RAW}/ice_electric-2025final.xlsx")
ice = ice[ice["Price hub"].str.contains("NP15|SP15")]
ice = ice.rename(columns={"Price hub": "hub", "Delivery start date": "date", "Wtd avg price $/MWh": "price"})
ice["hub"] = np.where(ice["hub"].str.contains("NP15"), "NP15", "SP15")
ice["date"] = pd.to_datetime(ice["date"], format="mixed").dt.date   # EIA mixes date formats
ice[["hub", "date", "price"]].to_csv(f"{OUT}/ice_prices_2025.csv", index=False)
print(f"ICE price days: {len(ice)}")
