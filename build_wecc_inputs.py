# build_wecc_inputs.py
# Data prep for the WECC240 network model (wecc_market.py). Run once.
#
# What it builds (saved in wecc_data/):
#   bus_coordinates.csv       real location of each California substation in WECC240
#   ca_generators_2025.csv    every 2025 California generator (EIA-860), placed at the
#                             WECC240 substation nearest to its real location
#   branch_limits.csv         line limits and hurdle rates from the model author's market data
#   interfaces.csv            WECC transmission path limits (Path 15, Path 26, COI, ...)
#   hourly_2025.csv           California hourly demand and output of each fuel, 2025
#
# Sources:
#   wecc/wecc240.m                  WECC240 network (MATPOWER file from our instructor)
#   raw_data/WECC240_Price_2011.xls Original WECC240 market-model data from its author,
#                                   J. Price (CAISO), IEEE PES GM 2011 paper 2011GM0942
#                                   (copy at github.com/romulus97/IM3_WECC): branch limits,
#                                   path ("interface") limits, hurdle rates, DC line schedules
#   Substation coordinates          OpenStreetMap (power=substation), queried Nov 2026;
#                                   a few from EIA-860 plant coordinates (noted in the file)
#   raw_data/eia8602025.zip         EIA-860 2025: generators, plant coordinates
#   raw_data/f923_2025.zip          EIA-923 2025: heat rates
#   market_data/caiso_hourly_2025.csv  EIA-930 CAISO hourly (from build_market_inputs.py)
#   wecc/non_caiso_ca_demand_profile.csv  EIA-930 demand of the other California balancing
#                                   areas (LADWP, BANC/SMUD, IID, TID), 2025, average by
#                                   month and hour (EIA API v2)

import os
import re
import zipfile

import numpy as np
import pandas as pd

from wecc_case import load_case

RAW, OUT = "raw_data", "wecc_data"
os.makedirs(OUT, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Where each WECC240 California substation really is
# ----------------------------------------------------------------------------
# (lat, lon, source). OSM = OpenStreetMap power=substation feature with that name.
OSM, EIA = "OpenStreetMap", "EIA-860 plant location"
SUBSTATIONS = {
    "IMPERIAL": (32.802, -115.538, OSM + " (El Centro Substation, IID)"),
    "MIGUEL": (32.679, -116.984, OSM), "MISSION": (32.786, -117.138, OSM + " (SDG&E 230 kV)"),
    "IMPRLVLY": (32.718, -115.716, OSM), "DEVERS": (33.938, -116.577, OSM),
    "LUGO": (34.366, -117.369, OSM), "MIRALOMA": (34.008, -117.564, OSM),
    "VALLEY": (33.740, -117.156, OSM + " (SCE Valley)"), "VINCENT": (34.486, -118.120, OSM),
    "SYLMAR S": (34.311, -118.485, OSM), "EAGLROCK": (34.151, -118.184, OSM),
    "LITEHIPE": (33.880, -118.175, OSM), "MESA CAL": (34.037, -118.112, OSM),
    "PARDEE": (34.440, -118.583, OSM), "SERRANO": (33.829, -117.790, OSM),
    "S.ONOFRE": (33.369, -117.555, EIA + " (San Onofre)"),
    "ADELANTO": (34.550, -117.436, OSM), "RINALDI": (34.281, -118.478, OSM),
    "STA E": (34.176, -118.360, OSM + " (LADWP Receiving Station E)"),
    "VICTORVL": (34.564, -117.320, OSM),
    "STA B1": (33.948, -118.255, OSM + " (LADWP Receiving Station B)"),
    "STA B2": (33.948, -118.255, OSM + " (LADWP Receiving Station B)"),
    "STA B": (33.948, -118.255, OSM + " (LADWP Receiving Station B)"),
    "CASTAIC": (34.587, -118.657, EIA), "GLENDAL": (34.156, -118.278, EIA + " (Grayson)"),
    "HAYNES": (33.765, -118.099, EIA), "OLIVE": (34.176, -118.315, EIA),
    "RIVER": (34.038, -118.230, OSM + " (River Switching Station)"),
    "STA F": (34.015, -118.204, OSM), "STA G": (34.110, -118.254, OSM),
    "STA J": (34.229, -118.543, OSM), "SYLMARLA": (34.311, -118.485, OSM),
    "EMBRCDRD": (37.788, -122.393, OSM), "MARTIN": (37.704, -122.409, OSM),
    "SANMATEO": (37.583, -122.319, OSM), "POTRERO": (37.755, -122.386, OSM),
    "C.COSTA": (37.999, -121.782, OSM), "MORAGA": (37.848, -122.161, OSM),
    "NEWARK": (37.501, -121.987, OSM), "PITSBURG": (38.037, -121.896, OSM),
    "SOBRANTE": (37.905, -122.208, OSM), "JEFFERSN": (37.457, -122.286, OSM),
    "METCALF": (37.226, -121.744, OSM), "MONTAVIS": (37.326, -122.075, OSM),
    "RAVENSWD": (37.493, -122.138, OSM), "HELMS PP": (37.029, -118.968, EIA),
    "MC CALL": (36.611, -119.640, OSM), "PANOCHE": (36.652, -120.582, OSM),
    "WILSON": (37.293, -120.408, OSM), "FULTON": (38.498, -122.761, OSM),
    "HUMBOLDT": (40.742, -124.210, EIA + " (Humboldt Bay)"),
    "DIABLO": (35.216, -120.847, OSM), "GATES": (36.141, -120.126, OSM),
    "MIDWAY": (35.403, -119.452, OSM), "MORROBAY": (35.374, -120.856, OSM),
    "LOSBANOS": (37.053, -121.021, OSM), "MOSSLAND": (36.807, -121.777, OSM),
    "TESLA": (37.712, -121.565, OSM), "VACA-DIX": (38.403, -121.920, OSM),
    "TABLE MT": (39.555, -121.645, OSM), "ROUND MT": (40.808, -121.936, OSM),
    "BELLOTA": (38.016, -121.014, OSM), "BRIGHTON": (38.548, -121.408, OSM),
    "COLGATE": (39.331, -121.192, EIA + " (Colgate powerhouse)"),
    "CORTINA": (39.121, -122.223, OSM), "COTWDPGE": (40.398, -122.264, OSM),
    "GLENN": (39.778, -122.143, OSM), "GOLDHILL": (38.658, -121.137, OSM),
    "IGNACIO": (38.077, -122.540, OSM), "LAKEVILE": (38.251, -122.581, OSM),
    "LOGAN CR": (39.540, -122.263, OSM), "PALERMO": (39.454, -121.518, OSM),
    "RIO OSO": (38.935, -121.467, OSM), "OLINDA": (40.383, -122.381, OSM + " (COTP Olinda)"),
    "TRACY": (37.798, -121.581, OSM + " (WAPA Tracy)"), "TRACYPMP": (37.798, -121.581, OSM + " (WAPA Tracy)"),
    "COTWDWAP": (40.398, -122.264, OSM + " (Cottonwood)"), "RNCHSECO": (38.344, -121.124, OSM),
}
# Not placed: GREGG (Fresno; not found in OSM), STA BLD, INTERMT (in Utah), MEXICO (Baja),
# and the 20 kV generator buses (we connect plants straight to the high-voltage substation).

bus, gen, branch = load_case()
ca_bus = bus[(bus.area == 2) & (bus.baseKV > 20) & (bus.bus != 2000)].copy()
ca_bus["lat"] = ca_bus.name.map(lambda n: SUBSTATIONS.get(n, (np.nan,) * 3)[0])
ca_bus["lon"] = ca_bus.name.map(lambda n: SUBSTATIONS.get(n, (np.nan,) * 3)[1])
ca_bus["source"] = ca_bus.name.map(lambda n: SUBSTATIONS.get(n, (None, None, "not located"))[2])
ca_bus[["bus", "name", "baseKV", "lat", "lon", "source"]].to_csv(f"{OUT}/bus_coordinates.csv", index=False)
# Large solar/storage in eastern Riverside County connects at SCE's Colorado River
# substation, which isn't in WECC240; it feeds the grid through Devers (Devers-Colorado
# River 500 kV line), so that location is added as a second point for the Devers bus.
extra_points = pd.DataFrame([{"bus": 2400, "name": "DEVERS", "baseKV": 500.0, "lat": 33.581, "lon": -114.817,
                              "source": OSM + " (Colorado River Substation, connects via Devers)"}])
located = pd.concat([ca_bus.dropna(subset=["lat"]), extra_points], ignore_index=True)
# where several voltage levels sit in one substation, plants connect at the lower one
# (230 kV), which is how most plants are actually connected
located = located.sort_values("baseKV").drop_duplicates(subset=["lat", "lon"], keep="first")
print(f"Located {ca_bus.lat.notna().sum()} of {len(ca_bus)} California buses")

# ----------------------------------------------------------------------------
# 2. Every 2025 California generator, placed at its nearest substation
# ----------------------------------------------------------------------------
def from_zip(path, contains, **kw):
    with zipfile.ZipFile(path) as z:
        with z.open(next(n for n in z.namelist() if contains in n)) as f:
            return pd.read_excel(f, **kw)


gens = from_zip(f"{RAW}/eia8602025.zip", "3_1_Generator", sheet_name="Operable", header=1)
plants = from_zip(f"{RAW}/eia8602025.zip", "2___Plant", header=1)
gens = gens.merge(plants[["Plant Code", "Latitude", "Longitude", "Balancing Authority Code"]],
                  on="Plant Code", how="left")
gens = gens[gens.State == "CA"].copy()
gens["capacity_mw"] = pd.to_numeric(gens["Summer Capacity (MW)"], errors="coerce").fillna(
    pd.to_numeric(gens["Nameplate Capacity (MW)"], errors="coerce"))
gens = gens[gens.capacity_mw > 0]
gens["Latitude"] = pd.to_numeric(gens.Latitude, errors="coerce")
gens["Longitude"] = pd.to_numeric(gens.Longitude, errors="coerce")
gens = gens.dropna(subset=["Latitude", "Longitude"])

FUEL_GROUP = {"NG": "gas", "SUN": "solar", "WND": "wind", "WAT": "hydro", "NUC": "nuclear",
              "GEO": "geothermal", "MWH": "battery"}
gens["fuel"] = gens["Energy Source 1"].map(FUEL_GROUP).fillna("other")
gens.loc[(gens.fuel == "hydro") & (gens["Prime Mover"] == "PS"), "fuel"] = "pumped_storage"


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


# Plants connect within their own utility's system, so each plant is matched only to
# substations of its balancing area (LADWP plants to LADWP substations, etc.)
def bus_area(b):
    if 2600 <= b <= 2621:
        return "LDWP"
    if b in (2100,):
        return "IID"
    if b in (8001, 8002, 8003, 8004, 8005):
        return "BANC"
    return "CISO"


located["ba"] = located.bus.map(bus_area)
gens["ba_group"] = gens["Balancing Authority Code"].map({"LDWP": "LDWP", "IID": "IID", "BANC": "BANC"}).fillna("CISO")
dist = haversine_km(gens.Latitude.to_numpy(float)[:, None], gens.Longitude.to_numpy(float)[:, None],
                    located.lat.to_numpy(float)[None, :], located.lon.to_numpy(float)[None, :])
dist = np.where(gens.ba_group.to_numpy()[:, None] == located.ba.to_numpy()[None, :], dist, np.inf)
nearest = dist.argmin(axis=1)
gens["bus"] = located.bus.to_numpy()[nearest]
gens["bus_name"] = located.name.to_numpy()[nearest]
gens["distance_km"] = dist.min(axis=1).round(1)

# heat rates for gas units (EIA-923, same method as build_market_inputs.py)
p1 = from_zip(f"{RAW}/f923_2025.zip", "Schedules_2_3_4_5", sheet_name="Page 1 Generation and Fuel Data", header=5)
p1.columns = [c.replace("\n", " ") for c in p1.columns]
p1 = p1[p1["Reported Fuel Type Code"] == "NG"]
cc_parts = {"CA", "CT", "CS"}
p1["type"] = np.where(p1["Reported Prime Mover"].isin(cc_parts), "CC",
                      p1["Reported Prime Mover"].map({"GT": "CT", "ST": "ST", "IC": "IC", "FC": "FC"}).fillna("CT"))
hr = p1.groupby(["Plant Id", "type"])[["Elec Fuel Consumption MMBtu", "Net Generation (Megawatthours)"]].sum()
hr = (hr.iloc[:, 0] / hr.iloc[:, 1] * 1000).replace([np.inf, -np.inf], np.nan).rename("hr923").reset_index()
gens["type"] = np.where(gens["Prime Mover"].isin(cc_parts), "CC",
                        gens["Prime Mover"].map({"GT": "CT", "ST": "ST", "IC": "IC", "FC": "FC"}).fillna("CT"))
gens = gens.merge(hr, left_on=["Plant Code", "type"], right_on=["Plant Id", "type"], how="left")
DEFAULT_HR = {"CC": 7200, "CT": 10500, "ST": 11000, "IC": 9500, "FC": 7500}
RANGE = {"CC": (6000, 9500), "CT": (8000, 15000), "ST": (8500, 15000), "IC": (7500, 13000), "FC": (6000, 10000)}
ok = [RANGE[t][0] <= h <= RANGE[t][1] if pd.notna(h) else False for t, h in zip(gens.type, gens.hr923)]
gens["heat_rate"] = np.where(ok, gens.hr923, gens.type.map(DEFAULT_HR))
gens.loc[gens.fuel != "gas", "heat_rate"] = np.nan

out = gens[["Plant Code", "Plant Name", "Generator ID", "Balancing Authority Code", "fuel", "type",
            "capacity_mw", "heat_rate", "Latitude", "Longitude", "bus", "bus_name", "distance_km"]]
out.columns = ["plant_id", "plant", "generator", "balancing_area", "fuel", "type", "capacity_mw",
               "heat_rate", "lat", "lon", "bus", "bus_name", "distance_km"]
out.to_csv(f"{OUT}/ca_generators_2025.csv", index=False)
print("California 2025 capacity placed (MW):", out.groupby("fuel").capacity_mw.sum().round(0).to_dict())
print(f"Median distance plant -> substation: {out.distance_km.median():.0f} km")

# ----------------------------------------------------------------------------
# 3. Line limits: the stricter of the MATPOWER file and the original model data
# ----------------------------------------------------------------------------
price = pd.ExcelFile(f"{RAW}/WECC240_Price_2011.xls")
pb = pd.read_excel(price, "Branches")
pb["fbus"] = pb["From Node"].str.extract(r"\{(\d+)\}").astype(int)
pb["tbus"] = pb["To Node"].str.extract(r"\{(\d+)\}").astype(int)
pb["circuit"] = pb["Branch Name"].str.extract(r"#\s*(\d+)").astype(int)
pb["price_limit"] = pb["Max Flow (MW)"].where(pb["Max Flow (MW)"] < 99999)
pb["hurdle_rate"] = pb["Hurdle Rate (Wheeling Charge) ($/MWh)"].fillna(0.0)

branch = branch.reset_index(drop=True)
branch["circuit"] = branch.groupby(["fbus", "tbus"]).cumcount() + 1
branch = branch.merge(pb[["fbus", "tbus", "circuit", "price_limit", "hurdle_rate", "Branch Name"]],
                      on=["fbus", "tbus", "circuit"], how="left")


# Following the model author's guidance (Price 2011 data notes): branch limits are used only
# where his market-model data gives one (99999 = no rating); congestion is otherwise set by
# the WECC path ("interface") limits below. The MATPOWER file's ratings (added later by NREL
# for dynamic studies) are kept in the file for reference but not used.
branch["limit_mw"] = branch.price_limit
branch["hurdle_rate"] = branch.hurdle_rate.fillna(0.0)
branch[["fbus", "tbus", "circuit", "Branch Name", "rateA", "rateB", "rateC", "price_limit", "limit_mw",
        "hurdle_rate"]].rename(columns={"Branch Name": "name"}).to_csv(f"{OUT}/branch_limits.csv", index=False)
print(f"Branches with a limit: {branch.limit_mw.notna().sum()} of {len(branch)}")

# ----------------------------------------------------------------------------
# 4. Path ("interface") limits from the original model data
# ----------------------------------------------------------------------------
itf = pd.read_excel(price, "Interfaces")
itf["Interface Name"] = itf["Interface Name"].ffill()
itf["Max Flow (MW)"] = itf.groupby("Interface Name")["Max Flow (MW)"].transform("first")
itf["Min Flow (MW)"] = itf.groupby("Interface Name")["Min Flow (MW)"].transform("first")
itf["line"] = itf["Branch Name"].str.extract(r"Line \(\s*(.*?)\s*\)")
name_to_branch = pb.set_index(pb["Branch Name"].str.replace(r"\s+", " ", regex=True).str.strip())
itf["key"] = itf.line.str.replace(r"\s+", " ", regex=True).str.strip()
itf = itf.merge(name_to_branch[["fbus", "tbus", "circuit"]], left_on="key", right_index=True, how="left")
missing = itf.fbus.isna().sum()
itf = itf.dropna(subset=["fbus"])
itf[["Interface Name", "Max Flow (MW)", "Min Flow (MW)", "fbus", "tbus", "circuit",
     "Direction (Flow Coefficient)"]].rename(columns={
        "Interface Name": "interface", "Max Flow (MW)": "max_mw", "Min Flow (MW)": "min_mw",
        "Direction (Flow Coefficient)": "coefficient"}).to_csv(f"{OUT}/interfaces.csv", index=False)
print(f"Interfaces: {itf['Interface Name'].nunique()} ({missing} line references not matched)")

# ----------------------------------------------------------------------------
# 5. Hourly California inputs, 2025
# ----------------------------------------------------------------------------
caiso = pd.read_csv("market_data/caiso_hourly_2025.csv", parse_dates=["time"])
non_caiso = pd.read_csv("wecc/non_caiso_ca_demand_profile.csv").set_index(["month", "hour"]).demand_mw
caiso["month"], caiso["hour"] = caiso.time.dt.month, caiso.time.dt.hour
caiso["ca_demand"] = caiso.demand + non_caiso.reindex(list(zip(caiso.month, caiso.hour))).to_numpy()

# CAISO capacity by fuel (EIA-860), to turn CAISO output into hourly capacity factors
in_caiso = out[out.balancing_area == "CISO"].groupby("fuel").capacity_mw.sum()
hourly = pd.DataFrame({"time": caiso.time, "ca_demand_mw": caiso.ca_demand})
for fuel, col in [("solar", "solar"), ("wind", "wind"), ("hydro", "hydro"), ("nuclear", "nuclear"),
                  ("geothermal", "geothermal")]:
    hourly[f"cf_{fuel}"] = (caiso[col].clip(lower=0) / in_caiso[fuel]).clip(upper=1).round(4)
# batteries: EIA-930 "other" in CAISO is mostly battery charge/discharge (+ = discharging)
hourly["battery_per_mw"] = (caiso.other_incl_batteries / in_caiso["battery"]).clip(-1, 1).round(4)
# imports: CAISO's net imports, scaled up with the rest of California's demand
hourly["ca_net_imports_mw"] = (caiso.net_imports * caiso.ca_demand / caiso.demand).round(1)
hourly = hourly.interpolate(limit_direction="both")       # fills the few missing EIA-930 hours
for col in ["cf_geothermal", "cf_nuclear"]:                # EIA-930 drops geothermal for most of 2025
    hourly[col] = hourly[col].fillna(hourly[col].median())
hourly.to_csv(f"{OUT}/hourly_2025.csv", index=False)
print(f"Hourly rows: {len(hourly)}, CA peak demand {hourly.ca_demand_mw.max():,.0f} MW")
