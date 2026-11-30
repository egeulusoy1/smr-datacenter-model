# solar_profile.py
# Builds the hourly solar profile: for every hour of the year, how much 1 MW of
# solar panels produces (a number from 0 to 1).
#
# Data: EIA-930 hourly solar generation for CAISO, 2025 ("Adjusted SUN Gen" column,
# where EIA has already filled gaps and fixed bad values).
#
# Two adjustments:
#   1. CAISO keeps adding solar during the year, so raw generation creeps up month
#      to month. Dividing each month by its own peak hour removes that growth.
#   2. We then scale the whole year so the average is 28%, a typical capacity factor
#      for a new tracking solar farm in California (our assumption).

import numpy as np
import pandas as pd

TARGET_CAPACITY_FACTOR = 0.28


def load_solar_profile(csv_path="ciso_hourly_raw.csv", year=2025):
    data = pd.read_csv(csv_path, parse_dates=["Local time"])
    solar = data.set_index("Local time")["Adjusted SUN Gen"]

    # keep one clean year of hours
    solar = solar[solar.index.year == year]
    solar = solar[~solar.index.duplicated()].sort_index()
    all_hours = pd.date_range(f"{year}-01-01 01:00", periods=8760, freq="h")
    solar = solar.reindex(all_hours).interpolate(limit=3).fillna(0)
    solar = solar.clip(lower=0)  # CAISO reports tiny negative numbers at night

    # step 1: divide each month by its peak (99.5th percentile, to ignore odd spikes)
    monthly_peak = solar.groupby(solar.index.month).transform(lambda month: month.quantile(0.995))
    profile = (solar / monthly_peak).clip(0, 1).to_numpy()

    # step 2: scale to the target capacity factor (repeat a few times because of the cap at 1)
    for _ in range(20):
        profile = np.clip(profile * TARGET_CAPACITY_FACTOR / profile.mean(), 0, 1)

    return profile, solar.index
