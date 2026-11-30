# assumptions.py
# All the cost and performance numbers the model uses, in one place.
# Every cost is in 2025 dollars.
#
# Sources
#   Capital + O&M costs:  EIA AEO2025, Electricity Market Module assumptions
#                         (Table 3 national, Table 4 California South regional costs)
#   2035 cost declines:   NLR (formerly NREL) Annual Technology Baseline, moderate case.
#                         Solar and 4-hr batteries both fall ~37% from 2022 to 2035,
#                         about 3.5% per year. Over 2025-2035 that's a factor of ~0.70.
#   Battery details:      ATB (85% round-trip efficiency, 15 yr life, fixed O&M = 2.5% of capex)
#   SMR capacity factor:  ATB (93%)
#   Carbon price:         CARB cap-and-invest auction, Aug 2026 (~$32/ton)
#   Gas price:            our assumption ($5/MMBtu delivered in California)


# --- the data center ---
LOAD_MW = 300            # flat, 24/7
HOURS_PER_YEAR = 8760

# --- financing ---
DISCOUNT_RATE = 0.07


def capital_recovery_factor(rate, years):
    """Converts an upfront cost into an equal payment every year over the asset's life."""
    return rate * (1 + rate) ** years / ((1 + rate) ** years - 1)


# multiplier to get 2035 solar/battery costs from 2025 costs
COST_DECLINE_2035 = 0.70

# --- solar (single-axis tracking) ---
SOLAR_CAPEX_PER_KW = 1920 * COST_DECLINE_2035    # AEO2025 California: $1,920/kW today
SOLAR_FIXED_OM_PER_KW = 23.60                     # $/kW-yr
SOLAR_LIFETIME = 30

# --- batteries (lithium-ion) ---
# AEO2025 California price for a 4-hour battery is $1,650/kW. We split that into a
# "power" part and an "energy" part so the model can build any number of hours:
#     $330/kW  +  4 hours x $330/kWh  =  $1,650/kW
BATTERY_POWER_CAPEX_PER_KW = 330 * COST_DECLINE_2035
BATTERY_ENERGY_CAPEX_PER_KWH = 330 * COST_DECLINE_2035
BATTERY_FIXED_OM_FRACTION = 0.025     # per year, as a fraction of capex
BATTERY_LIFETIME = 15
BATTERY_ROUND_TRIP_EFFICIENCY = 0.85

# --- natural gas ---
GAS_PRICE_PER_MMBTU = 5.00
CARBON_PRICE_PER_TON = 32.0
TONS_CO2_PER_MMBTU = 0.05306
GAS_LIFETIME = 30
gas_cost_per_mmbtu = GAS_PRICE_PER_MMBTU + CARBON_PRICE_PER_TON * TONS_CO2_PER_MMBTU

# combustion turbine (peaker)
CT_CAPEX_PER_KW = 1315
CT_FIXED_OM_PER_KW = 7.18
CT_VARIABLE_OM = 4.17         # $/MWh
CT_HEAT_RATE = 9142           # Btu/kWh

# combined cycle
CC_CAPEX_PER_KW = 1252
CC_FIXED_OM_PER_KW = 16.23
CC_VARIABLE_OM = 3.49
CC_HEAT_RATE = 6226

# --- small modular reactor ---
SMR_MAX_CAPACITY_FACTOR = 0.93
SMR_MODULE_MW = 77        # one module (NuScale-style); used for the reliability check
SMR_VARIABLE_COST = 10    # $/MWh for fuel + variable O&M; everything else is fixed cost


def smr_reference_cost():
    """
    All-in SMR cost in $/MWh, built from the AEO2025 national numbers.
    (AEO has no California value because SMRs can't be built there today.)
    """
    capex_per_kw = 8937
    fixed_om_per_kw = 127.62
    variable_om = 3.32
    heat_rate = 10445
    fuel_price = 0.70        # $/MMBtu, typical nuclear fuel cost (our assumption)

    yearly_cost_per_kw = capex_per_kw * capital_recovery_factor(DISCOUNT_RATE, 40) + fixed_om_per_kw
    mwh_per_kw_per_year = SMR_MAX_CAPACITY_FACTOR * HOURS_PER_YEAR / 1000

    return yearly_cost_per_kw / mwh_per_kw_per_year + variable_om + heat_rate * fuel_price / 1000


def yearly_costs(smr_cost_per_mwh):
    """
    Turns every upfront cost into a cost per year, so the model can add them up.
    Capacity costs are $ per MW (or per MWh of battery storage) per year.
    Running costs are $ per MWh generated.
    """
    solar_crf = capital_recovery_factor(DISCOUNT_RATE, SOLAR_LIFETIME)
    battery_crf = capital_recovery_factor(DISCOUNT_RATE, BATTERY_LIFETIME)
    gas_crf = capital_recovery_factor(DISCOUNT_RATE, GAS_LIFETIME)

    costs = {
        "solar_per_mw": (SOLAR_CAPEX_PER_KW * solar_crf + SOLAR_FIXED_OM_PER_KW) * 1000,
        "battery_per_mw": BATTERY_POWER_CAPEX_PER_KW * (battery_crf + BATTERY_FIXED_OM_FRACTION) * 1000,
        "battery_per_mwh": BATTERY_ENERGY_CAPEX_PER_KWH * (battery_crf + BATTERY_FIXED_OM_FRACTION) * 1000,
        "ct_per_mw": (CT_CAPEX_PER_KW * gas_crf + CT_FIXED_OM_PER_KW) * 1000,
        "cc_per_mw": (CC_CAPEX_PER_KW * gas_crf + CC_FIXED_OM_PER_KW) * 1000,
        "ct_running": CT_VARIABLE_OM + CT_HEAT_RATE / 1000 * gas_cost_per_mmbtu,
        "cc_running": CC_VARIABLE_OM + CC_HEAT_RATE / 1000 * gas_cost_per_mmbtu,
        "smr_running": SMR_VARIABLE_COST,
    }

    # Pick the SMR's fixed cost so that running at 93% works out to exactly smr_cost_per_mwh.
    costs["smr_per_mw"] = (smr_cost_per_mwh - SMR_VARIABLE_COST) * SMR_MAX_CAPACITY_FACTOR * HOURS_PER_YEAR

    return costs


if __name__ == "__main__":
    print(f"Reference SMR cost: ${smr_reference_cost():.0f}/MWh")
