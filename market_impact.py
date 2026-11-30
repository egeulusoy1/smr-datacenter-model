# market_impact.py
# Phase 2: what happens to CAISO wholesale prices if the data center buys its
# power from the grid (Scenario A) instead of making it on site (Scenarios B and C)?
#
# Method: a merit-order ("supply stack") model of the CAISO market.
#   1. Line up every CAISO gas generator from cheapest to most expensive to run
#      (EIA-860 sizes, EIA-923 heat rates and delivered gas prices, plus carbon).
#   2. Each hour of 2025, take the electricity gas actually had to supply (EIA-930).
#      Solar, wind, hydro, nuclear, geothermal and imports stay as they were.
#   3. The price is the running cost of the last (most expensive) gas unit needed.
#      In hours with a lot of solar (solar above SOLAR_SETS_PRICE_SHARE of demand),
#      there is surplus solar being curtailed or exported, so solar sets the price
#      instead (close to $0). New load first soaks up that surplus; only what's
#      left over has to come from gas.
#   4. Add the data center's flat load on top (300 MW, then PG&E's 12.7 GW
#      pipeline), re-clear every hour, and compare.
#
# Run build_market_inputs.py once first (it makes market_data/).
# Outputs: results/market_*.csv and charts/market_*.png

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import assumptions as A

os.makedirs("results", exist_ok=True)
os.makedirs("charts", exist_ok=True)

# ----------------------------------------------------------------------------
# Assumptions for the market model
# ----------------------------------------------------------------------------
CARBON_PRICE = A.CARBON_PRICE_PER_TON          # $/ton CO2, same as the planning model (assumptions.py)
CO2_PER_MMBTU = A.TONS_CO2_PER_MMBTU
AVAILABILITY = 0.90         # share of gas capacity available on a given day (outages, maintenance)
SOLAR_SETS_PRICE_SHARE = 0.50   # when solar is more than 50% of demand, solar is in surplus
                                # and sets the price instead of gas. Calibrated so the model
                                # matches 2025 ICE prices (between NP15 and SP15; see validation).
PRICE_WHEN_SOLAR_SETS_IT = 0.0  # $/MWh (CAISO midday prices are often near zero or negative)
SCARCITY_PRICE = 1000.0     # $/MWh: CAISO's soft offer cap, used when gas runs out
VARIABLE_OM = {"CC": A.CC_VARIABLE_OM, "CT": A.CT_VARIABLE_OM, "ST": 4.50, "IC": 6.00, "FC": 3.00}

DATA_CENTER_CASES = {"Today (no data center)": 0, "+300 MW (our data center)": 300,
                     "+12.7 GW (PG&E pipeline)": 12_700}

# ----------------------------------------------------------------------------
# Load the inputs
# ----------------------------------------------------------------------------
units = pd.read_csv("market_data/gas_units.csv")
gas_price = pd.read_csv("market_data/gas_price_monthly.csv").set_index("month")["gas_price_per_mmbtu"]
hourly = pd.read_csv("market_data/caiso_hourly_2025.csv", parse_dates=["time"])
ice = pd.read_csv("market_data/ice_prices_2025.csv", parse_dates=["date"])

# EIA-930 time stamps mark the END of each hour, so 00:00 is hour 24 of the day before
hourly["date"] = (hourly["time"] - pd.Timedelta(hours=1)).dt.normalize()
hourly["hour_ending"] = (hourly["time"].dt.hour - 1) % 24 + 1
hourly["month"] = hourly["date"].dt.month

units["available_mw"] = units["capacity_mw"] * AVAILABILITY


def supply_stack(month):
    """Gas units sorted cheapest first, with each unit's running cost in that month."""
    fuel_cost = gas_price[month] + CARBON_PRICE * CO2_PER_MMBTU      # $/MMBtu incl. carbon
    stack = units.copy()
    stack["cost_per_mwh"] = stack["heat_rate"] / 1000 * fuel_cost + stack["type"].map(VARIABLE_OM)
    stack = stack.sort_values("cost_per_mwh").reset_index(drop=True)
    stack["cumulative_mw"] = stack["available_mw"].cumsum()
    return stack


STACKS = {m: supply_stack(m) for m in range(1, 13)}
for stack in STACKS.values():
    # fuel burned if every unit up to this one runs flat out (MMBtu per hour), for CO2
    stack["cumulative_mmbtu"] = (stack["available_mw"] * stack["heat_rate"] / 1000).cumsum()
GAS_AVAILABLE_MW = units["available_mw"].sum()


def clear_market(extra_load_mw):
    """
    Price every hour of 2025 with extra_load_mw of flat new demand added.
    New demand first uses surplus solar (in sunny hours); the rest is met by gas.
    Solar, wind, hydro, nuclear and imports are otherwise unchanged.
    Returns hourly price, gas needed, shortfall, and gas fuel burned (for CO2).
    """
    solar_surplus = np.maximum(hourly["solar"] - SOLAR_SETS_PRICE_SHARE * hourly["demand"], 0).to_numpy()
    solar_sets_price = extra_load_mw < solar_surplus
    gas_needed = hourly["gas"].to_numpy() + np.maximum(extra_load_mw - solar_surplus, 0)
    price = np.zeros(len(hourly))
    gas_fuel_mmbtu = np.zeros(len(hourly))

    for month, stack in STACKS.items():
        rows = np.where(hourly["month"].to_numpy() == month)[0]
        position = np.searchsorted(stack["cumulative_mw"].to_numpy(), gas_needed[rows])
        position = np.minimum(position, len(stack) - 1)
        price[rows] = stack["cost_per_mwh"].to_numpy()[position]
        x = np.concatenate([[0], stack["cumulative_mw"].to_numpy()])
        y = np.concatenate([[0], stack["cumulative_mmbtu"].to_numpy()])
        gas_fuel_mmbtu[rows] = np.interp(gas_needed[rows], x, y)   # stops at the top of the stack

    price = np.where(solar_sets_price, PRICE_WHEN_SOLAR_SETS_IT, price)
    shortfall = np.maximum(gas_needed - GAS_AVAILABLE_MW, 0)
    price = np.where(shortfall > 0, SCARCITY_PRICE, price)

    return pd.DataFrame({"time": hourly["time"], "gas_needed_mw": gas_needed, "price": price,
                         "solar_sets_price": solar_sets_price, "shortfall_mw": shortfall,
                         "gas_fuel_mmbtu": gas_fuel_mmbtu})


# Chart style (same as make_charts.py)
COLORS = {"Today (no data center)": "#9a9a9a", "+300 MW (our data center)": "#257de0",
          "+12.7 GW (PG&E pipeline)": "#f47230"}
DARK_TEXT, GRAY_TEXT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 16, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "xtick.color": GRAY_TEXT, "ytick.color": GRAY_TEXT})


def add_title(ax, text):
    ax.set_title(text, loc="left", fontsize=19, fontweight="bold", color=DARK_TEXT, pad=14)


def save(fig, filename):
    fig.savefig(f"charts/{filename}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)




def main():
    # ----------------------------------------------------------------------------
    # 1. Check the base case against real 2025 prices (ICE day-ahead, on-peak)
    # ----------------------------------------------------------------------------
    base = clear_market(0)
    hourly["model_price"] = base["price"].to_numpy()

    # ICE "peak" = hours ending 7-22, Monday to Saturday
    on_peak = hourly[(hourly.hour_ending.between(7, 22)) & (hourly.date.dt.dayofweek < 6)]
    model_daily = on_peak.groupby("date")["model_price"].mean().rename("model")
    check = ice.merge(model_daily, left_on="date", right_index=True)
    validation = check.groupby("hub").apply(lambda d: pd.Series({
        "days": len(d), "actual_avg": d.price.mean(), "model_avg": d.model.mean(),
        "correlation": np.corrcoef(d.price, d.model)[0, 1]})).round(2)
    validation.to_csv("results/market_validation.csv")
    print("Base case vs. actual 2025 on-peak prices:")
    print(validation, "\n")

    # ----------------------------------------------------------------------------
    # 2. Add the data center and re-clear
    # ----------------------------------------------------------------------------
    load = hourly["demand"].to_numpy()          # everyone else's demand, MWh each hour
    results = {}
    summary = []
    for name, extra_mw in DATA_CENTER_CASES.items():
        r = clear_market(extra_mw)
        results[name] = r
        short_hours = r["shortfall_mw"] > 0
        ok_hours = ~short_hours

        price_change = r["price"].to_numpy() - base["price"].to_numpy()
        # extra CO2 from the extra gas burned (capped at the gas fleet's size)
        extra_co2 = ((r["gas_fuel_mmbtu"] - base["gas_fuel_mmbtu"]) * CO2_PER_MMBTU).sum()
        extra_gas_mwh = (np.minimum(r["gas_needed_mw"], GAS_AVAILABLE_MW) - base["gas_needed_mw"]).sum()

        summary.append({
            "case": name,
            "extra_load_mw": extra_mw,
            "avg_price": np.average(r["price"], weights=load),
            "avg_price_excl_shortfall_hours": np.average(r["price"][ok_hours], weights=load[ok_hours]),
            "avg_price_change": np.average(price_change, weights=load),
            "avg_price_change_excl_shortfall_hours": np.average(price_change[ok_hours], weights=load[ok_hours]),
            # extra money other customers pay for the same electricity (price change x their load)
            "cost_to_others_musd": (price_change * load).sum() / 1e6,
            "cost_to_others_excl_shortfall_musd": (price_change * load)[ok_hours].sum() / 1e6,
            "hours_solar_sets_price_pct": r["solar_sets_price"].mean() * 100,
            "share_of_new_load_met_by_gas_pct": extra_gas_mwh / (extra_mw * len(r)) * 100 if extra_mw else 0,
            "data_center_energy_cost_per_mwh": np.average(r["price"]) if extra_mw else np.nan,
            "shortfall_hours": int(short_hours.sum()),
            "max_shortfall_mw": r["shortfall_mw"].max(),
            "extra_co2_million_tons": extra_co2 / 1e6,
        })

    summary = pd.DataFrame(summary).round(2)
    summary.to_csv("results/market_impact_summary.csv", index=False)

    hourly_out = pd.DataFrame({"time": hourly["time"], "caiso_demand_mw": load})
    for name, r in results.items():
        hourly_out[f"price | {name}"] = r["price"].round(2)
    hourly_out.to_csv("results/market_hourly_prices.csv", index=False)

    pd.set_option("display.width", 200)
    print(summary.T, "\n")
    print(f"Gas capacity available to CAISO: {GAS_AVAILABLE_MW:,.0f} MW "
          f"(of {units.capacity_mw.sum():,.0f} MW installed)")
    print("Saved results/market_*.csv")

    # ----------------------------------------------------------------------------
    # 3. Charts (same style as make_charts.py)
    # ----------------------------------------------------------------------------
    # Chart A: the supply curve, and where demand lands on it at the evening peak
    def chart_supply_curve():
        month = 8
        stack = STACKS[month]
        fig, ax = plt.subplots(figsize=(11, 6.5))
        x = np.concatenate([[0], stack["cumulative_mw"].to_numpy()]) / 1000
        y = np.concatenate([stack["cost_per_mwh"].to_numpy()[:1], stack["cost_per_mwh"].to_numpy()])
        ax.step(x, y, where="pre", color=DARK_TEXT, lw=2.2)
        ax.axvspan(GAS_AVAILABLE_MW / 1000, GAS_AVAILABLE_MW / 1000 + 12, color="#fbe3d6", lw=0)
        ax.text(GAS_AVAILABLE_MW / 1000 + 2.6, 165, "Out of gas:\nprices hit the\n$1,000 cap",
                color="#b4541f", fontsize=13, va="top")

        # a typical August evening (7 pm): median gas need at hour ending 19-20
        aug_evening = hourly[(hourly.month == month) & (hourly.hour_ending.between(19, 20))]["gas"].median()
        for name, extra in DATA_CENTER_CASES.items():
            need = (aug_evening + extra) / 1000
            ax.axvline(need, color=COLORS[name], lw=2.2, ls="--")
            label = name.split(" (")[0] if extra else "Today"
            x_text = need - 0.3 if extra == 0 else need + 0.3
            ax.text(x_text, 8, label, color=COLORS[name], fontsize=13, fontweight="bold",
                    ha="right" if extra == 0 else "left")

        ax.set_xlim(0, GAS_AVAILABLE_MW / 1000 + 12)
        ax.set_ylim(0, 170)
        ax.set_xlabel("Gas generation needed (GW)", color=GRAY_TEXT)
        ax.set_ylabel("Running cost of the last unit ($/MWh)", color=GRAY_TEXT)
        ax.grid(axis="y", color=GRID)
        add_title(ax, "CAISO gas supply curve, August evening")
        save(fig, "market_supply_curve.png")


    # Chart B: price-duration curve (every hour of the year, highest price first)
    def chart_price_duration():
        fig, ax = plt.subplots(figsize=(11, 6.5))
        for name, r in results.items():
            ax.plot(np.arange(len(r)) / len(r) * 100, np.sort(r["price"].to_numpy())[::-1],
                    color=COLORS[name], lw=2.4, label=name)
        ax.set_ylim(0, 140)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of hours in 2025 (%)", color=GRAY_TEXT)
        ax.set_ylabel("Wholesale price ($/MWh)", color=GRAY_TEXT)
        ax.grid(axis="y", color=GRID)
        short = int(summary.loc[summary.extra_load_mw == 12_700, "shortfall_hours"].iloc[0])
        ax.annotate(f"{short:,} hours at the\n$1,000 cap (off chart)", xy=(short / len(base) * 100, 138),
                    xytext=(14, 118), fontsize=13, color=COLORS["+12.7 GW (PG&E pipeline)"],
                    arrowprops=dict(arrowstyle="->", color=COLORS["+12.7 GW (PG&E pipeline)"]))
        ax.legend(frameon=False, fontsize=14, loc="upper right")
        add_title(ax, "Hourly wholesale prices, highest to lowest")
        save(fig, "market_price_duration.png")


    # Chart C: average price by hour of day
    def chart_by_hour():
        fig, ax = plt.subplots(figsize=(11, 6.5))
        for name, r in results.items():
            if name.startswith("+12.7"):
                continue    # scarcity hours would swamp the scale; shown on chart B
            by_hour = pd.Series(r["price"].to_numpy()).groupby(hourly["hour_ending"].to_numpy()).mean()
            ax.plot(by_hour.index, by_hour.values, color=COLORS[name], lw=2.6, marker="o", ms=5, label=name)
        ax.set_xticks([1, 4, 7, 10, 13, 16, 19, 22, 24])
        ax.set_xlabel("Hour of day (hour ending)", color=GRAY_TEXT)
        ax.set_ylabel("Average price ($/MWh)", color=GRAY_TEXT)
        ax.set_ylim(0, None)
        ax.grid(axis="y", color=GRID)
        ax.legend(frameon=False, fontsize=14)
        add_title(ax, "Average price by hour: 300 MW adds the most at midday,\nwhen it uses up surplus solar and gas sets the price again")
        save(fig, "market_price_by_hour.png")


    # Chart D: model vs. actual (validation)
    def chart_validation():
        fig, ax = plt.subplots(figsize=(8, 7))
        hub_colors = {"NP15": "#257de0", "SP15": "#f47230"}
        for hub, d in check.groupby("hub"):
            ax.scatter(d.price, d.model, s=26, alpha=0.7, color=hub_colors[hub],
                       label=f"{hub} (r = {np.corrcoef(d.price, d.model)[0, 1]:.2f})")
        ax.plot([0, 150], [0, 150], color=GRAY_TEXT, lw=1.2, ls="--")
        ax.text(118, 110, "model = actual", color=GRAY_TEXT, fontsize=12, rotation=40)
        ax.set_xlim(-10, 150)
        ax.set_ylim(-10, 150)
        ax.set_xlabel("Actual day-ahead on-peak price ($/MWh)", color=GRAY_TEXT)
        ax.set_ylabel("Model on-peak price ($/MWh)", color=GRAY_TEXT)
        ax.grid(color=GRID)
        ax.legend(frameon=False, fontsize=13, loc="upper left")
        add_title(ax, "Model vs. actual 2025 prices, by day")
        save(fig, "market_validation.png")


    chart_supply_curve()
    chart_price_duration()
    chart_by_hour()
    chart_validation()
    print("Saved charts/market_*.png")


if __name__ == "__main__":
    main()
