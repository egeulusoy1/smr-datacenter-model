# make_charts.py
# Makes the four poster charts from the saved results.
# Output: charts/*.png at 300 dpi (sharp enough to print on a poster board).

import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import assumptions as A

os.makedirs("charts", exist_ok=True)

with open("results/hourly_results.pkl", "rb") as f:
    saved = pickle.load(f)
cases = saved["main_cases"]
timestamps = saved["timestamps"]
sweep = pd.read_csv("results/smr_cost_sweep.csv")

# Each resource keeps the same color on every chart
COLORS = {"SMR": "#257de0", "Gas": "#f47230", "Battery": "#00b894", "Solar": "#f2a600"}
RESOURCES = ["SMR", "Gas", "Battery", "Solar"]
DARK_TEXT, GRAY_TEXT, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 16,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb",
    "xtick.color": GRAY_TEXT,
    "ytick.color": GRAY_TEXT,
})

# the four cases, in the order they appear left to right
CASE_ORDER = [("B", "90% annual"), ("C", "90% annual"), ("B", "100% hourly"), ("C", "100% hourly")]


def case_label(scenario, target):
    first_line = "No SMR" if scenario == "B" else "With SMR"
    second_line = "90% clean (annual)" if target == "90% annual" else "100% clean (24/7)"
    return f"{first_line}\n{second_line}"


def add_title(ax, text):
    ax.set_title(text, loc="left", fontsize=19, fontweight="bold", color=DARK_TEXT, pad=14)


def save(fig, filename):
    fig.savefig(f"charts/{filename}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def find_break_even(target):
    """The SMR cost where allowing SMRs stops saving money."""
    rows = sweep[sweep.clean_target == target].sort_values("smr_cost")
    savings = (rows.cost_no_smr - rows.cost_smr_allowed).to_list()
    costs = rows.smr_cost.to_list()
    for i in range(1, len(costs)):
        if savings[i] <= 0.05:
            # straight-line estimate between the last point with savings and this one
            fraction = savings[i - 1] / (savings[i - 1] - savings[i])
            return costs[i - 1] + fraction * (costs[i] - costs[i - 1])
    return None


# ----------------------------------------------------------------------
# Chart 1: cost per MWh, split by what you're paying for
# ----------------------------------------------------------------------
def chart_cost():
    fig, ax = plt.subplots(figsize=(11, 6.5))

    for i, case in enumerate(CASE_ORDER):
        result = cases[case]
        bar_bottom = 0
        for resource in RESOURCES:
            piece = result["cost_breakdown"][resource]
            if piece > 0.5:
                ax.bar(i, piece, bottom=bar_bottom, width=0.6, color=COLORS[resource],
                       edgecolor="white", linewidth=2)
            bar_bottom += piece
        ax.text(i, bar_bottom + 5, f"${result['cost_per_mwh']:.0f}", ha="center", va="bottom",
                fontsize=20, fontweight="bold", color=DARK_TEXT)

    ax.set_xticks(range(4), [case_label(*c) for c in CASE_ORDER], fontsize=14, color=DARK_TEXT)
    ax.set_ylabel("Cost of delivered power ($/MWh)")
    ax.set_ylim(0, max(cases[c]["cost_per_mwh"] for c in CASE_ORDER) * 1.3)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)

    legend_boxes = [plt.Rectangle((0, 0), 1, 1, color=COLORS[r]) for r in RESOURCES]
    ax.legend(legend_boxes, RESOURCES, loc="upper left", frameon=False, ncol=4, fontsize=14)
    add_title(ax, "Cost of 24/7 power for a 300 MW data center (2035)")
    save(fig, "1_cost_by_scenario.png")


# ----------------------------------------------------------------------
# Chart 2: how much of each resource gets built
# ----------------------------------------------------------------------
def chart_capacity():
    fig, ax = plt.subplots(figsize=(11, 6.5))
    bar_width = 0.2
    size_key = {"SMR": "smr_mw", "Gas": "gas_mw", "Battery": "battery_mw", "Solar": "solar_mw"}

    for j, resource in enumerate(RESOURCES):
        x_positions = np.arange(4) + (j - 1.5) * bar_width
        sizes = [cases[c][size_key[resource]] for c in CASE_ORDER]
        bars = ax.bar(x_positions, sizes, width=bar_width - 0.02, color=COLORS[resource], label=resource)
        for bar, size in zip(bars, sizes):
            if size > 1:
                ax.text(bar.get_x() + bar.get_width() / 2, size + 30, f"{size:,.0f}",
                        ha="center", va="bottom", fontsize=11, color=DARK_TEXT)

    ax.axhline(A.LOAD_MW, color=GRAY_TEXT, linestyle="--", linewidth=1.5)
    ax.text(3.55, A.LOAD_MW + 40, "300 MW load", color=GRAY_TEXT, fontsize=12, ha="right")

    labels = []
    for case in CASE_ORDER:
        hours_of_storage = cases[case]["battery_mwh"] / max(cases[case]["battery_mw"], 1e-9)
        labels.append(case_label(*case) + f"\n(battery: {hours_of_storage:.0f} h storage)")
    ax.set_xticks(range(4), labels, fontsize=13, color=DARK_TEXT)

    ax.set_ylabel("Capacity built (MW)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=14)
    add_title(ax, "What the model builds in each case")
    save(fig, "2_capacity_mix.png")


# ----------------------------------------------------------------------
# Chart 3: one winter week, hour by hour
# ----------------------------------------------------------------------
def chart_winter_week(start_day="2025-12-08"):
    start = int(np.where(timestamps >= pd.Timestamp(start_day))[0][0])
    week = slice(start, start + 168)
    hours = np.arange(168)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    panels = [("B", "100% hourly"), ("C", "100% hourly")]

    for ax, case in zip(axes, panels):
        hourly = {name: np.array(values[week]) for name, values in cases[case]["hourly"].items()}
        battery_out = np.clip(hourly["battery"], 0, None)
        battery_in = np.clip(hourly["battery"], None, 0)   # charging, shown below zero

        layers = [("SMR", hourly["smr"]), ("Gas", hourly["gas"]),
                  ("Battery", battery_out), ("Solar", hourly["solar"])]
        layers = [(name, values) for name, values in layers if values.max() > 0.5]

        ax.stackplot(hours, *[values for _, values in layers],
                     colors=[COLORS[name] for name, _ in layers],
                     labels=[name for name, _ in layers], edgecolor="white", linewidth=0.5)
        ax.fill_between(hours, battery_in, 0, color=COLORS["Battery"], alpha=0.35, label="Battery charging")
        ax.plot(hours, np.full(168, A.LOAD_MW), color=DARK_TEXT, linewidth=2, label="Load")
        ax.axhline(0, color="#999999", linewidth=1)

        day_labels = [(pd.Timestamp(start_day) + pd.Timedelta(days=d)).strftime("%b %-d") for d in range(8)]
        ax.set_xticks(np.arange(0, 169, 24), day_labels, fontsize=12)
        ax.set_title(case_label(*case).replace("\n", ", "), loc="left", fontsize=16,
                     fontweight="bold", color=DARK_TEXT)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("MW (charging shown below zero)")

    # one shared legend for both panels
    legend = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=len(legend),
               frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("A December week: how each system keeps the lights on at night",
                 x=0.07, ha="left", fontsize=19, fontweight="bold", color=DARK_TEXT)
    save(fig, "3_dispatch_winter_week.png")


# ----------------------------------------------------------------------
# Chart 4: break-even SMR cost
# ----------------------------------------------------------------------
def chart_break_even():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    panels = [("90% annual", "90% clean (annual)"), ("100% hourly", "100% clean (24/7)")]

    for ax, (target, title) in zip(axes, panels):
        rows = sweep[sweep.clean_target == target].sort_values("smr_cost")
        ax.plot(rows.smr_cost, rows.cost_smr_allowed, color=COLORS["SMR"], linewidth=2.5,
                marker="o", markersize=8, label="SMRs allowed")
        ax.plot(rows.smr_cost, rows.cost_no_smr, color=COLORS["Gas"], linewidth=2.5,
                linestyle="--", label="SMRs banned (today)")

        break_even = find_break_even(target)
        if break_even is not None:
            y = rows.cost_no_smr.iloc[0]
            ax.plot([break_even], [y], "o", markersize=14, markerfacecolor="white",
                    markeredgecolor=DARK_TEXT, markeredgewidth=2.5, zorder=5)
            ax.annotate(f"Break-even\n${break_even:.0f}/MWh", (break_even, y),
                        xytext=(-150, -80), textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", color=GRAY_TEXT),
                        fontsize=15, fontweight="bold", color=DARK_TEXT)

        # shade the range of SMR costs we found in the literature
        ax.axvspan(90, 200, color="#f0f0f0", zorder=0)
        ax.text(145, rows.cost_smr_allowed.min(), "$90-200/MWh:\nrange in literature",
                ha="center", va="bottom", fontsize=12, color=GRAY_TEXT)

        ax.set_xlabel("SMR all-in cost ($/MWh)")
        ax.set_title(title, loc="left", fontsize=16, fontweight="bold", color=DARK_TEXT)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("System cost ($/MWh delivered)")
    axes[0].legend(frameon=False, fontsize=13, loc="lower right")
    fig.suptitle("How cheap does an SMR need to be?", x=0.07, ha="left",
                 fontsize=19, fontweight="bold", color=DARK_TEXT)
    save(fig, "4_breakeven_smr_cost.png")


if __name__ == "__main__":
    chart_cost()
    chart_capacity()
    chart_winter_week()
    chart_break_even()
    for target in ["90% annual", "100% hourly"]:
        print(f"Break-even SMR cost ({target}): ${find_break_even(target):.0f}/MWh")
    print("Charts saved to charts/")
