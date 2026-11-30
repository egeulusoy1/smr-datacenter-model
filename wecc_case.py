# wecc_case.py - reads the MATPOWER WECC240 case file into pandas tables
import re
import numpy as np
import pandas as pd

BUS_COLS = ["bus", "type", "Pd", "Qd", "Gs", "Bs", "area", "Vm", "Va", "baseKV", "zone", "Vmax", "Vmin"]
GEN_COLS = ["bus", "Pg", "Qg", "Qmax", "Qmin", "Vg", "mBase", "status", "Pmax", "Pmin"]
BRANCH_COLS = ["fbus", "tbus", "r", "x", "b", "rateA", "rateB", "rateC", "ratio", "angle", "status"]


def _matrix(text, name):
    block = re.search(rf"mpc\.{name} = \[(.*?)\];", text, re.S).group(1)
    rows = [line.split("%")[0].strip().rstrip(";") for line in block.strip().splitlines()]
    return np.array([[float(v) for v in r.split()] for r in rows if r])


def load_case(path="wecc/wecc240.m"):
    text = open(path).read()
    bus = pd.DataFrame(_matrix(text, "bus")[:, :13], columns=BUS_COLS)
    gen = pd.DataFrame(_matrix(text, "gen")[:, :10], columns=GEN_COLS)
    branch = pd.DataFrame(_matrix(text, "branch")[:, :11], columns=BRANCH_COLS)
    names = re.search(r"mpc\.bus_name = \{(.*?)\};", text, re.S).group(1)
    bus["name"] = [n.strip().strip("';").strip() for n in names.strip().splitlines()]
    for df, cols in [(bus, ["bus", "area", "zone"]), (gen, ["bus"]), (branch, ["fbus", "tbus"])]:
        df[cols] = df[cols].astype(int)
    return bus, gen, branch
