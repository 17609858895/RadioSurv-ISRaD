# -*- coding: utf-8 -*-
# Shared per-fold runner for scripts 10-12: outer spatial-block fold -> design matrix, inner grouped validation split,
# RadioSurv-Boost fit (bulk-only or joint bulk + respired CO2) on real or synthetic targets.
import sys, os, importlib, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c14lib import *
from survlib import *
warnings.filterwarnings('ignore')
m3 = importlib.import_module('03_survnet_cv')
NJ = int(os.environ.get('NJ', 1))
FOLDS = os.path.join(RES, 'folds'); os.makedirs(FOLDS, exist_ok=True)
SUM = ['mean_age', 'mean_transit', 'median_transit', 'S10', 'S30', 'S100', 'S1000', 'old100', 'old1000']
AGES = np.unique(np.round(np.logspace(0, 4, 41)).astype(int))      # 1 ... 10,000 yr, log-spaced: grid on which whole survival curves are stored


class Fold:
    # one outer fold: rows of T (bulk layers) come first, rows of R (incubation CO2) are stacked after them
    def __init__(self, T, R, fT, fR, GT, GR, f, inner=0):
        self.T, self.R, self.GT, self.GR, self.f, self.nT = T, R, GT, GR, f, len(T)
        self.trT = np.where(fT != f)[0]; self.teT = np.where(fT == f)[0]; self.trR = np.where(fR != f)[0]; self.teR = np.where(fR == f)[0]
        self.D = Design(NUM_GRID, CAT).fit(T.iloc[self.trT])
        self.XT = self.D.transform(T, scale=False); self.XR = self.D.transform(R, scale=False)
        self.X = np.vstack([self.XT, self.XR]); self.G = np.vstack([GT, GR])
        self.isr = np.r_[np.zeros(len(T), bool), np.ones(len(R), bool)]
        self.g = make_folds(T.block2.values[self.trT], 6, 31 + f); self.inner(inner)

    def inner(self, i):
        # inner grouped split i (of 6) is the early-stopping / model-selection set; respired rows follow their spatial block
        T, R = self.T, self.R
        self.fitT = self.trT[self.g != i]; self.vaT = self.trT[self.g == i]
        vm = np.isin(R.block2.values[self.trR], list(set(T.block2.values[self.vaT])))
        self.vaR = self.trR[vm]; self.fitR = self.trR[~vm]
        return self

    def inner2(self, i, j):
        # model selection without touching the outer test fold: inner group i = early stopping, inner group j = scoring only
        T, R = self.T, self.R; keep = (self.g != i) & (self.g != j)
        self.fitT = self.trT[keep]; self.vaT = self.trT[self.g == i]; self.scT = self.trT[self.g == j]
        bR = R.block2.values[self.trR]; inv = np.isin(bR, list(set(T.block2.values[self.vaT]))); ins = np.isin(bR, list(set(T.block2.values[self.scT])))
        self.vaR = self.trR[inv]; self.scR = self.trR[ins]; self.fitR = self.trR[~inv & ~ins]
        return self

    def fit(self, yT, yR, family, mode, seed=0, **hp):
        y = np.r_[yT, yR]
        fit, va = (np.r_[self.fitT, self.nT + self.fitR], np.r_[self.vaT, self.nT + self.vaR]) if mode == 'joint' else (self.fitT, self.vaT)
        return SurvBoost(family=family, seed=seed, threads=NJ, **hp).fit(self.X[fit], self.G[fit], y[fit], self.isr[fit],
                                                                       self.X[va], self.G[va], y[va], self.isr[va])


def joint_fit(T, R, GT, GR, trT, fitT, vaT, fitR, vaR, family='tp3', seed=0, **hp):
    # joint bulk + respired fit on arbitrary row sets (used by the validation-scheme, revisit and sampling-era reruns of the selected structure).
    # Same construction as Fold.fit: design fitted on the training bulk rows, bulk rows first, respired rows stacked after them.
    D = Design(NUM_GRID, CAT).fit(T.iloc[trT]); XT = D.transform(T, scale=False); XR = D.transform(R, scale=False); n = len(T)
    X = np.vstack([XT, XR]); G = np.vstack([GT, GR]); y = np.r_[T.d14c.values, R.d14c_resp.values]; isr = np.r_[np.zeros(n, bool), np.ones(len(R), bool)]
    fit = np.r_[fitT, n + fitR]; va = np.r_[vaT, n + vaR]
    sb = SurvBoost(family=family, seed=seed, threads=NJ, **hp).fit(X[fit], G[fit], y[fit], isr[fit], X[va], G[va], y[va], isr[va])
    return sb, XT, XR


def site_boot(site, fn, B=1000, seed=0):
    # cluster bootstrap over sites of a statistic fn(index array); returns (point, lo, hi)
    site = np.asarray(site); us, inv = np.unique(site, return_inverse=True); rows = [np.where(inv == j)[0] for j in range(len(us))]
    rng = np.random.RandomState(seed); vals = []
    for _ in range(B):
        idx = np.concatenate([rows[j] for j in rng.randint(0, len(us), len(us))]); vals.append(fn(idx))
    return float(fn(np.arange(len(site)))), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
