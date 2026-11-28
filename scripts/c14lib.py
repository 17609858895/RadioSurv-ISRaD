# -*- coding: utf-8 -*-
# Shared utilities: data loading, feature matrices, grouped spatial folds, metrics and the
# radiocarbon forward operator (age-distribution -> Delta14C at the sampling year).
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, 'data', 'processed'); RES = os.path.join(ROOT, 'results'); os.makedirs(RES, exist_ok=True)
LAMBDA = 1.0 / 8267.0   # 14C decay constant (yr-1)

NUM_GRID = (['depth_top', 'depth_bot', 'depth_mid', 'thickness', 'log_depth', 'organic_hzn', 'abs_lat', 'elevation']
            + [f'BIO{i}' for i in range(1, 20)] + ['PET', 'AI', 'SM_mean', 'SM_min', 'SM_max', 'SM_cv']
            + [f'SG_{v}_{s}' for v in ['clay', 'bd', 'coarse', 'corg'] for s in ['z', '0', '100']]
            + ['SG_cstock_0_30', 'SG_cstock_30_100', 'peatland', 'permafrost'])
CAT = ['land_cover', 'soil_order', 'KG_main']
NUM_MEAS = ['m_soc', 'm_bd', 'm_cn', 'm_clay', 'm_sand', 'm_ph', 'm_d13c', 'm_fe_ox', 'm_al_ox', 'm_fe_dith', 'm_ntot']
TIME = ['year', 'atm14c']


def load_layer(controls_only=True, max_depth=None):
    T = pd.read_parquet(os.path.join(PROC, 'layer_bulk14c.parquet'))
    if controls_only:
        T = T[T.treatment == 'control']
    if max_depth is not None:
        T = T[T.depth_bot <= max_depth]
    T = T.reset_index(drop=True)
    T['atm14c'] = T['atm14c'].fillna(pd.Series(atm_lookup(T.zone.values, T.year.values), index=T.index))
    return T


def atm_lookup(zones, years):
    # atmospheric Delta14C of the sampling year from the composite curve (fills the few records outside ISRaD's own table)
    atm = pd.read_csv(os.path.join(PROC, 'atm14c_curve.csv')).set_index('year')
    yy = np.clip(np.asarray(years, int), atm.index.min(), atm.index.max())
    return np.array([atm.at[y, z] for y, z in zip(yy, zones)])


def load_inc(soil_only=True):
    R = pd.read_parquet(os.path.join(PROC, 'incubation_resp14c.parquet'))
    if soil_only:
        R = R[R.inc_type.isin(['root-picked soil', 'soil w/ dead roots'])]
    R = R[R.treatment == 'control'].reset_index(drop=True)
    R['atm14c'] = R['atm14c'].fillna(pd.Series(atm_lookup(R.zone.values, R.year_lyr.values), index=R.index))
    return R


def make_folds(groups, n_splits=5, seed=0):
    # shuffled, size-balanced group K-fold: every group (spatial block / study) is entirely in one fold
    groups = np.asarray(groups); rng = np.random.RandomState(seed)
    ug, cnt = np.unique(groups, return_counts=True); order = rng.permutation(len(ug))
    order = order[np.argsort(-cnt[order], kind='stable')]
    load = np.zeros(n_splits); assign = {}
    for j in order:
        f = int(np.argmin(load)); assign[ug[j]] = f; load[f] += cnt[j]
    return np.array([assign[g] for g in groups])


def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); r = y - p
    ss = np.sum((y - y.mean()) ** 2)
    return dict(R2=1 - np.sum(r ** 2) / ss, RMSE=float(np.sqrt(np.mean(r ** 2))), MAE=float(np.mean(np.abs(r))),
                bias=float(np.mean(p - y)), r=float(np.corrcoef(y, p)[0, 1]))


class Design:
    # fold-wise preprocessing: median imputation + missing flags, standardisation, one-hot categoricals
    def __init__(self, num, cat):
        self.num, self.cat = list(num), list(cat)

    def fit(self, df):
        X = df[self.num].astype(float)
        self.med = X.median(); self.flag = [c for c in self.num if X[c].isna().any()]
        Xi = X.fillna(self.med); self.mu = Xi.mean(); self.sd = Xi.std().replace(0, 1)
        self.levels = {c: sorted(df[c].astype(str).unique()) for c in self.cat}
        return self

    def transform(self, df, scale=True):
        X = df[self.num].astype(float); parts = []
        Xi = X.fillna(self.med)
        parts.append(((Xi - self.mu) / self.sd).values if scale else Xi.values)
        if self.flag:
            parts.append(X[self.flag].isna().values.astype(float))
        for c in self.cat:
            v = df[c].astype(str).values
            parts.append(np.stack([(v == l).astype(float) for l in self.levels[c]], 1))
        return np.hstack(parts).astype(np.float32)

    def names(self):
        n = list(self.num) + [f'{c}_missing' for c in self.flag]
        for c in self.cat:
            n += [f'{c}={l}' for l in self.levels[c]]
        return n


# ------------------------------------------------------------------ radiocarbon forward operator
class C14Forward:
    # Look-up table G[(zone, year)][k] = expected (Delta14C/1000 + 1) of a homogeneous pool with first-order rate k
    # at steady state, obtained by convolving the exponential age density k*exp(-k a) with the atmospheric record
    # (IntCal-type curve to 1940, Hua et al. 2021 zones 1941-2019, forecast 2020-2025) and radioactive decay.
    # Any age distribution written as a mixture over rates (two-pool, log-normal, gamma, free spectrum) is then a
    # weighted sum over the k-grid, which keeps the operator exactly differentiable w.r.t. the mixture weights.
    def __init__(self, kmin=1e-6, kmax=20.0, M=240):
        atm = pd.read_csv(os.path.join(PROC, 'atm14c_curve.csv'))
        self.y0 = int(atm.year.min()); self.y1 = int(atm.year.max())
        self.F = {'NH14C': atm.NH14C.values / 1000 + 1, 'SH14C': atm.SH14C.values / 1000 + 1}
        self.logk = np.linspace(np.log(kmin), np.log(kmax), M); self.k = np.exp(self.logk); self.M = M
        self._cache = {}

    def G(self, zone, year):
        key = (zone, int(year))
        if key not in self._cache:
            F = self.F[zone]; t = int(np.clip(year, self.y0 + 2, self.y1)); i = t - self.y0
            Fa = 0.5 * (F[i::-1][:-1] + F[i - 1::-1][:len(F[i::-1]) - 1]) if i > 1 else F[i::-1]
            J = len(Fa); a = np.arange(J + 1, dtype=float)
            g = np.empty(self.M)
            for s in range(0, self.M, 40):
                kk = self.k[s:s + 40, None] + LAMBDA
                E = np.exp(-np.clip(kk * a[None, :], 0, 700))
                w = (self.k[s:s + 40, None] / kk) * (E[:, :-1] - E[:, 1:])
                g[s:s + 40] = w @ Fa + (self.k[s:s + 40] / kk[:, 0]) * E[:, -1] * F[0]
            self._cache[key] = g
        return self._cache[key]

    def table(self, zones, years):
        return np.stack([self.G(z, y) for z, y in zip(zones, years)]).astype(np.float32)

    def one_pool_d14c(self, k, zone, year):
        return (np.interp(np.log(k), self.logk, self.G(zone, year)) - 1) * 1000
