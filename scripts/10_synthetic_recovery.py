# -*- coding: utf-8 -*-
# 10 Synthetic-truth recovery on a "digital twin" of the ISRaD sampling design.
# Real covariates, real sampling years / hemispheres, real bulk-vs-respired row structure and the same spatial-block folds; only the
# targets are replaced by Delta14C generated from a KNOWN survival model whose parameters are smooth functions of four real covariates
# plus site-level effects that no covariate explains.  Questions:
#   A  truth = two pools + labile throughput (tp3): are mean age, transit time, S(30/100/1000) and f_L recovered, bulk-only vs joint?
#   B  truth = two pools WITHOUT labile throughput: does the tp3 model invent a throughput (false positive of the post-hoc structure)?
#   C  truth = continuous log-normal rate distribution: how wrong are the summaries when the fitted family is mis-specified?
# "oracle" = LightGBM trained directly on the true (in reality unobservable) quantity with the same folds: the ceiling set by covariates.
# Run per fold: python scripts/10_synthetic_recovery.py --fold 0     then: python scripts/10_synthetic_recovery.py --merge 1
import sys, os, json, argparse, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlib import *
import lightgbm as lgb

SCEN = {'A0': ('tp3', 0.0, 0.0), 'A1': ('tp3', 0.4, 15.0), 'A2': ('tp3', 0.9, 30.0), 'B1': ('twopool', 0.4, 15.0), 'C1': ('lnstock', 0.4, 15.0)}
FITS = {'A0': [('tp3', 'bulk'), ('tp3', 'joint')],
        'A1': [('tp3', 'bulk'), ('tp3', 'joint'), ('twopool', 'joint'), ('lnstock', 'joint'), ('onepool', 'joint')],
        'A2': [('tp3', 'bulk'), ('tp3', 'joint'), ('lnstock', 'joint')],
        'B1': [('tp3', 'joint'), ('twopool', 'joint')],
        'C1': [('tp3', 'joint'), ('lnstock', 'joint'), ('lnstock', 'bulk')]}
QUANT = ['mean_age', 'mean_transit', 'S30', 'S100', 'S1000']
LOGQ = ['mean_age', 'mean_transit']
LGBP = dict(n_estimators=300, learning_rate=0.05, num_leaves=16, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
            reg_lambda=2.0, verbose=-1, n_jobs=NJ, random_state=0)


def zcov(df, ref):
    out = {}
    for name, col, logt in [('d', 'log_depth', False), ('t', 'BIO1', False), ('p', 'BIO12', True), ('c', 'SG_clay_z', False)]:
        v = df[col].astype(float); r = ref[col].astype(float)
        if logt:
            v = np.log(v.clip(lower=10)); r = np.log(r.clip(lower=10))
        out[name] = ((v.fillna(r.median()) - r.mean()) / r.std()).clip(-2.5, 2.5).values
    return out


def truth_theta(fam, Z, U, s):
    d, t, p, c = Z['d'], Z['t'], Z['p'], Z['c']
    # coefficients calibrated (2026-11-28) so that synthetic bulk / respired Delta14C match the real means, spreads and depth gradients:
    # tp3 twin: bulk -188 +- 255 (real -161 +- 254), depth-class medians 18/-76/-276/-545 (real 36/-50/-202/-448); respired 29 +- 115 (real 11 +- 145)
    if fam in ('tp3', 'twopool'):
        th = [np.log(1 / 2500.) - 1.2 * d + 0.30 * t - 0.25 * c + 0.15 * d * t + s * U[:, 0],     # log k_slow
              4.0 + 0.5 * p - 0.8 * d + 0.5 * s * U[:, 1],                                         # log(k_fast / k_slow), softplus scale
              0.8 + 1.2 * d + 0.4 * c + 0.5 * s * U[:, 2]]                                         # logit slow share of the stock
        if fam == 'tp3':
            th.append(-0.4 + 0.7 * t - 0.5 * d + 0.6 * np.sin(1.5 * p) + 0.5 * s * U[:, 3])        # logit labile throughput f_L
    else:
        th = [np.log(1 / 420.) - 1.5 * d + 0.3 * t - 0.2 * c + s * U[:, 0], 0.9 + 0.4 * p + 0.3 * d + 0.5 * s * U[:, 1]]
    return np.stack(th, 1)


def generate(scen, T, R, GT, GR, fw, seed=0):
    fam, s, noise = SCEN[scen]; rng = np.random.RandomState(1000 + seed)
    sites = sorted(set(T.site_id) | set(R.site_id)); U = dict(zip(sites, rng.normal(size=(len(sites), 4))))
    g = Grid(fw.logk, torch.device('cpu')); g.logk = g.logk.double(); g.k = g.k.double(); g.B = g.B.double(); g.ck = g.ck.double()
    out = []
    for df, G, isresp in [(T, GT, False), (R, GR, True)]:
        th = truth_theta(fam, zcov(df, T), np.stack([U[v] for v in df.site_id.values]), s)
        pi, phi = family_weights(torch.tensor(th, dtype=torch.float64), fam, g); pi = pi.numpy(); phi = phi.numpy()
        S = pd.DataFrame(summaries(pi, phi, fw.k)); S['clean_bulk'] = ((pi * G).sum(1) - 1) * 1000; S['clean_resp'] = ((phi * G).sum(1) - 1) * 1000
        S['y'] = S['clean_resp' if isresp else 'clean_bulk'] + rng.normal(0, noise * (1.3 if isresp else 1.0), len(df))
        S['fL'] = 1 / (1 + np.exp(-th[:, 3])) if fam == 'tp3' else (0.0 if fam == 'twopool' else np.nan)
        out.append(S)
    return out


def worker(a):
    T, R, fT, fR, GT, GR, fw = m3.assemble('block2', 0); F = Fold(T, R, fT, fR, GT, GR, a.fold); outT, outR = [], []
    Dt = Design(NUM_GRID + TIME, CAT).fit(T.iloc[F.trT]); Xt = Dt.transform(T, scale=False)
    for scen in a.scen.split(','):
        tT, tR = generate(scen, T, R, GT, GR, fw); yT = tT.y.values; yR = tR.y.values; te = F.teT
        d = pd.DataFrame({'idx': te, 'scen': scen, 'fit': 'oracle'})
        d['bulk_pred'] = lgb.LGBMRegressor(**{**LGBP, 'n_estimators': 600}).fit(Xt[F.trT], yT[F.trT]).predict(Xt[te])     # black-box bulk regressor on the twin
        for q in QUANT + (['fL'] if SCEN[scen][0] == 'tp3' else []):
            tgt = np.log10(tT[q].values) if q in LOGQ else tT[q].values
            p = lgb.LGBMRegressor(**LGBP).fit(F.XT[F.trT], tgt[F.trT]).predict(F.XT[te]); d[q] = 10 ** p if q in LOGQ else p
        outT.append(d)
        for fam, mode in FITS[scen]:
            t0 = time.time(); sb = F.fit(yT, yR, fam, mode, **({'w_resp': 4.0} if mode == 'joint' else {}))
            b, r, pi, phi, th = sb.predict(F.XT[te], GT[te]); s = summaries(pi, phi, fw.k)
            d = pd.DataFrame({'idx': te, 'scen': scen, 'fit': f'{fam}|{mode}', 'bulk_pred': b, **{q: s[q] for q in QUANT}})
            d['fL'] = 1 / (1 + np.exp(-th[:, 3])) if fam == 'tp3' else np.nan; outT.append(d)
            r2 = sb.predict(F.XR[F.teR], GR[F.teR])[1]; outR.append(pd.DataFrame({'idx': F.teR, 'scen': scen, 'fit': f'{fam}|{mode}', 'resp_pred': r2}))
            print(f'fold {a.fold} {scen} {fam:8s} {mode:5s} it={sb.best_iter:4d} bulk R2 {metrics(yT[te], b)["R2"]:.3f} resp R2 {metrics(yR[F.teR], r2)["R2"]:.3f} '
                  f'S100 rho {pd.Series(s["S100"]).corr(pd.Series(tT.S100.values[te]), method="spearman"):.3f} | {time.time() - t0:.0f}s', flush=True)
            pd.concat(outT).to_parquet(os.path.join(FOLDS, f'10_syn_f{a.fold}_T.parquet')); pd.concat(outR).to_parquet(os.path.join(FOLDS, f'10_syn_f{a.fold}_R.parquet'))


def merge(a):
    T, R, fT, fR, GT, GR, fw = m3.assemble('block2', 0)
    PT = pd.concat([pd.read_parquet(os.path.join(FOLDS, f'10_syn_f{f}_T.parquet')) for f in range(5)])
    PR = pd.concat([pd.read_parquet(os.path.join(FOLDS, f'10_syn_f{f}_R.parquet')) for f in range(5)])
    hasR = np.isin(T.site_id.values, R.site_id.unique()); rows = []; info = {}
    sp = lambda u, v: float(pd.Series(np.asarray(u)).corr(pd.Series(np.asarray(v)), method='spearman'))
    for scen in PT.scen.unique():
        tT, tR = generate(scen, T, R, GT, GR, fw); fam, s, noise = SCEN[scen]
        info[scen] = {'truth_family': fam, 'site_effect_sd': s, 'noise_sd_permil': noise, 'synthetic_bulk_mean_sd': [float(tT.y.mean()), float(tT.y.std())],
                      'real_bulk_mean_sd': [float(T.d14c.mean()), float(T.d14c.std())], 'synthetic_resp_mean_sd': [float(tR.y.mean()), float(tR.y.std())],
                      'real_resp_mean_sd': [float(R.d14c_resp.mean()), float(R.d14c_resp.std())],
                      'truth_medians': {q: float(tT[q].median()) for q in QUANT + ['fL']}}
        ora = PT[(PT.scen == scen) & (PT.fit == 'oracle')].set_index('idx').sort_index()
        for fit, d in PT[PT.scen == scen].groupby('fit', sort=False):
            d = d.set_index('idx').sort_index(); tt = tT.iloc[d.index.values]; row = dict(scen=scen, truth=fam, fit=fit, n=len(d))
            row['bulk_R2_noisy'] = metrics(tt.y, d.bulk_pred)['R2']; row['bulk_R2_clean'] = metrics(tt.clean_bulk, d.bulk_pred)['R2']
            r = PR[(PR.scen == scen) & (PR.fit == fit)]
            if len(r):
                rr = tR.iloc[r.idx.values]; row['resp_R2_noisy'] = metrics(rr.y, r.resp_pred)['R2']; row['resp_R2_clean'] = metrics(rr.clean_resp, r.resp_pred)['R2']
            for q in QUANT + ['fL']:
                if q not in d or d[q].isna().all() or tt[q].isna().all():
                    continue
                tv, pv = (np.log10(tt[q].values), np.log10(d[q].values)) if q in LOGQ else (tt[q].values, d[q].values)
                if np.std(tv) < 1e-9:      # constant truth (f_L = 0 in scenario B): report the estimate itself
                    row[f'{q}_est_median'] = float(np.median(pv)); row[f'{q}_est_q90'] = float(np.percentile(pv, 90)); continue
                row[f'{q}_R2'] = metrics(tv, pv)['R2']; row[f'{q}_rho'] = sp(tv, pv); row[f'{q}_MAE'] = float(np.mean(np.abs(tv - pv)))
                row[f'{q}_bias'] = float(np.mean(pv - tv)); m_ = hasR[d.index.values]
                row[f'{q}_rho_respsites'] = sp(tv[m_], pv[m_]); row[f'{q}_rho_elsewhere'] = sp(tv[~m_], pv[~m_])
            rows.append(row)
    tab = pd.DataFrame(rows); tab.to_csv(os.path.join(RES, '10_synthetic_recovery.csv'), index=False)
    json.dump(info, open(os.path.join(RES, '10_synthetic_scenarios.json'), 'w'), indent=1)
    PT.to_parquet(os.path.join(RES, '10_synthetic_oof_bulk.parquet')); PR.to_parquet(os.path.join(RES, '10_synthetic_oof_resp.parquet'))
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 60)
    keep = ['scen', 'fit', 'bulk_R2_noisy', 'resp_R2_noisy'] + [f'{q}_{m}' for q in QUANT + ['fL'] for m in ['R2', 'rho']] + ['fL_est_median']
    print(tab[[c for c in keep if c in tab]].round(3).to_string(index=False)); print(json.dumps(info, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--fold', type=int, default=0); ap.add_argument('--merge', type=int, default=0)
    ap.add_argument('--scen', default=','.join(SCEN)); ap.add_argument('--calib', type=int, default=0)
    a = ap.parse_args()
    if a.calib:      # realism check only: distribution of the synthetic targets against the real ones
        T, R, fT, fR, GT, GR, fw = m3.assemble('block2', 0)
        for scen in a.scen.split(','):
            tT, tR = generate(scen, T, R, GT, GR, fw); dc = pd.cut(T.depth_mid, [-1, 10, 30, 100, 1e4])
            print(scen, 'bulk syn mean/sd %.0f/%.0f real %.0f/%.0f | resp syn %.0f/%.0f real %.0f/%.0f' % (tT.y.mean(), tT.y.std(), T.d14c.mean(), T.d14c.std(),
                  tR.y.mean(), tR.y.std(), R.d14c_resp.mean(), R.d14c_resp.std()))
            print('  by depth syn', tT.y.groupby(dc.values).median().round(0).tolist(), 'real', T.d14c.groupby(dc.values).median().round(0).tolist())
            print('  truth medians', {q: round(float(tT[q].median()), 3) for q in QUANT + ['fL']}, 'S100 q05-q95', np.percentile(tT.S100, [5, 95]).round(3).tolist())
    else:
        (merge if a.merge else worker)(a)
