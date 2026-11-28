# -*- coding: utf-8 -*-
# 11 Equifinality on all five spatial-block folds, seven survival families, two training modes.
# Question: families that fit held-out bulk Delta14C equally well - how far apart are their survival functions, and does adding
# respired-CO2 Delta14C to the loss (joint mode) pull them together?
# Run per fold: python scripts/11_equifinality_5fold.py --fold 0      then: python scripts/11_equifinality_5fold.py --merge 1
import sys, os, json, argparse, time, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlib import *

FAMS = ['onepool', 'twopool', 'tp3', 'lognormal', 'lnstock', 'gamma', 'spectrum']


def worker(a):
    T, R, fT, fR, GT, GR, fw = m3.assemble('block2', 0); yT = T.d14c.values; yR = R.d14c_resp.values
    F = Fold(T, R, fT, fR, GT, GR, a.fold); outT, outR = [], []
    for fam in a.family.split(','):
        for mode in ['bulk', 'joint']:
            t0 = time.time()
            sb = F.fit(yT, yR, fam, mode, **({'w_resp': a.w_resp} if mode == 'joint' else {}))
            b, r, pi, phi, th = sb.predict(F.XT[F.teT], GT[F.teT]); s = summaries(pi, phi, fw.k)
            if a.dense:      # second pass for the figures: whole survival curve S(a) of every held-out layer on the AGES grid
                dd = pd.DataFrame((phi @ np.exp(-np.outer(fw.k, AGES))).astype(np.float32), columns=[f'Sa{v}' for v in AGES])
                dd.insert(0, 'idx', F.teT); dd['family'] = fam; dd['mode'] = mode; dd['S100'] = s['S100']; outT.append(dd)
                pd.concat(outT).to_parquet(os.path.join(FOLDS, f'11_dense_f{a.fold}.parquet'))
                print(f'fold {a.fold} dense {fam:9s} {mode:5s} it={sb.best_iter:4d} | {time.time() - t0:.0f}s', flush=True); continue
            d = pd.DataFrame({k: s[k] for k in SUM}); d.insert(0, 'idx', F.teT); d['family'] = fam; d['mode'] = mode; d['bulk_pred'] = b; d['resp_pred'] = r
            d['fL'] = 1 / (1 + np.exp(-th[:, 3])) if fam == 'tp3' else np.nan
            outT.append(d)
            b2, r2, pi2, phi2, _ = sb.predict(F.XR[F.teR], GR[F.teR]); s2 = summaries(pi2, phi2, fw.k)
            outR.append(pd.DataFrame({'idx': F.teR, 'family': fam, 'mode': mode, 'resp_pred': r2, 'bulk_pred': b2, 'S100': s2['S100'], 'mean_transit': s2['mean_transit']}))
            print(f'fold {a.fold} {fam:9s} {mode:5s} it={sb.best_iter:4d} bulk R2 {metrics(yT[F.teT], b)["R2"]:.3f} resp R2 {metrics(yR[F.teR], r2)["R2"]:.3f} '
                  f'S100 med {np.median(s["S100"]):.3f} | {time.time() - t0:.0f}s', flush=True)
            pd.concat(outT).to_parquet(os.path.join(FOLDS, f'11_equi_f{a.fold}_T.parquet')); pd.concat(outR).to_parquet(os.path.join(FOLDS, f'11_equi_f{a.fold}_R.parquet'))


def merge_dense(a):
    D = pd.concat([pd.read_parquet(os.path.join(FOLDS, f'11_dense_f{f}.parquet')) for f in range(5)]).reset_index(drop=True)
    P = pd.read_parquet(os.path.join(RES, '11_equifinality_oof_bulk.parquet'))[['idx', 'family', 'mode', 'S100', 'depth_mid']]
    M = D.merge(P, on=['idx', 'family', 'mode'], suffixes=('', '_first')); dif = (M.S100 - M.S100_first).abs()
    M.drop(columns=['S100_first']).to_parquet(os.path.join(RES, '11_equifinality_dense.parquet'))
    print('rows', len(M), 'expected', len(P), '| S100 second pass vs first pass: max abs diff %.2e, share > 1e-6: %.4f' % (dif.max(), (dif > 1e-6).mean()))


def merge(a):
    T, R, fT, fR, GT, GR, fw = m3.assemble('block2', 0); yT = T.d14c.values; yR = R.d14c_resp.values
    PT = pd.concat([pd.read_parquet(os.path.join(FOLDS, f'11_equi_f{f}_T.parquet')) for f in range(5)])
    PR = pd.concat([pd.read_parquet(os.path.join(FOLDS, f'11_equi_f{f}_R.parquet')) for f in range(5)])
    PT['y'] = yT[PT.idx.values]; PT['fold'] = fT[PT.idx.values]; PT['depth_mid'] = T.depth_mid.values[PT.idx.values]; PR['y'] = yR[PR.idx.values]
    q = lambda v, p: float(np.percentile(v, p)); rows = []
    PT = PT.reset_index(drop=True); PR = PR.reset_index(drop=True)
    for (fam, mode), d in PT.groupby(['family', 'mode'], sort=False):
        r = PR[(PR.family == fam) & (PR['mode'] == mode)]; mb = metrics(d.y, d.bulk_pred); mr = metrics(r.y, r.resp_pred)
        fr = [metrics(d.y[d.fold == f], d.bulk_pred[d.fold == f])['R2'] for f in range(5)]
        row = dict(family=fam, mode=mode, n_params=FAMILIES[fam], bulk_R2=mb['R2'], bulk_RMSE=mb['RMSE'], bulk_R2_fold_sd=float(np.std(fr)),
                   resp_R2=mr['R2'], resp_RMSE=mr['RMSE'], resp_bias=mr['bias'])
        for k in ['mean_age', 'mean_transit', 'median_transit', 'S30', 'S100', 'S1000']:
            row[f'{k}_med'] = q(d[k], 50); row[f'{k}_q25'] = q(d[k], 25); row[f'{k}_q75'] = q(d[k], 75)
        rows.append(row)
    tab = pd.DataFrame(rows); tab.to_csv(os.path.join(RES, '11_equifinality_5fold.csv'), index=False)
    # cross-family disagreement per held-out layer, among families whose pooled bulk R2 is within 0.02 of the best one
    out = {}
    for mode in ['bulk', 'joint']:
        t = tab[tab['mode'] == mode]; ok = t.family[t.bulk_R2 >= t.bulk_R2.max() - 0.02].tolist(); d = PT[(PT['mode'] == mode) & PT.family.isin(ok)]
        res = {'families_within_0.02_R2': ok, 'bulk_R2_range': [float(t.bulk_R2[t.family.isin(ok)].min()), float(t.bulk_R2[t.family.isin(ok)].max())]}
        for k in ['S30', 'S100', 'S1000', 'mean_transit', 'mean_age']:
            W = d.pivot(index='idx', columns='family', values=k); V = np.log10(W) if k.startswith('mean') else W
            rng = (V.max(1) - V.min(1)); rho = [float(V[a_].corr(V[b_], method='spearman')) for a_, b_ in itertools.combinations(ok, 2)]
            res[k] = {'median_range_across_families': float(rng.median()), 'q25': q(rng, 25), 'q75': q(rng, 75), 'mean_pairwise_spearman': float(np.mean(rho)),
                      'min_pairwise_spearman': float(np.min(rho)), 'family_medians': {c: float(W[c].median()) for c in ok}, 'scale': 'log10' if k.startswith('mean') else 'fraction'}
            for lo, hi in [(-1, 30), (30, 100), (100, 1e4)]:
                m_ = T.depth_mid.values[V.index.values]; res[k][f'median_range_depth_{lo}_{hi}'] = float(rng[(m_ > lo) & (m_ <= hi)].median())
        out[mode] = res
    # families that survive BOTH observables in joint mode: bulk R2 within 0.02 and respired R2 within 0.05 of the best joint family
    tj = tab[tab['mode'] == 'joint']; both = tj.family[(tj.bulk_R2 >= tj.bulk_R2.max() - 0.02) & (tj.resp_R2 >= tj.resp_R2.max() - 0.05)].tolist()
    out['joint_pass_both'] = {'families': both, 'resp_R2': {r_.family: float(r_.resp_R2) for r_ in tj.itertuples()}, 'bulk_R2': {r_.family: float(r_.bulk_R2) for r_ in tj.itertuples()}}
    dcl = pd.cut(PT.depth_mid, [-1, 10, 30, 100, 1e4]).astype(str)
    out['by_depth_medians'] = {f'{fam}|{mode}': {d_: {k: float(g[k].median()) for k in ['mean_age', 'mean_transit', 'S30', 'S100', 'S1000', 'fL']} for d_, g in grp.groupby(dcl[grp.index].values)}
                               for (fam, mode), grp in PT.reset_index(drop=True).assign(dcl=dcl.values).groupby(['family', 'mode'], sort=False)}
    json.dump(out, open(os.path.join(RES, '11_equifinality_disagreement.json'), 'w'), indent=1)
    PT.to_parquet(os.path.join(RES, '11_equifinality_oof_bulk.parquet')); PR.to_parquet(os.path.join(RES, '11_equifinality_oof_resp.parquet'))
    pd.set_option('display.width', 250); print(tab.round(3).to_string(index=False)); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--fold', type=int, default=0); ap.add_argument('--merge', type=int, default=0)
    ap.add_argument('--family', default=','.join(FAMS)); ap.add_argument('--w_resp', type=float, default=4.0); ap.add_argument('--dense', type=int, default=0)
    a = ap.parse_args(); ((merge_dense if a.dense else merge) if a.merge else worker)(a)
