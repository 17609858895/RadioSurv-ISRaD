# -*- coding: utf-8 -*-
# 03 Carbon Survival Network (CSN): grouped CV on bulk-soil Delta14C (+ respired-CO2 Delta14C).
# Modes:  bulk  = trained on bulk layers only (respired CO2 predicted zero-shot from the learned survival function)
#         joint = trained jointly on bulk layers and incubation CO2 (dual radiocarbon constraint)
# Run: python scripts/03_survnet_cv.py --family lognormal --mode joint --scheme block2 --seed 0 --nens 3
import sys, os, time, argparse, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c14lib import *
from survlib import *


def gtable(fw, zones, years, cache=os.path.join(PROC, 'G_cache.npz')):
    keys = sorted(set(zip(zones, [int(v) for v in years])))
    store = dict(np.load(cache)) if os.path.exists(cache) else {}
    new = False
    for z, yv in keys:
        kname = f'{z}_{yv}'
        if kname not in store:
            store[kname] = fw.G(z, yv).astype(np.float32); new = True
    if new:
        np.savez(cache, **store)
    return np.stack([store[f'{z}_{int(yv)}'] for z, yv in zip(zones, years)])


def assemble(scheme='block2', seed=0):
    T = load_layer(); R = load_inc()
    gcol = {'block2': 'block2', 'block5': 'block5', 'study': 'entry_name', 'site': 'site_id'}[scheme]
    fT = make_folds(T[gcol].values, 5, seed)
    m = dict(zip(T[gcol].values, fT)); rng = np.random.RandomState(seed + 7)
    extra = {g: int(rng.randint(5)) for g in sorted(set(R[gcol]) - set(m))}
    fR = np.array([m.get(g, extra.get(g)) for g in R[gcol].values])
    fw = C14Forward()
    GT = gtable(fw, T.zone.values, T.year.values); GR = gtable(fw, R.zone.values, R.year_lyr.values)
    return T, R, fT, fR, GT, GR, fw


def run_cv(family, mode, scheme, seed, nens, feats=NUM_GRID, cats=CAT, verbose=True, **kw):
    T, R, fT, fR, GT, GR, fw = assemble(scheme, seed)
    yT = T.d14c.values; yR = R.d14c_resp.values
    oofT = np.zeros(len(T)); oofR = np.zeros(len(R)); oofRbulk = np.zeros(len(R))
    summT = []
    for f in range(5):
        t0 = time.time()
        trT = np.where(fT != f)[0]; teT = np.where(fT == f)[0]; trR = np.where(fR != f)[0]; teR = np.where(fR == f)[0]
        D = Design(feats, cats).fit(T.iloc[trT])
        XT = D.transform(T); XR = D.transform(R)
        # inner validation split (grouped) for early stopping
        gcol = {'block2': 'block2', 'block5': 'block5', 'study': 'entry_name', 'site': 'site_id'}[scheme]
        ginner = make_folds(T[gcol].values[trT], 6, seed + 31 + f); vaT = trT[ginner == 0]; fitT = trT[ginner != 0]
        vg = set(T[gcol].values[vaT]); vmaskR = np.array([g in vg for g in R[gcol].values[trR]]); vaR = trR[vmaskR]; fitR = trR[~vmaskR]
        if mode == 'joint':
            Xtr = np.vstack([XT[fitT], XR[fitR]]); Gtr = np.vstack([GT[fitT], GR[fitR]]); ytr = np.r_[yT[fitT], yR[fitR]]
            rtr = np.r_[np.zeros(len(fitT), bool), np.ones(len(fitR), bool)]
            Xva = np.vstack([XT[vaT], XR[vaR]]); Gva = np.vstack([GT[vaT], GR[vaR]]); yva = np.r_[yT[vaT], yR[vaR]]
            rva = np.r_[np.zeros(len(vaT), bool), np.ones(len(vaR), bool)]
        else:
            Xtr, Gtr, ytr, rtr = XT[fitT], GT[fitT], yT[fitT], np.zeros(len(fitT), bool)
            Xva, Gva, yva, rva = XT[vaT], GT[vaT], yT[vaT], np.zeros(len(vaT), bool)
        pb = np.zeros(len(teT)); pr = np.zeros(len(teR)); prb = np.zeros(len(teR)); S = None
        for e in range(nens):
            net = train_survnet(Xtr, Gtr, ytr, rtr, Xva, Gva, yva, rva, family=family, seed=seed * 100 + f * 10 + e, **kw)
            b, _, pi, phi, _ = predict(net, XT[teT], GT[teT]); pb += b / nens
            s = summaries(pi, phi, fw.k); S = {k_: v_ / nens for k_, v_ in s.items()} if S is None else {k_: S[k_] + v_ / nens for k_, v_ in s.items()}
            if len(teR):
                b2, r2, _, _, _ = predict(net, XR[teR], GR[teR]); pr += r2 / nens; prb += b2 / nens
        oofT[teT] = pb; oofR[teR] = pr; oofRbulk[teR] = prb
        sdf = pd.DataFrame(S); sdf['idx'] = teT; summT.append(sdf)
        if verbose:
            print(f'[{family}/{mode}] fold {f}: bulk R2 {metrics(yT[teT], pb)["R2"]:.3f} RMSE {metrics(yT[teT], pb)["RMSE"]:.1f} | '
                  f'resp R2 {metrics(yR[teR], pr)["R2"]:.3f} RMSE {metrics(yR[teR], pr)["RMSE"]:.1f} (n={len(teR)}) | {time.time() - t0:.0f}s', flush=True)
    out = dict(family=family, mode=mode, scheme=scheme, seed=seed, nens=nens,
               bulk=metrics(yT, oofT), resp=metrics(yR, oofR), resp_from_bulk_curve=metrics(yR, oofRbulk),
               bulk_fold_R2=[metrics(yT[fT == f], oofT[fT == f])['R2'] for f in range(5)],
               resp_fold_R2=[metrics(yR[fR == f], oofR[fR == f])['R2'] for f in range(5)])
    tag = f'{family}_{mode}_{scheme}_s{seed}'
    json.dump(out, open(os.path.join(RES, f'03_csn_{tag}.json'), 'w'), indent=1)
    PT = pd.DataFrame({'y': yT, 'pred': oofT, 'fold': fT}).join(pd.concat(summT).set_index('idx').sort_index())
    PT.to_parquet(os.path.join(RES, f'03_csn_oof_bulk_{tag}.parquet'))
    pd.DataFrame({'y': yR, 'pred': oofR, 'pred_bulkcurve': oofRbulk, 'fold': fR}).to_parquet(os.path.join(RES, f'03_csn_oof_resp_{tag}.parquet'))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', default='lognormal'); ap.add_argument('--mode', default='joint'); ap.add_argument('--scheme', default='block2')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--nens', type=int, default=3); ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--w_resp', type=float, default=1.0)
    a = ap.parse_args()
    o = run_cv(a.family, a.mode, a.scheme, a.seed, a.nens, epochs=a.epochs, w_resp=a.w_resp)
    print(json.dumps({k_: (o[k_] if not isinstance(o[k_], dict) else {m: round(v, 3) for m, v in o[k_].items()}) for k_ in o}, indent=1))
