# -*- coding: utf-8 -*-
# 01 Build analysis-ready tables from ISRaD v2.9.9 flat 'extra' CSVs.
# Outputs (data/processed): atm14c_curve.csv, layer_bulk14c.parquet, incubation_resp14c.parquet, fraction14c.parquet
# Run: python scripts/01_prepare_data.py
import os, glob, gzip, bz2, lzma, struct, json
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'compiled_database'); AUX = os.path.join(ROOT, 'data', '_ux')
OUT = os.path.join(ROOT, 'data', 'processed'); os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- atmosphere
def _dec(p):
    b = open(p, 'rb').read()
    for f in (gzip.decompress, bz2.decompress, lzma.decompress):
        try:
            return f(b)
        except Exception:
            pass
    return b


def _real_vectors(b, minlen=3):
    # minimal reader for numeric vectors inside small R .rda (XDR) files
    out, i, n = [], 0, len(b)
    while i < n - 8:
        flags = struct.unpack('>I', b[i:i + 4])[0]
        if (flags & 0xFF) == 14:
            L = struct.unpack('>i', b[i + 4:i + 8])[0]
            if minlen <= L <= 100000 and i + 8 + 8 * L <= n:
                v = np.frombuffer(b[i + 8:i + 8 + 8 * L], dtype='>f8')
                if np.all(np.isfinite(v)) and 1e-3 < np.max(np.abs(v)) < 1e6:
                    out.append(v.astype(float)); i += 8 + 8 * L; continue
        i += 1
    return out


def build_atm():
    hy, hn, hs = _real_vectors(_dec(os.path.join(AUX, 'Hua_2021.rda')))[:3]    # 1941-2019 (Hua et al. 2021)
    fy, fn, fs = _real_vectors(_dec(os.path.join(AUX, 'future14C.rda')))[:3]   # 2020-2025 (Sierra 2018 forecast)
    m = pd.read_csv(os.path.join(AUX, 'mergedatm14C.txt'), sep='\t'); m.columns = ['year', 'd14c']
    m['year'] = np.floor(m.year).astype(int)                                   # -10001 .. 2009
    pre = m[m.year < 1941]
    yrs = np.concatenate([pre.year.values, hy, fy]).astype(int)
    nh = np.concatenate([pre.d14c.values, hn, fn]); sh = np.concatenate([pre.d14c.values, hs, fs])
    atm = pd.DataFrame({'year': yrs, 'NH14C': nh, 'SH14C': sh}).drop_duplicates('year').sort_values('year')
    full = pd.DataFrame({'year': np.arange(atm.year.min(), atm.year.max() + 1)}).merge(atm, how='left').interpolate()
    full.to_csv(os.path.join(OUT, 'atm14c_curve.csv'), index=False)
    return full


# ---------------------------------------------------------------- covariates
SG_D = np.array([0, 10, 30, 60, 100, 200], float)


def sg_at_depth(df, var, mid):
    M = df[[f'pro_{var}_{int(d)}_cm_SG' for d in SG_D]].values.astype(float)
    z = np.clip(mid, 0, 200); j = np.clip(np.searchsorted(SG_D, z, side='right') - 1, 0, len(SG_D) - 2)
    w = (z - SG_D[j]) / (SG_D[j + 1] - SG_D[j]); r = np.arange(len(df))
    return M[r, j] * (1 - w) + M[r, j + 1] * w


def covariates(df, top, bot):
    X = pd.DataFrame(index=df.index)
    top = top.astype(float); bot = bot.astype(float); mid = (top + bot) / 2
    X['depth_top'] = top; X['depth_bot'] = bot; X['depth_mid'] = mid; X['thickness'] = bot - top
    X['log_depth'] = np.log1p(np.clip(mid, 0, None)); X['organic_hzn'] = (mid <= 0).astype(int)
    X['lat'] = df.pro_lat; X['abs_lat'] = df.pro_lat.abs(); X['lon'] = df.pro_long
    X['elevation'] = df['pro_elevation'].fillna(df['site_elevation'])
    for i in range(1, 20):
        c = [k for k in df.columns if k.startswith(f'pro_BIO{i}_')][0]; X[f'BIO{i}'] = df[c]
    X['PET'] = df['pro_PET_mmyr_mean']; X['AI'] = df['pro_AI_mmyr_mean'] / 1e4
    sm = df[[f'pro_soilMoist_mm_TC_{i}' for i in range(1, 13)]]
    X['SM_mean'] = sm.mean(1); X['SM_min'] = sm.min(1); X['SM_max'] = sm.max(1); X['SM_cv'] = sm.std(1) / (sm.mean(1) + 1e-6)
    for v in ['clay', 'bd', 'coarse', 'corg']:
        X[f'SG_{v}_z'] = sg_at_depth(df, v, mid.values); X[f'SG_{v}_0'] = df[f'pro_{v}_0_cm_SG']; X[f'SG_{v}_100'] = df[f'pro_{v}_100_cm_SG']
    X['SG_cstock_0_30'] = df['pro_corgStock_0_10_cm_SG'] + df['pro_corgStock_10_30_cm_SG']
    X['SG_cstock_30_100'] = df['pro_corgStock_30_60_cm_SG'] + df['pro_corgStock_60_100_cm_SG']
    X['peatland'] = df['pro_peatland'].notna().astype(int); X['permafrost'] = df['pro_permafrost'].notna().astype(int)
    X['land_cover'] = df['pro_land_cover'].fillna('unknown')
    X['soil_order'] = df['pro_soilOrder_USDA'].fillna(df['pro_usda_soil_order']).fillna('unknown')
    X['KG_main'] = df['pro_KG_present_short'].str[0].fillna('unknown'); X['KG'] = df['pro_KG_present_short'].fillna('unknown')
    # measured layer properties (sparse; only in the "measured" feature set)
    meas = {'m_soc': 'lyr_c_org_filled', 'm_bd': 'lyr_bd_samp_filled', 'm_cn': 'lyr_c_to_n_filled', 'm_clay': 'lyr_clay_tot_psa',
            'm_sand': 'lyr_sand_tot_psa', 'm_ph': 'lyr_ph', 'm_d13c': 'lyr_13c', 'm_fe_ox': 'lyr_fe_ox', 'm_al_ox': 'lyr_al_ox',
            'm_fe_dith': 'lyr_fe_dith', 'm_ntot': 'lyr_n_tot'}
    for k, c in meas.items():
        if c in df:
            X[k] = df[c]
    if 'lyr_ph_h2o' in df:
        X['m_ph'] = X['m_ph'].fillna(df['lyr_ph_h2o'])
    return X


def ids(df):
    I = pd.DataFrame(index=df.index)
    I['entry_name'] = df.entry_name; I['site_id'] = df.entry_name + '|' + df.site_name.astype(str)
    I['profile_id'] = I.site_id + '|' + df.pro_name.astype(str)
    I['block5'] = (np.floor(df.pro_lat / 5).astype(int)).astype(str) + '_' + (np.floor(df.pro_long / 5).astype(int)).astype(str)
    I['block2'] = (np.floor(df.pro_lat / 2).astype(int)).astype(str) + '_' + (np.floor(df.pro_long / 2).astype(int)).astype(str)
    zc = 'pro_atm_zone' if 'pro_atm_zone' in df else 'pro_atm_zone.x'
    I['zone'] = df[zc]; I['treatment'] = df.pro_treatment
    return I


def load(kind):
    return pd.read_csv(glob.glob(os.path.join(RAW, f'ISRaD_extra_flat_{kind}_*.csv'))[0], low_memory=False)


if __name__ == '__main__':
    atm = build_atm(); log = {}
    # ---------------- bulk layers
    L = load('layer')
    d = L[L.lyr_14c.notna() & np.isfinite(L.lyr_top) & np.isfinite(L.lyr_bot)].copy(); log['layer_rows_with_14c_finite_depth'] = len(d)
    d = d.drop_duplicates(['entry_name', 'site_name', 'pro_name', 'lyr_name', 'lyr_14c']); log['after_dedup'] = len(d)
    d = d[(d.lyr_14c > -1000) & (d.lyr_bot > d.lyr_top)]; log['after_valid_range'] = len(d)
    T = pd.concat([ids(d), covariates(d, d.lyr_top, d.lyr_bot)], axis=1)
    T['year'] = d.lyr_obs_date_y.astype(int); T['atm14c'] = d.lyr_atm14c; T['d14c'] = d.lyr_14c; T['d14c_sigma'] = d.lyr_14c_sigma
    T['lyr_name'] = d.lyr_name; T['hzn'] = d.lyr_hzn
    T = T.reset_index(drop=True); T.to_parquet(os.path.join(OUT, 'layer_bulk14c.parquet'))
    log['layer_final'] = len(T); log['layer_studies'] = T.entry_name.nunique(); log['layer_sites'] = T.site_id.nunique(); log['layer_profiles'] = T.profile_id.nunique()
    # ---------------- incubations (respired CO2)
    I = load('incubation')
    i = I[I.inc_14c.notna() & np.isfinite(I.lyr_top) & np.isfinite(I.lyr_bot) & (I.lyr_bot > I.lyr_top)].copy()
    R = pd.concat([ids(i), covariates(i, i.lyr_top, i.lyr_bot)], axis=1)
    ycol = 'lyr_obs_date_y.x' if 'lyr_obs_date_y.x' in i else 'lyr_obs_date_y'
    R['year'] = i['inc_obs_date_y'].astype(int); R['year_lyr'] = i[ycol].astype(int); R['atm14c'] = i.inc_atm14c
    R['d14c_resp'] = i.inc_14c; R['d14c_bulk'] = i['lyr_14c'] if 'lyr_14c' in i else np.nan
    for c in ['inc_type', 'inc_duration', 'inc_duration_type', 'inc_temp', 'inc_moisture', 'inc_name', 'lyr_name']:
        R[c] = i[c] if c in i else np.nan
    R = R.reset_index(drop=True); R.to_parquet(os.path.join(OUT, 'incubation_resp14c.parquet'))
    log['inc_final'] = len(R); log['inc_studies'] = R.entry_name.nunique(); log['inc_sites'] = R.site_id.nunique(); log['inc_with_bulk'] = int(R.d14c_bulk.notna().sum())
    # ---------------- fractions
    F = load('fraction')
    f = F[F.frc_14c.notna() & np.isfinite(F.lyr_top) & np.isfinite(F.lyr_bot) & (F.lyr_bot > F.lyr_top)].copy()
    Q = pd.concat([ids(f), covariates(f, f.lyr_top, f.lyr_bot)], axis=1)
    Q['year'] = f['frc_obs_date_y'].astype(int); Q['atm14c'] = f.frc_atm14c; Q['d14c_frc'] = f.frc_14c; Q['d14c_bulk'] = f['lyr_14c']
    for c in ['frc_scheme', 'frc_property', 'frc_agent', 'frc_lower', 'frc_upper', 'frc_c_perc', 'frc_mass_perc', 'frc_c_org', 'frc_input', 'frc_name', 'lyr_name']:
        Q[c] = f[c] if c in f else np.nan
    Q = Q.reset_index(drop=True); Q.to_parquet(os.path.join(OUT, 'fraction14c.parquet'))
    log['frc_final'] = len(Q); log['frc_studies'] = Q.entry_name.nunique(); log['frc_sites'] = Q.site_id.nunique()
    json.dump(log, open(os.path.join(OUT, 'prep_log.json'), 'w'), indent=1); print(json.dumps(log, indent=1))
    # quick diagnostics
    print(T[['d14c', 'depth_mid', 'year']].describe().T)
    print('treatment', T.treatment.value_counts().to_dict())
    print('depth_mid quantiles', T.depth_mid.quantile([.01, .05, .5, .95, .99, .999]).round(1).to_dict())
    ny = T.groupby('site_id').year.agg(['min', 'max', 'nunique']); ny['span'] = ny['max'] - ny['min']
    print('sites with >=2 sampling years:', int((ny['nunique'] >= 2).sum()), '| span>=10y:', int((ny.span >= 10).sum()),
          '| rows in those:', int(T.site_id.isin(ny[ny.span >= 10].index).sum()))
    g = [c for c in T.columns if not c.startswith('m_')]
    print('missing % (gridded):', (T[g].isna().mean() * 100).round(1)[lambda s: s > 0].to_dict())
    print('measured coverage %:', (T[[c for c in T.columns if c.startswith('m_')]].notna().mean() * 100).round(1).to_dict())
    print('inc types', R.inc_type.value_counts().to_dict()); print('inc year vs lyr year differ:', int((R.year != R.year_lyr).sum()))
    print('atm curve', atm.year.min(), atm.year.max(), atm[atm.year.isin([1900, 1950, 1964, 1990, 2010, 2020])].round(1).to_dict('records'))
