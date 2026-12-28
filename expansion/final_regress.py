"""Final design: continuous DiD / event study, 2014-2022, pre-determined exposure, firm FE + chain-position x year FE."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
warnings.filterwarnings('ignore')
f = pd.read_csv('fin_long.csv', dtype={'code': str}); ind = pd.read_csv('indicators.csv', dtype={'code': str}).set_index('code')
f = f.sort_values(['code', 'year']); f['lnrd'] = np.log(f.rd.where(f.rd > 0)); f['lnrev'] = np.log(f.rev.where(f.rev > 0)); f['int'] = f.lnrd - f.lnrev
f['lnta'] = np.log(f.ta); f['roa'] = f.np_ / f.ta; f['lev'] = f.tl / f.ta
for c in ['lnta', 'roa', 'lev']: f['l_' + c] = f.groupby('code')[c].shift(1)
d = f.merge(ind[['pos', 'e_nev', 'e_grant', 'e_comp']], left_on='code', right_index=True)
d = d[d.year.between(2014, 2022) & d.lnrd.notna() & d.l_lnta.notna()].copy()
d['pos'] = d.pos.astype(str); d['veh'] = d.pos.eq('Midstream_Vehicle')
z = lambda s: (s - s.mean()) / s.std()
base = d.drop_duplicates('code').set_index('code')
for v in ['e_nev', 'e_grant', 'e_comp']: d['z_' + v] = d.code.map(z(base[v]))
d['hi'] = (d.e_nev > .1).astype(float).where(d.e_nev.notna())
d['p1'] = d.year.isin([2019, 2020]).astype(int); d['p2'] = (d.year >= 2021).astype(int)
CT = "l_lnta+l_roa+l_lev+C(code)+C(pos):C(year)"
def fit(df, f_): return smf.ols(f_, df.dropna(subset=['lnrd'])).fit(cov_type='cluster', cov_kwds={'groups': df.dropna(subset=['lnrd']).code})
def line(m, k): return f"{m.params[k]:+.3f} (se {m.bse[k]:.3f}, p={m.pvalues[k]:.3f})"
print(f"Sample: {d.code.nunique()} firms, {len(d)} obs, 2014-2022; exposure available e_nev: {d.dropna(subset=['e_nev']).code.nunique()}\n")

print("== A. Phase-split DiD (base 2014-2018). Outcomes: ln R&D | ln revenue | ln(R&D/rev) ==")
for v in ['z_e_nev', 'hi', 'z_e_grant', 'z_e_comp']:
    s = d.dropna(subset=[v]); row = []
    for yv in ['lnrd', 'lnrev', 'int']:
        m = fit(s.dropna(subset=[yv]).assign(lnrd=lambda t: t[yv]), f"lnrd~{v}:p1+{v}:p2+{CT}"); row.append(f"{yv}: 19-20 {m.params[f'{v}:p1']:+.3f}(p={m.pvalues[f'{v}:p1']:.2f}) 21-22 {m.params[f'{v}:p2']:+.3f}(p={m.pvalues[f'{v}:p2']:.3f})")
    print(f"{v:10s} n_firms={s.code.nunique():3d} | " + " | ".join(row))

print("\n== B. Event study on ln R&D (base 2018), z_e_nev, joint pre-trend test ==")
for v in ['z_e_nev', 'hi', 'z_e_grant']:
    s = d.dropna(subset=[v]).copy(); ys = [y for y in range(2014, 2023) if y != 2018]
    for y in ys: s[f"e{y}"] = s[v] * (s.year == y)
    m = fit(s, "lnrd~" + "+".join(f"e{y}" for y in ys) + "+" + CT)
    pre = [f"e{y}" for y in ys if y < 2018]; pv = float(m.wald_test(", ".join(f"{k}=0" for k in pre), scalar=True).pvalue)
    print(v, ' '.join(f"{y}:{m.params[f'e{y}']:+.2f}({m.pvalues[f'e{y}']:.2f})" for y in ys), f"| pre-trend joint p={pv:.3f}")

print("\n== C. Subsamples (z_e_nev, ln R&D): chain position, excluding vehicle makers, top-5 exposure ==")
s0 = d.dropna(subset=['z_e_nev'])
for lab, s in [('Upstream', s0[s0.pos.str.startswith('Up')]), ('Midstream_Component', s0[s0.pos == 'Midstream_Component']), ('Downstream', s0[s0.pos.str.startswith('Down')]),
               ('excl. vehicle makers', s0[~s0.veh]), ('excl. top-5 exposure', s0[~s0.code.isin(base.e_nev.nlargest(5).index)])]:
    m = fit(s, f"lnrd~z_e_nev:p1+z_e_nev:p2+l_lnta+l_roa+l_lev+C(code)+C(year)" if lab in ('Upstream', 'Midstream_Component', 'Downstream') else f"lnrd~z_e_nev:p1+z_e_nev:p2+{CT}")
    print(f"{lab:22s} firms={s.code.nunique():3d} 19-20 {line(m, 'z_e_nev:p1')} | 21-22 {line(m, 'z_e_nev:p2')}")

print("\n== D. Inference: wild cluster bootstrap and permutation placebo for 2021-22 (z_e_nev, ln R&D) ==")
s = s0.copy(); f0 = f"lnrd~z_e_nev:p1+z_e_nev:p2+{CT}"; f1 = f"lnrd~z_e_nev:p1+{CT}"
b = fit(s, f0).params['z_e_nev:p2']; r = smf.ols(f1, s).fit(); rng = np.random.default_rng(7); codes = s.code.unique(); bs = []
for _ in range(399):
    w = pd.Series(rng.choice([-1., 1.], len(codes)), index=codes); bs.append(smf.ols(f0, s.assign(lnrd=r.fittedvalues + r.resid * s.code.map(w).values)).fit().params['z_e_nev:p2'])
print(f"wild bootstrap p = {(np.abs(bs) >= abs(b)).mean():.3f}")
ex = s.drop_duplicates('code').set_index('code').z_e_nev; ps = s.drop_duplicates('code').set_index('code').pos; bs = []
for _ in range(399):
    perm = ex.groupby(ps).transform(lambda v: rng.permutation(v.values)); bs.append(smf.ols(f"lnrd~xp:p1+xp:p2+{CT}", s.assign(xp=s.code.map(perm))).fit().params['xp:p2'])
print(f"permutation placebo within chain position (actual {b:+.3f}): p = {(np.abs(bs) >= abs(b)).mean():.3f}")
for fy in [2016, 2017, 2018]:
    q = s[s.year <= 2018].assign(fk=lambda t: (t.year >= fy).astype(int)); m = fit(q, f"lnrd~z_e_nev:fk+l_lnta+l_roa+l_lev+C(code)+C(year)"); print(f"fake policy year {fy} (pre-period only): {line(m, 'z_e_nev:fk')}")

print("\n== E. Trend-break test: exposure x t (pre-slope) and exposure x max(t-2018,0) (slope change after withdrawal begins) ==")
for v in ['z_e_nev', 'hi', 'z_e_grant']:
    s = d.dropna(subset=[v]).copy(); s['t'] = s.year - 2018; s['tp'] = s.t.clip(lower=0)
    m = fit(s, f"lnrd~{v}:t+{v}:tp+l_lnta+l_roa+l_lev+C(code)+C(pos):C(year)")
    print(f"{v:10s} pre-slope {line(m, f'{v}:t')} | change after 2018 {line(m, f'{v}:tp')}")
