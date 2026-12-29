"""Does R&D move or shrink? R&D personnel, R&D staff share, and capitalisation rate, by pre-determined NEV exposure.
Same design as final_regress.py (firm FE + chain-position x year FE, firm-clustered SEs)."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
warnings.filterwarnings('ignore')
f = pd.read_csv('fin_long.csv', dtype={'code': str}); mix = pd.read_csv('rd_mix.csv', dtype={'code': str})[['code', 'year', 'rd_staff', 'staff', 'rd_exp']]
ind = pd.read_csv('indicators.csv', dtype={'code': str}).set_index('code')
f = f.merge(mix, on=['code', 'year'], how='left').sort_values(['code', 'year'])
f['lnrd'] = np.log(f.rd.where(f.rd > 0)); f['lnstaff_rd'] = np.log(f.rd_staff.where(f.rd_staff > 0)); f['lnstaff'] = np.log(f.staff.where(f.staff > 0))
f['rdshare'] = f.rd_staff / f.staff; f['cap'] = (1 - f.rd_exp / f.rd).where((f.rd > 0) & f.rd_exp.notna()).clip(0, 1)
f['rd_per_staff'] = np.log((f.rd / f.rd_staff).where(f.rd_staff > 0))  # R&D spend per R&D employee
f['lnta'] = np.log(f.ta); f['roa'] = f.np_ / f.ta; f['lev'] = f.tl / f.ta
for c in ['lnta', 'roa', 'lev']: f['l_' + c] = f.groupby('code')[c].shift(1)
d = f.merge(ind[['pos', 'e_nev', 'e_grant', 'e_comp']], left_on='code', right_index=True)
d['pos'] = d.pos.astype(str); d = d[d.year.between(2015, 2022) & d.l_lnta.notna()].copy()
z = lambda s: (s - s.mean()) / s.std(); base = d.drop_duplicates('code').set_index('code')
for v in ['e_nev', 'e_comp']: d['z_' + v] = d.code.map(z(base[v]))
d['hi'] = (d.e_nev > .1).astype(float).where(d.e_nev.notna()); d['p1'] = d.year.isin([2019, 2020]).astype(int); d['p2'] = (d.year >= 2021).astype(int)
CT = "l_lnta+l_roa+l_lev+C(code)+C(pos):C(year)"
def fit(s, y, rhs): t = s.dropna(subset=[y]); return smf.ols(f"{y}~{rhs}+{CT}", t).fit(cov_type='cluster', cov_kwds={'groups': t.code}), t.code.nunique()
print("== Phase-split DiD (base 2015-2018), pre-determined exposure ==")
for y, lab in [('lnrd', 'ln R&D spend'), ('lnstaff_rd', 'ln R&D personnel'), ('lnstaff', 'ln total employees'), ('rdshare', 'R&D staff share'), ('rd_per_staff', 'ln R&D spend per R&D employee')]:
    for v in ['z_e_nev', 'hi', 'z_e_comp']:
        s = d.dropna(subset=[v]); m, n = fit(s, y, f"{v}:p1+{v}:p2")
        print(f"{lab:30s} {v:8s} n={n:3d} 19-20 {m.params[f'{v}:p1']:+.3f}(p={m.pvalues[f'{v}:p1']:.2f}) 21-22 {m.params[f'{v}:p2']:+.3f}(p={m.pvalues[f'{v}:p2']:.3f})")
print("\n== Capitalisation rate (available 2017-2022 only: 2 pre years) ==")
c = d[d.year >= 2017]
for v in ['z_e_nev', 'hi']:
    s = c.dropna(subset=[v]); m, n = fit(s, 'cap', f"{v}:p1+{v}:p2"); print(f"cap rate {v:8s} n={n} 19-20 {m.params[f'{v}:p1']:+.3f}(p={m.pvalues[f'{v}:p1']:.2f}) 21-22 {m.params[f'{v}:p2']:+.3f}(p={m.pvalues[f'{v}:p2']:.3f})")
print("mean capitalisation rate by year, high (>10%) vs others:")
print(c.dropna(subset=['hi']).groupby(['year', 'hi']).cap.mean().unstack().round(3).to_string())
print("\nmean R&D staff share and ln R&D personnel by year, high vs others:")
x = d.dropna(subset=['hi']); print(x.groupby(['year', 'hi'])[['rdshare', 'lnstaff_rd']].mean().unstack().round(3).to_string())
print("\n== Event study on ln R&D personnel (base 2018), z_e_nev ==")
s = d.dropna(subset=['z_e_nev']).copy(); ys = [y for y in range(2015, 2023) if y != 2018]
for y in ys: s[f"e{y}"] = s.z_e_nev * (s.year == y)
m, n = fit(s, 'lnstaff_rd', "+".join(f"e{y}" for y in ys)); print(' '.join(f"{y}:{m.params[f'e{y}']:+.2f}({m.pvalues[f'e{y}']:.2f})" for y in ys))
