"""Extra tables for the long paper: descriptives, group means, event-study figure, heterogeneity, robustness variants."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS']; plt.rcParams['axes.unicode_minus'] = False
f = pd.read_csv('fin_long.csv', dtype={'code': str}); ind = pd.read_csv('indicators.csv', dtype={'code': str}).set_index('code')
f = f.sort_values(['code', 'year']); f['lnrd'] = np.log(f.rd.where(f.rd > 0)); f['lnrev'] = np.log(f.rev.where(f.rev > 0)); f['int'] = f.lnrd - f.lnrev
f['lnta'] = np.log(f.ta); f['roa'] = f.np_ / f.ta; f['lev'] = f.tl / f.ta; f['rdi'] = f.rd / f.rev
for c in ['lnta', 'roa', 'lev']: f['l_' + c] = f.groupby('code')[c].shift(1)
d = f.merge(ind[['pos', 'e_nev', 'e_grant', 'e_comp']], left_on='code', right_index=True)
d = d[d.year.between(2014, 2022) & d.lnrd.notna() & d.l_lnta.notna()].copy(); d['pos'] = d.pos.astype(str)
z = lambda s: (s - s.mean()) / s.std(); base = d.drop_duplicates('code').set_index('code')
for v in ['e_nev', 'e_grant', 'e_comp']: d['z_' + v] = d.code.map(z(base[v]))
d['hi'] = (d.e_nev > .1).astype(float).where(d.e_nev.notna()); d['p1'] = d.year.isin([2019, 2020]).astype(int); d['p2'] = (d.year >= 2021).astype(int)
CT = "l_lnta+l_roa+l_lev+C(code)+C(pos):C(year)"
def fit(df, f_): return smf.ols(f_, df).fit(cov_type='cluster', cov_kwds={'groups': df.code})
def cell(m, k): return f"{m.params[k]:+.3f} (p={m.pvalues[k]:.3f})"

print("== T1. Sample by chain position ==")
t1 = base.groupby('pos').agg(firms=('pos', 'size'), e_nev=('e_nev', 'mean'), e_nev_n=('e_nev', 'count'), e_grant=('e_grant', 'mean')); print(t1.round(3).to_string())
print("\n== T2. Descriptive statistics (firm-years, 2014-2022) ==")
d['rd_yi'] = d.rd / 1e8; d['rev_yi'] = d.rev / 1e8; d['ta_yi'] = d.ta / 1e8
print(d[['rd_yi', 'rev_yi', 'ta_yi', 'lnrd', 'lnrev', 'rdi', 'roa', 'lev']].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].round(3).to_string())
print("\nExposure (firm level):"); print(base[['e_nev', 'e_grant', 'e_comp']].describe().T[['count', 'mean', 'std', 'min', '50%', 'max']].round(3).to_string())
print("\ncorr:"); print(base[['e_nev', 'e_grant', 'e_comp']].corr().round(3).to_string())

print("\n== T3. Group means: e_nev>10% vs <=10% (ln R&D, ln revenue, R&D/revenue %), by year ==")
g = d.dropna(subset=['hi']).groupby(['year', 'hi']).agg(lnrd=('lnrd', 'mean'), lnrev=('lnrev', 'mean'), rdi=('rdi', lambda s: 100 * s.median()), n=('code', 'nunique')).unstack('hi').round(3); print(g.to_string())
print("\n== T4. Pre/post raw change (2016-18 avg vs 2021-22 avg), by group ==")
d['per'] = np.where(d.year.between(2016, 2018), 'pre', np.where(d.year >= 2021, 'late', None))
t4 = d.dropna(subset=['hi', 'per']).groupby(['hi', 'per'])[['lnrd', 'lnrev']].mean().unstack('per'); t4[('dRD', '')] = t4[('lnrd', 'late')] - t4[('lnrd', 'pre')]; t4[('dRev', '')] = t4[('lnrev', 'late')] - t4[('lnrev', 'pre')]; print(t4.round(3).to_string())

print("\n== F1. Event-study figure data (z_e_nev and hi) ==")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, v, lab in zip(axs, ['z_e_nev', 'hi'], ['连续暴露度(标准化 e_nev)', '高暴露虚拟变量(e_nev>10%)']):
    s = d.dropna(subset=[v]).copy(); ys = [y for y in range(2014, 2023) if y != 2018]
    for y in ys: s[f"e{y}"] = s[v] * (s.year == y)
    m = fit(s, "lnrd~" + "+".join(f"e{y}" for y in ys) + "+" + CT)
    b = [m.params[f'e{y}'] for y in ys]; ci = [1.96 * m.bse[f'e{y}'] for y in ys]
    ax.errorbar(ys, b, yerr=ci, fmt='o', capsize=3, color='C0'); ax.axhline(0, color='k', lw=.8); ax.axvline(2018.5, color='r', ls='--', lw=.8)
    ax.set_title(lab, fontsize=10); ax.set_xlabel('年份(基期 2018)'); ax.set_ylabel('对 ln 研发投入的系数')
    print(v, [f"{y}:{x:+.3f}" for y, x in zip(ys, b)])
plt.tight_layout(); plt.savefig('fig_event.png', dpi=200)

print("\n== T5. Alternative specifications, z_e_nev, ln R&D: 19-20 | 21-22 ==")
s0 = d.dropna(subset=['z_e_nev']).copy()
def run(lab, s, rhs=CT, v='z_e_nev'):
    m = fit(s, f"lnrd~{v}:p1+{v}:p2+{rhs}"); print(f"{lab:38s} firms={s.code.nunique():3d} obs={len(s):4d} | {cell(m, f'{v}:p1')} | {cell(m, f'{v}:p2')}")
run('baseline', s0)
run('year FE only (no pos x year)', s0, "l_lnta+l_roa+l_lev+C(code)+C(year)")
run('contemporaneous controls', s0.assign(l_lnta=s0.lnta, l_roa=s0.roa, l_lev=s0.lev))
run('balanced panel (9 years)', s0[s0.groupby('code').year.transform('nunique') == 9])
w = s0.copy(); w['lnrd'] = w.lnrd.clip(*w.lnrd.quantile([.01, .99])); run('winsorised ln R&D 1/99', w)
run('exposure winsorised at 95th pct', s0.assign(z_e_nev=s0.z_e_nev.clip(upper=s0.z_e_nev.quantile(.95))))
run('rank-transformed exposure', s0.assign(z_e_nev=s0.code.map(base.e_nev.rank(pct=True))))
run('firms with e_nev>0 only', s0[s0.e_nev > 0])
run('ex. 2020 (COVID)', s0[s0.year != 2020])
run('ex. loss-making (roa<0 in 2018)', s0[~s0.code.isin(d[(d.year == 2018) & (d.roa < 0)].code)])
run('e_comp (PCA)', d.dropna(subset=['z_e_comp']), v='z_e_comp')
run('hi (>10%)', d.dropna(subset=['hi']), v='hi')
run('hi (>5%)', d.dropna(subset=['e_nev']).assign(hi5=lambda t: (t.e_nev > .05).astype(float)), v='hi5')
run('hi (>20%)', d.dropna(subset=['e_nev']).assign(hi20=lambda t: (t.e_nev > .2).astype(float)), v='hi20')

print("\n== T6. Heterogeneity: z_e_nev x phase by size (2018 median assets) and by ownership proxy not available; size & profitability ==")
a18 = d[d.year == 2018].set_index('code'); med = a18.ta.median(); big = a18.index[a18.ta >= med]; s0['big'] = s0.code.isin(big)
YF="l_lnta+l_roa+l_lev+C(code)+C(year)"
run('large firms (>= median assets 2018)', s0[s0.big], YF); run('small firms', s0[~s0.big], YF)
r18 = a18.rdi.dropna(); hrd = r18.index[r18 >= r18.median()]
run('high R&D intensity 2018 (>= median)', s0[s0.code.isin(hrd)], YF); run('low R&D intensity 2018', s0[s0.code.isin(r18.index) & ~s0.code.isin(hrd)], YF)
print("\n== T7. Yearly DiD with revenue as outcome (event study for mechanism) ==")
s = d.dropna(subset=['z_e_nev']).copy(); ys = [y for y in range(2014, 2023) if y != 2018]
for y in ys: s[f"e{y}"] = s.z_e_nev * (s.year == y)
m = fit(s, "lnrev~" + "+".join(f"e{y}" for y in ys) + "+" + CT); print('ln revenue', ' '.join(f"{y}:{m.params[f'e{y}']:+.3f}({m.pvalues[f'e{y}']:.2f})" for y in ys))
