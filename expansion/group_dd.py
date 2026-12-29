"""Stratified DID: how to split high/low exposure. Compares grouping rules and a contaminated (R&D-in-index) PCA."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
warnings.filterwarnings('ignore')
f = pd.read_csv('fin_long.csv', dtype={'code': str}); ind = pd.read_csv('indicators.csv', dtype={'code': str}).set_index('code')
f = f.sort_values(['code', 'year']); f['lnrd'] = np.log(f.rd.where(f.rd > 0)); f['lnrev'] = np.log(f.rev.where(f.rev > 0)); f['int'] = f.lnrd - f.lnrev
f['lnta'] = np.log(f.ta); f['roa'] = f.np_ / f.ta; f['lev'] = f.tl / f.ta
for c in ['lnta', 'roa', 'lev']: f['l_' + c] = f.groupby('code')[c].shift(1)
# contaminated index: add pre-period R&D intensity (the original coursework's construction)
pre = f[f.year.between(2016, 2018)].groupby('code').apply(lambda g: (g.rd / g.rev).mean())
ind['e_rd'] = pre
d = f.merge(ind[['pos', 'e_nev', 'e_grant', 'e_comp', 'e_rd']], left_on='code', right_index=True)
d = d[d.year.between(2014, 2022) & d.lnrd.notna() & d.l_lnta.notna()].copy(); d['pos'] = d.pos.astype(str)
d['post'] = (d.year >= 2019).astype(int)
for c_ in ['l_lnta', 'l_roa', 'l_lev']: d[c_] = (d[c_] - d[c_].mean()) / d[c_].std()
b = d.drop_duplicates('code').set_index('code')
X = b[['e_nev', 'e_grant', 'e_rd']].dropna(); Z = (X - X.mean()) / X.std()
w, v = np.linalg.eigh(np.cov(Z.T.values)); pc = Z.values @ v[:, -1]
if v[:, -1][2] < 0: pc = -pc
b['e_pca_rd'] = pd.Series(pc, index=X.index); d['e_pca_rd'] = d.code.map(b.e_pca_rd)
def grp3(s, lab):  # terciles
    return pd.qcut(s.rank(method='first'), 3, labels=['low', 'mid', 'high']).astype(str)
rules = {}
rules['A e_nev: 0 / (0,10%] / >10% (natural breaks)'] = ('e_nev', lambda s: pd.cut(s, [-1, 0, .10, 2], labels=['low', 'mid', 'high']).astype(str))
rules['B e_comp (no-R&D PCA) terciles'] = ('e_comp', lambda s: grp3(s, 'c'))
rules['C e_grant terciles'] = ('e_grant', lambda s: grp3(s, 'g'))
rules['D PCA incl. R&D intensity terciles (contaminated)'] = ('e_pca_rd', lambda s: grp3(s, 'r'))
CT = "l_lnta+l_roa+l_lev+C(code)+C(pos):C(year)"
def did(df, y):
    s = df.dropna(subset=[y]); m = smf.ols(f"{y}~post+{CT}", s).fit(cov_type='cluster', cov_kwds={'groups': s.code}); return m.params['post'], m.pvalues['post'], s.code.nunique()
def did_nofe(df, y):  # within a group chain x year FE is not identified for post; use year FE
    s = df.dropna(subset=[y]); m = smf.ols(f"{y}~post+l_lnta+l_roa+l_lev+C(code)", s).fit(cov_type='cluster', cov_kwds={'groups': s.code}); return m.params['post'], m.pvalues['post'], s.code.nunique()
print("Stratified DID: coefficient on Post(>=2019) within each group (firm FE, controls; no year FE so it is a raw within-group pre/post change)")
for name, (col, fn) in rules.items():
    bb = b.dropna(subset=[col]).copy(); bb['g'] = fn(bb[col]); d['g'] = d.code.map(bb.g)
    print(f"\n{name}")
    for y, lab in [('lnrd', 'ln R&D'), ('lnrev', 'ln revenue'), ('int', 'ln R&D/rev')]:
        row = []
        for g in ['low', 'mid', 'high']:
            s = d[d.g == g]
            if s.code.nunique() < 5: row.append(f"{g}: n/a"); continue
            c, p, n = did_nofe(s, y); row.append(f"{g}(n={n}) {c:+.3f}(p={p:.2f})")
        print(f"  {lab:11s} " + " | ".join(row))
    # pooled test of high vs low difference with chain x year FE
    s = d[d.g.isin(['low', 'high'])].copy(); s['hi'] = (s.g == 'high').astype(int)
    for y, lab in [('lnrd', 'ln R&D'), ('int', 'ln R&D/rev')]:
        t = s.dropna(subset=[y]); t = t.replace([np.inf, -np.inf], np.nan).dropna(subset=['l_lnta', 'l_roa', 'l_lev']); m = smf.ols(f"{y}~hi:post+{CT}", t).fit(method='qr', cov_type='cluster', cov_kwds={'groups': t.code})
        print(f"  high-vs-low difference in post change, {lab}: {m.params['hi:post']:+.3f} (p={m.pvalues['hi:post']:.3f}); trend check below")
    s['t'] = s.year - 2018
    t = s.dropna(subset=['lnrd']); m = smf.ols(f"lnrd~hi:t:(year<2019)+hi:post+{CT}".replace(':(year<2019)', ''), t).fit()
    pre = t[t.year <= 2018]; m2 = smf.ols(f"lnrd~hi:t+l_lnta+l_roa+l_lev+C(code)+C(year)", pre).fit(cov_type='cluster', cov_kwds={'groups': pre.code})
    print(f"  pre-period differential trend (hi x t, 2014-18): {m2.params['hi:t']:+.3f} (p={m2.pvalues['hi:t']:.3f})")
print("\nGroup composition (rule A):")
bb = b.dropna(subset=['e_nev']).copy(); bb['g'] = rules['A e_nev: 0 / (0,10%] / >10% (natural breaks)'][1](bb.e_nev); print(pd.crosstab(bb.pos, bb.g))
