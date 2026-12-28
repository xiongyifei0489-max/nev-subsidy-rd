"""Main specs on the 2013-2022 window: late-phase-out DiD, subsamples, wild bootstrap, permutation placebo."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
warnings.filterwarnings('ignore')
rd = pd.read_csv('rd_em.csv', dtype={'code': str}); rev = pd.read_csv('rd_long.csv', dtype={'code': str})[['code', 'year', 'rev']]
sh = pd.read_csv('nev_share_v2.csv', dtype={'code': str}).set_index('code'); u = pd.read_csv('panel.csv', dtype={'code': str}).drop_duplicates('code').set_index('code')
d = rd.merge(rev, on=['code', 'year']); d['rev'] = pd.to_numeric(d.rev, errors='coerce'); d['rdexp'] = pd.to_numeric(d.rdexp, errors='coerce')
d = d[(d.rdexp > 0) & (d.rev > 0) & d.year.between(2013, 2022)].copy()
d['y'] = np.log(d.rdexp / d.rev); d['lnrd'] = np.log(d.rdexp); d['lnrev'] = np.log(d.rev)
for v in ['strict', 'broad']:
    x = d.code.map(sh[v]).fillna(0); d['x_' + v] = (x - x.mean()) / x.std()
d['hi'] = (d.code.map(sh.strict).fillna(0) > .1).astype(int)
d['chain'] = d.code.map(u.pos).str.split('_').str[0]
d['late'] = (d.year >= 2021).astype(int); d['mid_p'] = d.year.isin([2019, 2020]).astype(int)
def fit(df, f, k):
    m = smf.ols(f, df).fit(cov_type='cluster', cov_kwds={'groups': df.code}); return m.params[k], m.bse[k], m.pvalues[k]
FE = "+C(code)+C(year)"
print('== Phase-split DiD (base: 2013-2018) ==')
for v in ['x_strict', 'x_broad', 'hi']:
    m = smf.ols(f"y~{v}:mid_p+{v}:late+lnrev{FE}", d).fit(cov_type='cluster', cov_kwds={'groups': d.code})
    print(f"{v:9s} 2019-20 {m.params[f'{v}:mid_p']:+.3f} (p={m.pvalues[f'{v}:mid_p']:.3f}) | 2021-22 {m.params[f'{v}:late']:+.3f} (p={m.pvalues[f'{v}:late']:.3f})")
print('== By chain position, x_strict ==')
for c in ['Upstream', 'Midstream', 'Downstream']:
    s = d[d.chain == c]; m = smf.ols(f"y~x_strict:mid_p+x_strict:late+lnrev{FE}", s).fit(cov_type='cluster', cov_kwds={'groups': s.code})
    print(f"{c:10s} firms={s.code.nunique():3d} 2019-20 {m.params['x_strict:mid_p']:+.3f} (p={m.pvalues['x_strict:mid_p']:.3f}) 2021-22 {m.params['x_strict:late']:+.3f} (p={m.pvalues['x_strict:late']:.3f})")
print('== Alternative outcome: ln R&D level ==')
m = smf.ols(f"lnrd~x_strict:late+x_strict:mid_p+lnrev{FE}", d).fit(cov_type='cluster', cov_kwds={'groups': d.code})
print(f"2021-22 {m.params['x_strict:late']:+.3f} (p={m.pvalues['x_strict:late']:.3f})")
print('== Drop 2022 / drop top-5 exposure / balanced firms (all 2013-22) ==')
b, se, p = fit(d[d.year <= 2021], f"y~x_strict:late+x_strict:mid_p+lnrev{FE}", 'x_strict:late'); print(f"drop 2022: 2021 only {b:+.3f} (p={p:.3f})")
top = sh.strict.nlargest(5).index; b, se, p = fit(d[~d.code.isin(top)], f"y~x_strict:late+x_strict:mid_p+lnrev{FE}", 'x_strict:late'); print(f"drop top-5: {b:+.3f} (p={p:.3f})")
bal = d.groupby('code').year.nunique(); bal = bal[bal == 10].index; b, se, p = fit(d[d.code.isin(bal)], f"y~x_strict:late+x_strict:mid_p+lnrev{FE}", 'x_strict:late'); print(f"balanced {len(bal)} firms: {b:+.3f} (p={p:.3f})")
print('== Wild cluster bootstrap & permutation for 2021-22 coefficient (x_strict) ==')
f0 = f"y~x_strict:late+x_strict:mid_p+lnrev{FE}"; f1 = f"y~x_strict:mid_p+lnrev{FE}"
b = fit(d, f0, 'x_strict:late')[0]; r = smf.ols(f1, d).fit(); rng = np.random.default_rng(1); codes = d.code.unique(); bs = []
for _ in range(499):
    w = pd.Series(rng.choice([-1., 1.], len(codes)), index=codes); dd = d.assign(y=r.fittedvalues + r.resid * d.code.map(w).values)
    bs.append(smf.ols(f0, dd).fit().params['x_strict:late'])
print(f"wild bootstrap p = {(np.abs(bs) >= abs(b)).mean():.3f}")
ex = d.drop_duplicates('code').set_index('code').x_strict; bs = []
for _ in range(499):
    perm = pd.Series(rng.permutation(ex.values), index=ex.index); dd = d.assign(xp=d.code.map(perm))
    bs.append(smf.ols(f"y~xp:late+xp:mid_p+lnrev{FE}", dd).fit().params['xp:late'])
print(f"permutation placebo (actual {b:+.3f}): p = {(np.abs(bs) >= abs(b)).mean():.3f}")
print('== Denominator check: which side drives the ratio? (no size control) ==')
for yv, lab in [('y', 'ln(R&D/rev)'), ('lnrd', 'ln R&D'), ('lnrev', 'ln revenue')]:
    for v in ['x_strict', 'hi']:
        m = smf.ols(f"{yv}~{v}:mid_p+{v}:late{FE}", d).fit(cov_type='cluster', cov_kwds={'groups': d.code})
        print(f"{lab:12s} {v:9s} 2019-20 {m.params[f'{v}:mid_p']:+.3f} (p={m.pvalues[f'{v}:mid_p']:.3f}) | 2021-22 {m.params[f'{v}:late']:+.3f} (p={m.pvalues[f'{v}:late']:.3f})")
