"""Wild cluster bootstrap (Rademacher, null imposed) and leave-out checks for the x_nev exposure."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
p = pd.read_csv('panel.csv', dtype={'code': str}); p['post'] = (p.year >= 2019).astype(int)
z = lambda s: (s - s.mean()) / s.std()
pre = p[p.year == 2018].set_index('code')
p['xnev'] = p.code.map(z(pre.nev_share18.fillna(0)))
p['chain'] = p.pos.str.split('_').str[0]
CT = "ln_size+roa+lev+C(code)+C(year)"

def wild(df, reps=999, seed=1):
    df = df.copy()
    full = smf.ols(f"lnratio~xnev:post+{CT}", df).fit(cov_type='cluster', cov_kwds={'groups': df.code})
    b = full.params['xnev:post']
    r = smf.ols(f"lnratio~{CT}", df).fit(); fit, res = r.fittedvalues, r.resid
    rng = np.random.default_rng(seed); codes = df.code.unique(); bs = []
    for _ in range(reps):
        w = pd.Series(rng.choice([-1., 1.], len(codes)), index=codes)
        df['yy'] = fit + res * df.code.map(w).values
        bs.append(smf.ols(f"yy~xnev:post+{CT}", df).fit().params['xnev:post'])
    return b, full.bse['xnev:post'], float((np.abs(bs) >= abs(b)).mean())

for tag, d in [('all', p), ('Midstream', p[p.chain == 'Midstream']), ('Upstream', p[p.chain == 'Upstream'])]:
    b, se, pv = wild(d); print(f"{tag:10s} xnev x post {b:+.3f} ({se:.3f}) wild-p={pv:.3f} firms={d.code.nunique()}")
top = pre.nev_share18.fillna(0).nlargest(5).index
d = p[~p.code.isin(top)]
m = smf.ols(f"lnratio~xnev:post+{CT}", d).fit(cov_type='cluster', cov_kwds={'groups': d.code})
print(f"drop top-5 NEV share: {m.params['xnev:post']:+.3f} ({m.bse['xnev:post']:.3f}) p={m.pvalues['xnev:post']:.3f}")
mm = p[p.chain == 'Midstream']
for sub, g in mm.groupby(mm.pos):
    m = smf.ols(f"lnratio~xnev:post+{CT}", g).fit(cov_type='cluster', cov_kwds={'groups': g.code})
    print(f"{sub:22s} {m.params['xnev:post']:+.3f} ({m.bse['xnev:post']:.3f}) p={m.pvalues['xnev:post']:.3f} firms={g.code.nunique()}")
