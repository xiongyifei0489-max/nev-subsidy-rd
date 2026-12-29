import pandas as pd, numpy as np, statsmodels.formula.api as smf, warnings
warnings.filterwarnings('ignore')
p = pd.read_csv('panel.csv', dtype={'code': str}); sh = pd.read_csv('nev_share_v2.csv', dtype={'code': str}).set_index('code')
x = p.code.map(sh.strict).fillna(0); p['x'] = (x - x.mean()) / x.std(); p['hi'] = (x > .1).astype(int)
p['post'] = (p.year >= 2019).astype(int)
p['lag18'] = p.code.map(p[p.year == 2018].set_index('code').lnratio)
CT = "ln_size+roa+lev+C(code)+C(year)"
for v in ['x', 'hi']:
    ys = [2017, 2019, 2020, 2021, 2022]
    for y in ys: p[f"e{y}"] = p[v] * (p.year == y)
    m = smf.ols("lnratio~" + "+".join(f"e{y}" for y in ys) + f"+{CT}", p).fit(cov_type='cluster', cov_kwds={'groups': p.code})
    print(v, {y: (round(m.params[f"e{y}"], 3), round(m.pvalues[f"e{y}"], 3)) for y in ys})
# control for the 2018 R&D level interacted with year (guards against mean reversion)
for v in ['x', 'hi']:
    m = smf.ols(f"lnratio~{v}:post+lag18:C(year)+{CT}", p[p.year != 2018]).fit(cov_type='cluster', cov_kwds={'groups': p[p.year != 2018].code})
    print(f"{v}:post with lag18 x year, excl 2018: {m.params[f'{v}:post']:+.3f} p={m.pvalues[f'{v}:post']:.3f}")
# firm-specific linear trends are not identifiable with 2 pre-years; instead compare 2017->2018 change by exposure
d = p.pivot(index='code', columns='year', values='lnratio'); d['d1718'] = d[2018] - d[2017]; d['x'] = sh.strict.reindex(d.index).fillna(0)
print('corr(exposure, 2017->2018 change in lnratio):', round(d[['d1718', 'x']].corr().iloc[0, 1], 3))
print('mean lnratio 2018 high vs low exposure:', p[(p.year==2018)].groupby('hi').lnratio.mean().round(3).to_dict())
