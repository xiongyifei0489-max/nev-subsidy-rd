"""Long-window (2013-2022) pre-trend test and event study with East Money 研发投入."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
warnings.filterwarnings('ignore')
rd = pd.read_csv('rd_em.csv', dtype={'code': str}); rev = pd.read_csv('rd_long.csv', dtype={'code': str})[['code', 'year', 'rev']]
sh = pd.read_csv('nev_share_v2.csv', dtype={'code': str}).set_index('code'); u = pd.read_csv('panel.csv', dtype={'code': str}).drop_duplicates('code').set_index('code')
d = rd.merge(rev, on=['code', 'year']); d['rev'] = pd.to_numeric(d.rev, errors='coerce'); d['rdexp'] = pd.to_numeric(d.rdexp, errors='coerce')
d = d[(d.rdexp > 0) & (d.rev > 0) & d.year.between(2013, 2022)].copy(); d['y'] = np.log(d.rdexp / d.rev)
x = d.code.map(sh.strict).fillna(0); d['x'] = (x - x.mean()) / x.std(); d['hi'] = (x > .1).astype(int); d['chain'] = d.code.map(u.pos).str.split('_').str[0]
print('obs', len(d), 'firms', d.code.nunique())
def run(v, df, label):
    ys = [y for y in range(2013, 2023) if y != 2018]
    for y in ys: df[f"e{y}"] = df[v] * (df.year == y)
    m = smf.ols("y~" + "+".join(f"e{y}" for y in ys) + "+C(code)+C(year)", df).fit(cov_type='cluster', cov_kwds={'groups': df.code})
    print(label, v, ' '.join(f"{y}:{m.params[f'e{y}']:+.3f}({m.pvalues[f'e{y}']:.2f})" for y in ys))
    pre = [f"e{y}" for y in ys if y < 2018]
    print('   joint pre-trend F-test p =', round(float(m.wald_test(" , ".join(f"{k}=0" for k in pre), scalar=True).pvalue), 3))
for v in ['x', 'hi']: run(v, d.copy(), 'ALL')
run('x', d[d.chain == 'Upstream'].copy(), 'UPSTREAM')
# DiD with pre-trend allowed: exposure x linear pre-trend
d['post'] = (d.year >= 2019).astype(int); d['t'] = d.year - 2018
for v in ['x', 'hi']:
    m = smf.ols(f"y~{v}:post+C(code)+C(year)", d).fit(cov_type='cluster', cov_kwds={'groups': d.code})
    m2 = smf.ols(f"y~{v}:post+{v}:t+C(code)+C(year)", d).fit(cov_type='cluster', cov_kwds={'groups': d.code})
    print(f"{v}: DiD {m.params[f'{v}:post']:+.3f} p={m.pvalues[f'{v}:post']:.3f} | with exposure x linear trend: post {m2.params[f'{v}:post']:+.3f} p={m2.pvalues[f'{v}:post']:.3f}, trend {m2.params[f'{v}:t']:+.3f} p={m2.pvalues[f'{v}:t']:.3f}")
# placebo: fake policy years inside pre-period only (<=2018 data)
pre = d[d.year <= 2018]
for fy in [2015, 2016, 2017]:
    q = pre.assign(f=(pre.year >= fy).astype(int)); m = smf.ols("y~x:f+C(code)+C(year)", q).fit(cov_type='cluster', cov_kwds={'groups': q.code})
    print(f"placebo (pre-period only) fake>={fy}: {m.params['x:f']:+.3f} p={m.pvalues['x:f']:.3f}")
