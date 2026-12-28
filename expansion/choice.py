"""Discrete R&D-tier choice (logit) and counterfactual: subsidy phase-out removed."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
p = pd.read_csv('panel.csv', dtype={'code': str}); p['post'] = (p.year >= 2019).astype(int)
p['ri'] = p.rd / p.rev
p['hi'] = (p.ri > p.groupby(['pos', 'year']).ri.transform('median')).astype(int)
pre = p[p.year == 2018].set_index('code'); x = pre.nev_share18.fillna(0)
p['xnev'] = p.code.map((x - x.mean()) / x.std()); p['mid'] = p.pos.str.startswith('Mid').astype(int)
print(p.groupby('year').hi.mean().round(3).to_dict())
f = "hi~xnev:post+mid:post+xnev:mid:post+ln_size+roa+lev+C(pos)+C(year)"
m = smf.logit(f, p).fit(disp=0, cov_type='cluster', cov_kwds={'groups': p.code})
print(m.summary().tables[1])
for k in ['xnev:post', 'mid:post', 'xnev:mid:post']: print(k, round(m.params[k], 3), round(m.pvalues[k], 3))
q = p[p.post == 1]; c = q.copy(); c['post'] = 0
a0 = m.predict(q).mean(); a1 = m.predict(c).mean()
print(f"post-period high-R&D share: fitted {a0:.3f}, no-phase-out counterfactual {a1:.3f}, diff {a0-a1:+.3f}")
for g, d in [('NEV share>30%', q[q.nev_share18 > .3]), ('Midstream', q[q.mid == 1]), ('Other', q[q.mid == 0])]:
    c = d.copy(); c['post'] = 0; print(f"{g:14s} n={d.code.nunique():3d} actual {d.hi.mean():.3f} fitted {m.predict(d).mean():.3f} cf {m.predict(c).mean():.3f}")
