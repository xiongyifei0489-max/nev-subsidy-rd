"""Cleaner NEV exposure from audited 2018 segments + placebo tests."""
import re, numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
warnings.filterwarnings('ignore')
STRICT = r"新能源(汽车|车|客车|物流)|电动(汽车|车|客车|大巴|化)|纯电|动力电池|锂电|锂离子|锂电池|正极|负极|隔膜|电解液|电池材料|电池组|电池系统|电池包|充电|驱动电机|电机及驱动|电机驱动|电控|电驱|氢燃料"
BROAD = STRICT + r"|锂|钴|镍|石墨|三元|磷酸铁|电池|车用电机|电机"
NOT = r"铅酸|太阳能|光伏|手机|消费"
s = pd.read_csv('segments2018.csv', dtype={'code': str})
def share(pat):
    hit = s.主营构成.str.contains(pat, na=False) & ~s.主营构成.str.contains(NOT, na=False)
    return (s.assign(h=s.主营收入 * hit).groupby('code').h.sum() / s.groupby('code').主营收入.sum())
sh = pd.DataFrame({'strict': share(STRICT), 'broad': share(BROAD)})
print('firms with strict>0:', (sh.strict > 0).sum(), ' >10%:', (sh.strict > .1).sum(), ' >30%:', (sh.strict > .3).sum(),
      '| broad>0:', (sh.broad > 0).sum(), ' >30%:', (sh.broad > .3).sum())
sh.to_csv('nev_share_v2.csv')

p = pd.read_csv('panel.csv', dtype={'code': str}); print('years:', sorted(p.year.unique()), p.groupby('year').size().to_dict())
p['post'] = (p.year >= 2019).astype(int); p['chain'] = p.pos.str.split('_').str[0]
CT = "ln_size+roa+lev+C(code)+C(year)"
def fit(d, x, post='post'):
    m = smf.ols(f"lnratio~{x}:{post}+{CT}", d).fit(cov_type='cluster', cov_kwds={'groups': d.code})
    k = f"{x}:{post}"; return m.params[k], m.bse[k], m.pvalues[k]
res = {}
for v in ['strict', 'broad']:
    x = p.code.map(sh[v]).fillna(0); p['x_' + v] = (x - x.mean()) / x.std(); p['hi_' + v] = (x > .1).astype(int)
for v in ['strict', 'broad']:
    for tag, d in [('all', p), ('Midstream', p[p.chain == 'Midstream']), ('Upstream', p[p.chain == 'Upstream']), ('Downstream', p[p.chain == 'Downstream'])]:
        b, se, pv = fit(d, 'x_' + v); print(f"[{v}] {tag:10s} cont {b:+.3f} ({se:.3f}) p={pv:.3f} | ", end='')
        b, se, pv = fit(d, 'hi_' + v); print(f"dummy(>10%) {b:+.3f} ({se:.3f}) p={pv:.3f}  treated firms={d[d.year==2018].hi_%s.sum() if False else d.drop_duplicates('code')['hi_'+v].sum()}")

# Placebo 1: fake policy years inside the pre-period / shifted
for fy in [2018, 2020, 2021]:
    d = p.copy(); d['fake'] = (d.year >= fy).astype(int)
    b, se, pv = fit(d, 'x_strict', 'fake'); print(f"placebo fake post>={fy}: {b:+.3f} ({se:.3f}) p={pv:.3f}")
# Placebo 2: permute exposure across firms (keep distribution), 1000 draws
rng = np.random.default_rng(0); codes = p.code.unique(); base = fit(p, 'x_strict')[0]; draws = []
ex = p.drop_duplicates('code').set_index('code').x_strict
for _ in range(500):
    perm = pd.Series(rng.permutation(ex.values), index=ex.index); d = p.assign(xp=p.code.map(perm))
    draws.append(smf.ols(f"lnratio~xp:post+{CT}", d).fit().params['xp:post'])
draws = np.array(draws); print(f"permutation placebo: actual {base:+.3f}; perm mean {draws.mean():+.3f} sd {draws.std():.3f}; two-sided p={(np.abs(draws)>=abs(base)).mean():.3f}")
# Placebo 3: permutation within chain group
draws = []
for _ in range(500):
    perm = ex.groupby(p.drop_duplicates('code').set_index('code').chain).transform(lambda v: rng.permutation(v.values))
    d = p.assign(xp=p.code.map(perm)); draws.append(smf.ols(f"lnratio~xp:post+{CT}", d).fit().params['xp:post'])
draws = np.array(draws); print(f"within-chain permutation: two-sided p={(np.abs(draws)>=abs(base)).mean():.3f}")
