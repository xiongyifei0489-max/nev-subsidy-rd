"""Empirical sequence from the data plan: baseline continuous DiD, event study, alternative exposures, special-subsidy (not built), robustness, heterogeneity."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings
warnings.filterwarnings('ignore')
P = pd.read_csv('analysis_panel_final_v7.csv', dtype={'code': str})
P['int_'] = P.rd_intensity * 100
for v in ['e_grant', 'e_comp', 'e_comp_complete']:
    b = P.drop_duplicates('code')[v]; P['z_' + v] = (P[v] - b.mean()) / b.std()
P['hi'] = (P.grp == 'high').astype(float).where(P.has_nev); P['low'] = (P.grp == 'low').astype(float).where(P.has_nev)
P['veh'] = P.pos_clean.eq('Vehicle'); P['sales'] = P.nev_basis.eq('sales_volume')
base = P[P.pos_clean != 'Other'].dropna(subset=['ln_rd', 'l_ln_ta']).copy()  # 国机汽车 (auto trading, singleton chain class) excluded from regressions
nev = base[base.has_nev].copy()
CTRL1, CTRL2 = '+l_ln_ta', '+l_ln_ta+l_roa+l_lev'

def fit(df, y, rhs):
    import re as _re
    cols = [c for c in set(_re.findall(r'[A-Za-z_][A-Za-z_0-9]*', y + '~' + rhs)) if c in df.columns]
    d = df.dropna(subset=cols); return smf.ols(f'{y}~{rhs}', d).fit(cov_type='cluster', cov_kwds={'groups': d.code})
def cell(m, k): return f"{m.params[k]:+.3f}{'***' if m.pvalues[k]<.01 else '**' if m.pvalues[k]<.05 else '*' if m.pvalues[k]<.1 else ''} ({m.bse[k]:.3f}) p={m.pvalues[k]:.3f}"
print(f"Sample with e_nev: {nev.code.nunique()} firms, {len(nev)} obs (2015-2022 with lagged controls). Full candidate sample: {base.code.nunique()} firms, {len(base)} obs\n")

print("== 1. Baseline: Exposure(=10 x e_nev) x Post2019, firm FE + year FE, cluster by firm. Coefficient = per +10pp NEV share ==")
for y in ['ln_rd', 'ln_rev', 'int_']:
    for fe, lab in [('C(code)+C(year)', 'firm+year FE'), ('C(code)+C(pos_clean):C(year)', 'firm+pos x year FE')]:
        row = [('n/a (rank-deficient dummies)' if (c == '' and 'pos' in fe) else cell(fit(nev, y, f'Exposure:post{c}+{fe}'), 'Exposure:post')) for c in ['', CTRL1, CTRL2]]
        print(f"{y:7s} {lab:20s} no ctrl: {row[0]} | basic: {row[1]} | full: {row[2]}")

print("\n== 2. Event study (ln R&D, base 2018, firm+year FE, full controls); coefficient per +10pp ==")
for lab, s in [('all with e_nev', nev), ('excl. unrelated-flag firms', nev[nev.unrelated_flag == 0])]:
    s = s.copy(); ys = [y for y in range(2015, 2023) if y != 2018]
    for y in ys: s[f'e{y}'] = s.Exposure * (s.year == y)
    m = fit(s, 'ln_rd', '+'.join(f'e{y}' for y in ys) + CTRL2 + '+C(code)+C(year)')
    pre = [f'e{y}' for y in ys if y < 2018]; pv = float(m.wald_test(', '.join(f'{k}=0' for k in pre), scalar=True).pvalue)
    print(f"{lab:28s}", ' '.join(f"{y}:{m.params[f'e{y}']:+.3f}({m.pvalues[f'e{y}']:.2f})" for y in ys), f"| pre-trend joint p={pv:.3f}")

print("\n== 3. Alternative exposures (ln R&D, firm+year FE, full controls); z-scored => per 1 SD ==")
for lab, v, s in [('e_nev (z), 212', 'Z_e_nev', nev), ('e_grant (z), 253', 'z_e_grant', base), ('e_grant (z), 212', 'z_e_grant', nev),
                  ('e_comp original (z), 253', 'z_e_comp', base), ('e_comp_complete (z), 212', 'z_e_comp_complete', nev)]:
    s = s.copy()
    if v == 'Z_e_nev': b = P.drop_duplicates('code').e_nev; s['Z_e_nev'] = (s.e_nev - b.mean()) / b.std()
    m = fit(s, 'ln_rd', f'{v}:post{CTRL2}+C(code)+C(year)'); print(f"{lab:28s} {cell(m, f'{v}:post')}")
s = nev.copy(); b = P.drop_duplicates('code').e_nev; s['Z'] = (s.e_nev - b.mean()) / b.std()
m = fit(s, 'ln_rd', f'Z:post+z_e_grant:post{CTRL2}+C(code)+C(year)'); print('joint e_nev + e_grant (212)   e_nev', cell(m, 'Z:post'), '| e_grant', cell(m, 'z_e_grant:post'))
print('-- special-subsidy exposure e_NEVGrant (annual-report grant-detail lines, approximate; see build_v7.py) --')
bz = P.drop_duplicates('code')
for v in ['e_NEVGrant', 'e_comp_nevgrant']:
    P['z_' + v] = (P[v] - bz[v].mean()) / bz[v].std()
base = P[P.pos_clean != 'Other'].dropna(subset=['ln_rd', 'l_ln_ta']).copy(); nev = base[base.has_nev].copy()
ng = base[base.e_NEVGrant.notna()]
for lab, v, s in [('e_NEVGrant (z)', 'z_e_NEVGrant', ng), ('e_comp_nevgrant = PCA-3 (z)', 'z_e_comp_nevgrant', base)]:
    m = fit(s, 'ln_rd', f'{v}:post{CTRL2}+C(code)+C(year)'); print(f"{lab:28s} firms={s.dropna(subset=[v]).code.nunique()} {cell(m, f'{v}:post')}")
s = base.dropna(subset=['z_e_NEVGrant']).copy(); s['Z'] = (s.e_nev - bz.e_nev.mean()) / bz.e_nev.std()
m = fit(s.dropna(subset=['Z']), 'ln_rd', f'Z:post+z_e_NEVGrant:post{CTRL2}+C(code)+C(year)'); print('joint e_nev + e_NEVGrant      e_nev', cell(m, 'Z:post'), '| e_NEVGrant', cell(m, 'z_e_NEVGrant:post'))
for lab, v in [('e_NEVGrant>0 (any NEV grant line)', None)]:
    s = ng.copy(); s['any_g'] = (s.e_NEVGrant > 0).astype(float); m = fit(s, 'ln_rd', f'any_g:post{CTRL2}+C(code)+C(year)'); print(f"{lab:34s} share of firms={s.drop_duplicates('code').any_g.mean():.2f} {cell(m, 'any_g:post')}")

print("\n== 4. Robustness for Exposure x post (ln R&D, firm+year FE, full controls) ==")
R = [('baseline (post>=2019)', nev, 'post'), ('post>=2020', nev, 'post2020'), ('drop 2019, post>=2020', nev[nev.year != 2019], 'post2020'),
     ('exclude sales-volume (vehicle) firms', nev[~nev.sales], 'post'), ('exclude all vehicle makers', nev[~nev.veh], 'post'),
     ('exclude unrelated-flag firms', nev[nev.unrelated_flag == 0], 'post'), ('exclude top-5 exposure', nev[~nev.code.isin(nev.drop_duplicates('code').e_nev.nlargest(5).index.map(lambda i: nev.drop_duplicates('code').loc[i, 'code']))], 'post'),
     ('balanced panel (all 9 yrs of ln R&D)', nev[nev.code.map(nev.groupby('code').ln_rd.count()) >= 8], 'post')]
for lab, s, pv in R:
    m = fit(s, 'ln_rd', f'Exposure:{pv}{CTRL2}+C(code)+C(year)'); print(f"{lab:38s} firms={s.code.nunique():3d} {cell(m, f'Exposure:{pv}')}")
print('\n-- group dummies vs zero-exposure (ln R&D) --')
for lab, s in [('all', nev), ('excl. unrelated', nev[nev.unrelated_flag == 0])]:
    m = fit(s, 'ln_rd', f'hi:post+low:post{CTRL2}+C(code)+C(year)'); print(f"{lab:16s} high>10% vs zero: {cell(m, 'hi:post')} | low vs zero: {cell(m, 'low:post')}")

print("\n== 5. Heterogeneity by chain position (pos_clean) ==")
print('-- pos_clean x post on ALL candidate firms (ref = Component; ln R&D, firm+year FE) --')
bb = base.copy(); bb['pc'] = pd.Categorical(bb.pos_clean, ['Component', 'Battery', 'Material', 'Vehicle', 'Charging'])
m = fit(bb, 'ln_rd', f'C(pc):post{CTRL2}+C(code)+C(year)')
for k in m.params.index:
    if ':post' in k and 'Component' not in k: print(f"  {k.replace('C(pc)[T.', '').replace(']:post', ''):10s} {cell(m, k)}")
print('-- exposure distribution inside chain positions (firms with e_nev): high-exposure counts above; Exposure x post run only where >=8 high/low firms --')
for p in ['Battery', 'Material', 'Charging', 'Component', 'Vehicle']:
    s = nev[nev.pos_clean == p]; nh = s[s.Exposure > 1].code.nunique()
    if nh < 4: print(f"  {p:10s} firms={s.code.nunique():3d} high={nh} -> too few high-exposure firms, not estimated"); continue
    m = fit(s, 'ln_rd', f'Exposure:post{CTRL2}+C(code)+C(year)'); print(f"  {p:10s} firms={s.code.nunique():3d} high={nh} {cell(m, 'Exposure:post')}")
print('-- Exposure x post x Battery (triple) --')
s = nev.copy(); s['bat'] = (s.pos_clean == 'Battery').astype(int)
m = fit(s, 'ln_rd', f'Exposure:post+Exposure:post:bat{CTRL2}+C(code)+C(year)'); print('  base ', cell(m, 'Exposure:post'), '| extra for battery', cell(m, 'Exposure:post:bat'))

print("\n== 6. Vehicle-maker sub-sample (pos_clean == Vehicle), annual-report NEV revenue share ==")
vh = nev[nev.pos_clean == 'Vehicle']
print(vh.drop_duplicates('code')[['code', 'e_nev', 'nev_basis', 'grp']].assign(e_nev=lambda d: d.e_nev.round(4)).to_string(index=False))
for y in ['ln_rd', 'ln_rev']:
    m = fit(vh, y, f'Exposure:post{CTRL1}+C(code)+C(year)'); print(f"vehicle only, {y}: firms={vh.code.nunique()} {cell(m, 'Exposure:post')}  (very small sample; exploratory)")
m = fit(vh, 'ln_rd', f'hi:post{CTRL1}+C(code)+C(year)'); print(f"vehicle only high(>10%) vs rest, ln_rd: firms={vh.code.nunique()} high={vh[vh.hi==1].code.nunique()} {cell(m, 'hi:post')}")
print('mean ln R&D by year, vehicle high vs rest:'); print(vh.groupby(['year', 'hi']).ln_rd.mean().unstack().round(2).to_string())
ev = nev[~nev.veh]; m = fit(ev, 'ln_rd', f'Exposure:post{CTRL2}+C(code)+C(year)'); print('excluding vehicle makers: ', cell(m, 'Exposure:post'))

print("\n== 7. Is R&D shrinking or moving? R&D personnel, capitalisation (2017+), per +10pp NEV share, firm+year FE ==")
mix = pd.read_csv('rd_mix.csv', dtype={'code': str})[['code', 'year', 'rd_staff', 'staff', 'rd_exp']]
M = nev.merge(mix, on=['code', 'year'], how='left')
M['ln_rd_staff'] = np.log(M.rd_staff.where(M.rd_staff > 0)); M['rd_staff_share'] = M.rd_staff / M.staff
M['cap'] = (1 - M.rd_exp / M.rd).where((M.rd > 0) & M.rd_exp.notna()).clip(0, 1)
M['ln_rd_per_staff'] = np.log((M.rd / M.rd_staff).where(M.rd_staff > 0))
for y, lab, s in [('ln_rd_staff', 'ln R&D personnel', M), ('rd_staff_share', 'R&D staff / all staff', M), ('ln_rd_per_staff', 'ln R&D spend per R&D person', M), ('cap', 'capitalisation rate (2017+)', M[M.year >= 2017])]:
    m = fit(s, y, f'Exposure:post{CTRL2}+C(code)+C(year)'); print(f"{lab:30s} firms={s.dropna(subset=[y]).code.nunique():3d} {cell(m, 'Exposure:post')}")
