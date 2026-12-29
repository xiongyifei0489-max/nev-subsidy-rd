"""v7: (1) replace vehicle-maker e_nev with annual-report NEV revenue shares, (2) construct e_NEVGrant from grant-detail lines, (3) redo PCA (PCA-1/2/3), (4) write final panel v7."""
import json, re, numpy as np, pandas as pd
ex = pd.read_csv('exposure_clean.csv', dtype={'code': str}, encoding='utf-8-sig')
P0 = pd.read_csv('analysis_panel_final.csv', dtype={'code': str}, encoding='utf-8-sig')
fin = pd.read_csv('fin_long.csv', dtype={'code': str})[['code', 'year', 'rev']]

# ---- 1. vehicle makers: annual-report NEV revenue / total revenue, 2016-2018 mean ------------------------------
_r = [l.rstrip('\n').split(',', 4)[:4] for l in open('oem_ar_revenue.csv', encoding='utf-8')][1:]
o = pd.DataFrame(_r, columns=['code', 'name', 'year', 'nev_rev_yuan']).astype({'year': int, 'nev_rev_yuan': float}).merge(fin, on=['code', 'year'])
o['share'] = o.nev_rev_yuan / o.rev
new = o.groupby('code').share.mean()
print('annual-report NEV revenue share (mean 2016-18):\n', new.round(4).to_string())
ex['e_nev_v6'] = ex.e_nev
ex.loc[ex.code.isin(new.index), 'e_nev'] = ex.code.map(new)
ex.loc[ex.code.isin(new.index), 'nev_basis'] = 'ar_nev_revenue'
ex.loc[ex.code == '600166', 'nev_basis_lowerbound'] = 1  # 福田: only 大中客 NEV revenue disclosed
ex['Exposure'] = 10 * ex.e_nev
ex['grp'] = np.select([ex.e_nev.isna(), ex.e_nev == 0, ex.e_nev <= .1], ['missing', 'zero', 'low'], 'high')

# ---- 2. e_NEVGrant ---------------------------------------------------------------------------------------------
BAD = re.compile(r'应收|账龄|年以内|坏账|预付|合同|关联|客户|单位[一二三四五]')
rows = []
for l in open('grant_lines.jsonl'):
    d = json.loads(l)
    if d['status'] != 'ok': rows.append(dict(code=d['code'], year=d['year'], status=d['status'], amt=np.nan, n=0)); continue
    seen, amt = set(), 0.0
    for x in d['lines']:
        t = x['text']
        if BAD.search(t) or not re.search(r'与收益相关|与资产相关|其他收益|营业外收入', t) or not x['nums'] or len(x['nums']) > 3: continue
        key = (re.sub(r'\s+', '', t))
        if key in seen: continue
        seen.add(key); amt += x['nums'][0]
    rows.append(dict(code=d['code'], year=d['year'], status='ok', amt=amt, n=len(seen)))
g = pd.DataFrame(rows).merge(fin, on=['code', 'year'], how='left')
g['ratio'] = g.amt / g.rev
g.to_csv('nevgrant_firm_year.csv', index=False, encoding='utf-8-sig')
agg = g[g.status == 'ok'].groupby('code').agg(e_NEVGrant=('ratio', 'mean'), nev_grant_lines=('n', 'sum'), years_parsed=('year', 'count'))
ex = ex.merge(agg, left_on='code', right_index=True, how='left')
ex['e_NEVGrant_flag'] = np.where(ex.e_NEVGrant.isna(), 'no_report', np.where(ex.nev_grant_lines > 0, 'found', 'none_found'))
hi = ex.e_NEVGrant.quantile(.99); ex['e_NEVGrant'] = ex.e_NEVGrant.clip(upper=hi)   # winsorise at p99 like e_grant
print('\ne_NEVGrant flag counts:\n', ex.e_NEVGrant_flag.value_counts().to_string())
print(ex.e_NEVGrant.describe().round(5).to_string())

# ---- 3. PCA ------------------------------------------------------------------------------------------------------
def pca(df, cols):
    X = df[cols]; Z = (X - X.mean()) / X.std(); C_ = np.corrcoef(Z.T.values); w, v = np.linalg.eigh(C_); o_ = np.argsort(w)[::-1]; w, v = w[o_], v[:, o_]
    pc = v[:, 0] * (1 if v[:, 0].sum() > 0 else -1)
    return Z.values @ pc, dict(corr=round(float(C_[0, 1]), 3), explained=round(float(w[0] / w.sum()), 3), loadings=pc.round(3).tolist(), n=len(df))
for name, cols in [('e_comp_complete', ['e_nev', 'e_grant']), ('e_comp_nevgrant', ['e_nev', 'e_NEVGrant'])]:
    full = ex.dropna(subset=cols); s, info = pca(full, cols); ex[name] = np.nan; ex.loc[full.index, name] = s; print(name, info)
print('corr(e_nev, e_grant) =', ex[['e_nev', 'e_grant']].corr().iloc[0, 1].round(3), ' corr(e_nev, e_NEVGrant) =', ex[['e_nev', 'e_NEVGrant']].corr().iloc[0, 1].round(3),
      ' corr(e_grant, e_NEVGrant) =', ex[['e_grant', 'e_NEVGrant']].corr().iloc[0, 1].round(3))
print('\ngroups:\n', ex.grp.value_counts().to_string(), '\nhigh by pos_clean:\n', ex[ex.grp == 'high'].pos_clean.value_counts().to_string())
print('nev_basis:\n', ex.nev_basis.value_counts().to_string())
ex.to_csv('exposure_clean_v7.csv', index=False, encoding='utf-8-sig')

# ---- 4. final panel v7 -------------------------------------------------------------------------------------------
drop = [c for c in ['e_nev', 'Exposure', 'nev_basis', 'nev_basis_lowerbound', 'has_nev', 'grp', 'e_comp_complete'] if c in P0]
P = P0.drop(columns=drop).merge(ex[['code', 'e_nev', 'Exposure', 'nev_basis', 'nev_basis_lowerbound', 'grp', 'e_comp_complete', 'e_NEVGrant', 'e_NEVGrant_flag', 'e_comp_nevgrant', 'e_nev_v6']], on='code', how='left')
P['has_nev'] = P.e_nev.notna()
assert not P.duplicated(['code', 'year']).any() and len(P) == len(P0)
P.to_csv('analysis_panel_final_v7.csv', index=False, encoding='utf-8-sig'); print('panel', P.shape)
