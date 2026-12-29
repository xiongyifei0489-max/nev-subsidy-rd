"""Rebuild all indicators from scratch for the 261-firm universe (panel.csv provides only the code list).

Outcomes  (East Money F10, 2013-2022): RDEXPEND (R&D spend), revenue, assets, liabilities, net profit.
Exposure  (all measured on PRE-POLICY years 2016-2018 and averaged, so they cannot respond to the 2019 withdrawal):
  e_nev   : share of revenue from NEV-related product segments (主营构成 keyword audit, see segments_audit.csv)
  e_grant : (其他收益 + 营业外收入) / revenue  -- government-grant dependence
  e_comp  : first principal component of the standardised e_nev and e_grant (no R&D term enters any exposure)
(应收补贴款 was tried but East Money reports it for <10 firms, so it is dropped.)
"""
import time, requests, numpy as np, pandas as pd, akshare as ak
codes = pd.read_csv('panel.csv', dtype={'code': str}).drop_duplicates('code').set_index('code')[['name', 'pos']]
URL = "https://datacenter.eastmoney.com/securities/api/data/v1/get"
def em(rpt, cols, c):
    suf = 'SH' if c.startswith(('6', '9')) else 'SZ'
    for k in range(4):
        try:
            r = requests.get(URL, params=dict(reportName=rpt, columns=cols, filter=f'(SECUCODE="{c}.{suf}")', pageSize=60,
                sortColumns="REPORT_DATE", sortTypes=-1, source="HSF10", client="PC"), timeout=20)
            return r.json()["result"]["data"]
        except Exception: time.sleep(2)
    return []
import os
rows = []
for c in (codes.index if not os.path.exists('fin_long.csv') else []):
    inc = {str(x["REPORT_DATE"])[:4]: x for x in em("RPT_F10_FINANCE_GINCOME", "REPORT_DATE,TOTAL_OPERATE_INCOME,OTHER_INCOME,NONBUSINESS_INCOME,PARENT_NETPROFIT", c) if str(x["REPORT_DATE"])[5:10] == "12-31"}
    bal = {str(x["REPORT_DATE"])[:4]: x for x in em("RPT_F10_FINANCE_GBALANCE", "REPORT_DATE,TOTAL_ASSETS,TOTAL_LIABILITIES,SUBSIDY_RECE", c) if str(x["REPORT_DATE"])[5:10] == "12-31"}
    rd = {str(x["REPORT_DATE"])[:4]: x for x in em("RPT_F10_FINANCE_MAINFINADATA", "REPORT_DATE,RDEXPEND", c) if str(x["REPORT_DATE"])[5:10] == "12-31"}
    for y in range(2013, 2023):
        y = str(y); i, b, r = inc.get(y, {}), bal.get(y, {}), rd.get(y, {})
        rows.append(dict(code=c, year=int(y), rev=i.get("TOTAL_OPERATE_INCOME"), np_=i.get("PARENT_NETPROFIT"), other_inc=i.get("OTHER_INCOME"),
                         nonop_inc=i.get("NONBUSINESS_INCOME"), ta=b.get("TOTAL_ASSETS"), tl=b.get("TOTAL_LIABILITIES"), sub_rece=b.get("SUBSIDY_RECE"), rd=r.get("RDEXPEND")))
    time.sleep(0.2)
p = pd.DataFrame(rows) if rows else pd.read_csv('fin_long.csv', dtype={'code': str})
for c_ in p.columns.drop('code'): p[c_] = pd.to_numeric(p[c_], errors='coerce')
p.to_csv('fin_long.csv', index=False)

# segment history 2016-2018
STRICT = r"新能源(汽车|车|客车|物流)|电动(汽车|车|客车|大巴|化)|纯电|动力电池|锂电|锂离子|锂电池|正极|负极|隔膜|电解液|电池材料|电池组|电池系统|电池包|充电|驱动电机|电控|电驱|氢燃料"
NOT = r"铅酸|太阳能|光伏|手机|消费"
seg = []
for c in (codes.index if not os.path.exists('segments_2016_2018.csv') else []):
    sym = ("SH" if c.startswith(("6", "9")) else "SZ") + c
    z = None
    for k in range(3):
        try: z = ak.stock_zygc_em(symbol=sym); break
        except Exception: time.sleep(2)
    if z is not None:
        z = z[z["报告日期"].astype(str).str[5:10].eq("12-31") & z["分类类型"].eq("按产品分类")].copy()
        z["year"] = z["报告日期"].astype(str).str[:4].astype(int); seg.append(z[z.year.between(2016, 2018)].assign(code=c)[["code", "year", "主营构成", "主营收入"]])
    time.sleep(0.3)
seg = pd.concat(seg) if seg else pd.read_csv('segments_2016_2018.csv', dtype={'code': str})
seg["hit"] = seg.主营构成.str.contains(STRICT, na=False) & ~seg.主营构成.str.contains(NOT, na=False)
seg.drop(columns='hit').to_csv('segments_2016_2018.csv', index=False)
g = seg.assign(h=seg.主营收入 * seg.hit).groupby(['code', 'year']).agg(h=('h', 'sum'), t=('主营收入', 'sum'))
e_nev = (g.h / g.t).groupby('code').mean().rename('e_nev')
seg[seg.hit].groupby(['code', '主营构成']).主营收入.sum().reset_index().merge(codes.reset_index()[['code', 'name']], on='code').to_csv('segments_audit.csv', index=False)

pre = p[p.year.between(2016, 2018)].copy()
pre['grant'] = (pre.other_inc.fillna(0) + pre.nonop_inc.fillna(0)) / pre.rev
ind = pd.concat([e_nev, pre.groupby('code').grant.mean().rename('e_grant')], axis=1).reindex(codes.index)
# manual audit layer: nev_overrides.csv (code,e_nev,reason). Pipeline value is replaced by the audited one.
if os.path.exists('nev_overrides.csv'):
    ov = pd.read_csv('nev_overrides.csv', dtype={'code': str}).set_index('code'); ind.loc[ov.index, 'e_nev'] = ov.e_nev
# vehicle makers: NEV sales share from December production/sales bulletins (oem_nev_share.csv), mean over available 2016-2018 years
if os.path.exists('oem_nev_share.csv'):
    oem = pd.read_csv('oem_nev_share.csv', dtype={'code': str}); oem = oem[oem.nev_sales.notna() & oem.total_sales.notna()]
    sh = (oem.nev_sales / oem.total_sales).groupby(oem.code).mean(); ind.loc[sh.index, 'e_nev'] = sh
ind['has_seg'] = ind.e_nev.notna(); ind['e_grant'] = ind.e_grant.clip(upper=ind.e_grant.quantile(.99))
Z = ((ind[['e_nev', 'e_grant']].fillna(ind[['e_nev', 'e_grant']].mean())) - ind[['e_nev', 'e_grant']].mean()) / ind[['e_nev', 'e_grant']].std()
w, v = np.linalg.eigh(np.corrcoef(Z.T)); pc = v[:, -1] * (1 if v[:, -1].sum() > 0 else -1)
ind['e_comp'] = Z.values @ pc; print('PC1 loadings (nev, grant):', pc.round(3), 'explained', round(w[-1] / w.sum(), 3))
# vehicle makers wrongly placed by concept boards (BYD, Changan, Great Wall, Seres, BAIC BluePark) are reassigned to Midstream_Vehicle
codes.loc[[c for c in ['002594', '000625', '601633', '601127', '600733'] if c in codes.index], 'pos'] = 'Midstream_Vehicle'
ind = codes.join(ind); ind.to_csv('indicators.csv')
print(ind.describe().round(3).T[['count', 'mean', '50%', 'max']]); print('e_nev>10%:', (ind.e_nev > .1).sum(), ' no segments:', (~ind.has_seg).sum())
print(ind[['e_nev', 'e_grant']].corr().round(2))
