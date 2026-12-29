"""Check how many panel firms have a reported 研发费用 line before 2018 (Sina income statement)."""
import akshare as ak, pandas as pd, time
p = pd.read_csv('panel.csv', dtype={'code': str}); out = []
for c in p.code.unique():
    sym = ("sh" if c.startswith(("6", "9")) else "sz") + c
    for k in range(3):
        try: inc = ak.stock_financial_report_sina(symbol=sym, indicator="利润表"); break
        except Exception: inc = None; time.sleep(2)
    if inc is None: continue
    inc = inc[inc["报告日"].astype(str).str.endswith("1231")].copy(); inc['year'] = inc["报告日"].astype(str).str[:4].astype(int)
    for _, r in inc[inc.year.between(2012, 2022)].iterrows():
        out.append(dict(code=c, year=r.year, rev=r["营业总收入"], rd=r.get("研发费用")))
    time.sleep(0.4)
d = pd.DataFrame(out); d.to_csv('rd_long.csv', index=False)
for c in ['rev', 'rd']: d[c] = pd.to_numeric(d[c], errors='coerce')
print(d[d.rd > 0].groupby('year').code.nunique().to_dict())
