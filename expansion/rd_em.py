"""Pull 研发投入 (RDEXPEND, incl. capitalised) 2012-2022 from East Money F10 for every panel firm."""
import requests, pandas as pd, time
p = pd.read_csv('panel.csv', dtype={'code': str}); out = []
for c in p.code.unique():
    suf = 'SH' if c.startswith(('6', '9')) else 'SZ'
    for k in range(3):
        try:
            r = requests.get("https://datacenter.eastmoney.com/securities/api/data/v1/get", params=dict(
                reportName="RPT_F10_FINANCE_MAINFINADATA", columns="SECUCODE,REPORT_DATE,RDEXPEND", filter=f'(SECUCODE="{c}.{suf}")',
                pageSize=60, sortColumns="REPORT_DATE", sortTypes=-1, source="HSF10", client="PC"), timeout=20)
            for x in r.json()["result"]["data"]:
                if str(x["REPORT_DATE"])[5:10] == "12-31": out.append(dict(code=c, year=int(str(x["REPORT_DATE"])[:4]), rdexp=x["RDEXPEND"]))
            break
        except Exception: time.sleep(2)
    time.sleep(0.2)
d = pd.DataFrame(out); d.to_csv('rd_em.csv', index=False)
d = d[d.year.between(2012, 2022)]; print(d[d.rdexp > 0].groupby('year').code.nunique().to_dict())
