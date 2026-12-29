"""R&D composition: R&D personnel (RDPERSONNEL), employees (STAFF_NUM), expensed R&D (RESEARCH_EXPENSE) vs total R&D spend (RDEXPEND).
Capitalisation rate = 1 - expensed/total. Adds BYD and Changan, which the concept-board universe missed."""
import time, requests, pandas as pd
URL = "https://datacenter.eastmoney.com/securities/api/data/v1/get"
codes = list(pd.read_csv('panel.csv', dtype={'code': str}).drop_duplicates('code').code) + ['002594', '000625']
def em(rpt, cols, c):
    suf = 'SH' if c.startswith(('6', '9')) else 'SZ'
    for _ in range(4):
        try:
            return requests.get(URL, params=dict(reportName=rpt, columns=cols, filter=f'(SECUCODE="{c}.{suf}")', pageSize=60, sortColumns="REPORT_DATE", sortTypes=-1, source="HSF10", client="PC"), timeout=20).json()["result"]["data"]
        except Exception: time.sleep(2)
    return []
rows = []
for c in dict.fromkeys(codes):
    m = {str(x["REPORT_DATE"])[:4]: x for x in em("RPT_F10_FINANCE_MAINFINADATA", "REPORT_DATE,RDEXPEND,RDPERSONNEL,STAFF_NUM", c) if str(x["REPORT_DATE"])[5:10] == "12-31"}
    g = {str(x["REPORT_DATE"])[:4]: x for x in em("RPT_F10_FINANCE_GINCOME", "REPORT_DATE,TOTAL_OPERATE_INCOME,RESEARCH_EXPENSE,PARENT_NETPROFIT", c) if str(x["REPORT_DATE"])[5:10] == "12-31"}
    b = {str(x["REPORT_DATE"])[:4]: x for x in em("RPT_F10_FINANCE_GBALANCE", "REPORT_DATE,TOTAL_ASSETS,TOTAL_LIABILITIES", c) if str(x["REPORT_DATE"])[5:10] == "12-31"}
    for y in range(2013, 2023):
        y = str(y); a, i, k = m.get(y, {}), g.get(y, {}), b.get(y, {})
        rows.append(dict(code=c, year=int(y), rd=a.get("RDEXPEND"), rd_staff=a.get("RDPERSONNEL"), staff=a.get("STAFF_NUM"), rd_exp=i.get("RESEARCH_EXPENSE"),
                         rev=i.get("TOTAL_OPERATE_INCOME"), np_=i.get("PARENT_NETPROFIT"), ta=k.get("TOTAL_ASSETS"), tl=k.get("TOTAL_LIABILITIES")))
    time.sleep(0.2)
pd.DataFrame(rows).to_csv('rd_mix.csv', index=False)
d = pd.DataFrame(rows)
for c in ['rd', 'rd_staff', 'staff', 'rd_exp']: print(c, 'non-null share by year:', d.groupby('year')[c].apply(lambda s: round(s.notna().mean(), 2)).to_dict())
