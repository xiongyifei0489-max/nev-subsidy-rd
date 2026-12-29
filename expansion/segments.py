"""Download 2018 product segments (主营构成) for every panel firm, so NEV labelling can be audited."""
import akshare as ak, pandas as pd, time
p = pd.read_csv('panel.csv', dtype={'code': str})
out = []
for c in p.code.unique():
    sym = ("SH" if c.startswith(("6", "9")) else "SZ") + c
    for k in range(3):
        try: z = ak.stock_zygc_em(symbol=sym); break
        except Exception: z = None; time.sleep(2)
    if z is None: print('fail', c); continue
    z = z[z["报告日期"].astype(str).str.startswith("2018-12") & (z["分类类型"] == "按产品分类")]
    out.append(z.assign(code=c)[["code", "主营构成", "主营收入"]]); time.sleep(0.3)
pd.concat(out).to_csv('segments2018.csv', index=False)
