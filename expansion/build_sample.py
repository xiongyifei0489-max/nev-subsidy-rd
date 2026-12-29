"""Step 1: build the full listed-company universe of the NEV supply chain and
construct exposure indicators automatically (replaces hand-coded NEV share).

Run: python3 build_sample.py        (requires akshare, pandas, numpy)
Output: universe.csv (firm list + chain position), panel.csv (firm-year, 2017-2022)
"""
import time
import numpy as np
import pandas as pd
import akshare as ak

# Sina concept boards -> chain position. (East Money's push2 endpoints rate-limit
# aggressively, so constituents come from Sina; revenue segments from East Money zygc.)
BOARDS = {
    "gn_ldc": "Upstream_Battery",      # 锂电池
    "gn_gtdc": "Upstream_Battery",     # 固态电池
    "gn_ndc": "Upstream_Battery",      # 钠电池
    "gn_djy": "Upstream_Material",     # 电解液
    "gn_lk": "Upstream_Material",      # 锂矿
    "gn_cdz": "Downstream_Charging",   # 充电桩
}
AUTO_INDUSTRY = "new_qczz"             # 汽车制造 -> Vehicle or Component (by revenue mix)
VEH_KW = "整车|乘用车|客车|货车|商用车|新能源汽车|轿车|SUV|专用车"
POS_SCORE = {  # nearer the subsidy recipient = more exposed (judgement; vary in robustness)
    "Midstream_Vehicle": 1.0, "Upstream_Battery": 0.75, "Midstream_Component": 0.5,
    "Upstream_Material": 0.5, "Downstream_Charging": 0.25,
}
NEV_KW = "新能源|电动|动力电池|锂电|充电"
YEARS = range(2017, 2023)


def retry(f, n=4):
    for k in range(n):
        try:
            return f()
        except Exception:
            time.sleep(3 * (k + 1))
    raise RuntimeError("failed after retries")


_MIX = {}


def revenue_mix(code):
    if code not in _MIX:
        sym = ("SH" if code.startswith(("6", "9")) else "SZ") + code
        try:
            _MIX[code] = ak.stock_zygc_em(symbol=sym)
        except Exception:
            time.sleep(2)
            try:
                _MIX[code] = ak.stock_zygc_em(symbol=sym)
            except Exception:
                _MIX[code] = pd.DataFrame(columns=["报告日期", "分类类型", "主营构成", "主营收入"])
        time.sleep(0.3)
    z = _MIX[code]
    z = z[(z["报告日期"].astype(str).str.startswith("2018-12")) & (z["分类类型"] == "按产品分类")]
    return z


def universe():
    rows = []
    for label, pos in BOARDS.items():
        df = retry(lambda: ak.stock_sector_detail(sector=label))
        rows += [(r["code"], r["name"], label, pos) for _, r in df.iterrows()]
    n_boards = pd.DataFrame(rows, columns=["code", "name", "board", "pos"])
    nb = n_boards.groupby("code").board.nunique().rename("n_boards")
    u = n_boards.copy()
    auto = retry(lambda: ak.stock_sector_detail(sector=AUTO_INDUSTRY))
    for _, r in auto.iterrows():
        z = revenue_mix(r["code"])
        if z.empty:
            continue
        tot = z["主营收入"].sum()
        veh = z[z["主营构成"].str.contains(VEH_KW, na=False)]["主营收入"].sum()
        pos = "Midstream_Vehicle" if tot and veh / tot > 0.5 else "Midstream_Component"
        u.loc[len(u)] = (r["code"], r["name"], "auto", pos)
    u["score"] = u.pos.map(POS_SCORE)
    u = u.sort_values("score", ascending=False).drop_duplicates("code")
    u = u.drop(columns="board").join(nb, on="code")
    u["n_boards"] = u.n_boards.fillna(0)
    u = u[~u.name.str.contains("ST|退")]
    u = u[u.code.str[:2].isin(["00", "30", "60", "68"])]
    return u.reset_index(drop=True)


def nev_share_2018(code):
    """Share of 2018 revenue from segments whose name matches NEV keywords (主营构成)."""
    z = revenue_mix(code)
    if z.empty:
        return np.nan
    tot = z["主营收入"].sum()
    hit = z[z["主营构成"].str.contains(NEV_KW, na=False)]["主营收入"].sum()
    return hit / tot if tot else np.nan


def financials(code):
    sym = ("sh" if code.startswith(("6", "9")) else "sz") + code
    inc = retry(lambda: ak.stock_financial_report_sina(symbol=sym, indicator="利润表"))
    bal = retry(lambda: ak.stock_financial_report_sina(symbol=sym, indicator="资产负债表"))
    out = []
    for y in YEARS:
        i = inc[inc["报告日"].astype(str) == f"{y}1231"]
        b = bal[bal["报告日"].astype(str) == f"{y}1231"]
        if i.empty or b.empty:
            continue
        i, b = i.iloc[0], b.iloc[0]
        out.append(dict(code=code, year=y, rev=i["营业总收入"], rd=i.get("研发费用"),
                        np_=i["净利润"], ta=b["资产总计"], tl=b["负债合计"]))
    return out


if __name__ == "__main__":
    u = universe()
    print(len(u), "firms")
    shares, rows = {}, []
    for c in u.code:
        try:
            shares[c] = nev_share_2018(c)
            rows += financials(c)
        except Exception as e:      # keep going; report coverage at the end
            print("skip", c, e)
        time.sleep(0.5)
    u["nev_share18"] = u.code.map(shares)
    u.to_csv("universe.csv", index=False)

    p = pd.DataFrame(rows).merge(u, on="code")
    for c in ["rev", "rd", "np_", "ta", "tl"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p[(p.rd > 0) & (p.rev > 0)]                    # R&D line is only itemised from 2018
    p["lnratio"] = np.log(p.rd / p.rev)
    p["lnrd"] = np.log(p.rd)
    p["ln_size"] = np.log(p.ta)
    p["roa"] = p.np_ / p.ta
    p["lev"] = p.tl / p.ta
    # keep firms observed in every year (balanced panel)
    p = p[p.groupby("code").year.transform("nunique") == len(YEARS)]
    p.to_csv("panel.csv", index=False)
    print(p.code.nunique(), "firms in balanced panel")
