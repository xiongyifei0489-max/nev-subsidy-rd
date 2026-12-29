"""Step 2: build exposure indices from panel.csv and run the continuous-exposure DiD.
Run: python3 regress.py   (requires pandas, numpy, scikit-learn, statsmodels)"""
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA

p = pd.read_csv("panel.csv", dtype={"code": str})
p["post"] = (p.year >= 2019).astype(int)

# Exposure uses pre-2019 information only, so it is not affected by treatment.
pre = p[p.year <= 2018].groupby("code").agg(
    nev=("nev_share18", "first"), score=("score", "first"),
    n_boards=("n_boards", "first"), rd_pre=("lnratio", "mean"))
pre["nev"] = pre.nev.fillna(0)
z = lambda s: (s - s.mean()) / s.std()

cols = ["nev", "score", "rd_pre"]
pca = PCA(1).fit(pre[cols].apply(z))
pre["pc_index"] = z(pd.Series(pca.transform(pre[cols].apply(z))[:, 0], index=pre.index))
print("PC1 explained variance:", pca.explained_variance_ratio_[0].round(2))
# Alternatives that keep R&D out of the index (it is mechanically tied to the outcome)
pre["x_nev"] = z(pre.nev)
pre["x_pos"] = z(pre.score)
pre["x_boards"] = z(pre.n_boards)
p = p.merge(pre[["pc_index", "x_nev", "x_pos", "x_boards"]], left_on="code", right_index=True)

CTRL = "ln_size + roa + lev + C(code) + C(year)"


def run(x, y="lnratio", df=p, tag=None):
    m = smf.ols(f"{y} ~ {x}:post + {CTRL}", data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df.code})
    k = f"{x}:post"
    print(f"{tag or x:26s} {m.params[k]:+.3f} ({m.bse[k]:.3f}) p={m.pvalues[k]:.3f} N={int(m.nobs)}")


print("\nMain + alternative exposure definitions")
for x in ["pc_index", "x_nev", "x_pos", "x_boards"]:
    run(x)
print("\nOther outcome")
run("pc_index", "lnrd", tag="log R&D")
print("\nSubsamples by chain position")
for pos, g in p.groupby(p.pos.str.split("_").str[0]):
    if g.code.nunique() >= 8:
        run("pc_index", df=g, tag=pos)

print("\nEvent study (base 2018)")
yrs = [2017, 2019, 2020, 2021, 2022]
for y in yrs:
    p[f"e{y}"] = (p.year == y).astype(int)
rhs = "+".join(f"pc_index:e{y}" for y in yrs)
m = smf.ols(f"lnratio ~ {rhs} + {CTRL}", data=p).fit(cov_type="cluster", cov_kwds={"groups": p.code})
for y in yrs:
    print(f"  {y}: {m.params[f'pc_index:e{y}']:+.3f} ({m.bse[f'pc_index:e{y}']:.3f})")
# Few clusters: report wild cluster bootstrap p-values (see ../code.py `wild`).
