import pandas as pd, numpy as np, statsmodels.formula.api as smf
p=pd.read_csv('panel.csv',dtype={'code':str}); p['post']=(p.year>=2019).astype(int)
z=lambda s:(s-s.mean())/s.std()
pre=p[p.year==2018].set_index('code')
e=pd.DataFrame({'nev':pre.nev_share18.fillna(0),'pos':pre.score})
e['x2']=z(z(e.nev)+z(e.pos)); e['xnev']=z(e.nev); e['xpos']=z(e.pos)
e['nevhi']=(e.nev>0.3).astype(int)
p=p.merge(e[['x2','xnev','xpos','nevhi']],left_on='code',right_index=True)
CT="ln_size+roa+lev+C(code)+C(year)"
def run(x,y='lnratio',df=p,tag=''):
    m=smf.ols(f"{y}~{x}:post+{CT}",data=df).fit(cov_type='cluster',cov_kwds={'groups':df.code})
    k=f"{x}:post";print(f"{tag or x:30s}{m.params[k]:+.3f} ({m.bse[k]:.3f}) p={m.pvalues[k]:.3f} N={int(m.nobs)} firms={df.code.nunique()}")
for x in ['x2','xnev','xpos','nevhi']: run(x)
run('xnev','lnrd',tag='xnev lnrd'); run('nevhi','lnrd',tag='nevhi lnrd')
run('nevhi',df=p[p.year>=2018],tag='nevhi, 2018+')
run('xnev',df=p[p.year>=2018],tag='xnev, 2018+')
print('n nev>0.3:',p[p.nevhi==1].code.nunique())
for pos,g in p.groupby(p.pos.str.split('_').str[0]):
    if g.nevhi.sum()>0 and g.code.nunique()>8: run('xnev',df=g,tag='xnev '+pos)
print(p.groupby(['nevhi','post'])[['lnratio','lnrd']].mean())
