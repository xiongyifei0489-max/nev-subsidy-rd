"""Stage 1-2 + 5 of the data plan: pos audit, exposure cleaning (basis flags, PCA re-estimation), final firm-year panel.
Outputs: pos_audit.csv, exposure_clean.csv (one row per firm), analysis_panel_final.csv, exposure_audit.xlsx."""
import numpy as np, pandas as pd

ind = pd.read_csv('indicators.csv', dtype={'code': str})
seg = pd.read_csv('segments_2016_2018.csv', dtype={'code': str})
oem = pd.read_csv('oem_nev_share.csv', dtype={'code': str})
ov = pd.read_csv('nev_overrides.csv', dtype={'code': str})
f = pd.read_csv('fin_long.csv', dtype={'code': str})

# ---- 1. chain-position audit -------------------------------------------------------------------------------------
orig = {'Upstream_Battery': 'Battery', 'Upstream_Material': 'Material', 'Midstream_Component': 'Component',
        'Midstream_Vehicle': 'Vehicle', 'Downstream_Charging': 'Charging'}
ind['pos_original'] = ind.pos.map(orig)
S = seg[~seg.主营构成.astype(str).str.contains('其他|补充|合计|抵销|分部间')]
g = S.groupby(['code', '主营构成']).主营收入.sum().reset_index().sort_values(['code', '主营收入'], ascending=[True, False])
ind['main_business'] = ind.code.map(g.groupby('code').head(2).groupby('code').主营构成.apply(' / '.join))
# manual re-classification from the 2016-18 main business (segment tables); code -> (pos_clean, note)
move = {
    '600166': ('Vehicle', '轻卡/大中客整车制造,原标中游零部件'), '600686': ('Vehicle', '客车整车制造,原标中游零部件'),
    '600303': ('Vehicle', '主营整车(黄海客车/皮卡),原标中游零部件'),
    '002454': ('Component', '汽车空调及热管理零部件,原标整车'), '000338': ('Component', '发动机/动力总成为主(多元化,含叉车),原标整车'),
    '600335': ('Other', '汽车贸易与服务,非制造;原标整车'),
    '000559': ('Component', '汽车零部件,原标电池'), '300428': ('Component', '铝合金中间合金/轮毂,原标电池'), '002085': ('Component', '汽车铝轮毂/镁合金件,原标电池'),
    '300473': ('Component', '汽车NVH件/转向泵,原标电池'), '300432': ('Component', '可变气门系统为主(含锂电正极,e_nev=.17),原标电池'),
    '600580': ('Component', '电机及驱动,原标电池'), '000816': ('Component', '柴油机/汽油机,原标材料'), '000887': ('Component', '汽车密封件为主,原标充电设施'),
    '300450': ('Battery', '锂电设备(电池链设备),按电池链归类'), '300457': ('Battery', '电池设备'), '300648': ('Battery', '电池检测/组装设备'), '300619': ('Battery', '锂电设备'),
    '002466': ('Material', '锂化合物/锂矿,原标电池'), '002460': ('Material', '锂化合物,原标电池'), '002192': ('Material', '锂精矿/锂盐,原标电池'),
    '002407': ('Material', '氟化盐/电池材料,原标电池'), '600549': ('Material', '钨钼+电池材料,原标电池'), '600111': ('Material', '稀土材料,原标电池'),
    '600110': ('Material', '铜箔,原标电池'), '002497': ('Material', '锂盐,原标电池'), '002340': ('Material', '电池材料/回收,原标电池'),
    '884884': None,
}
move = {k: v for k, v in move.items() if v}
unrelated = {  # main business has no visible link to the NEV chain in 2016-18 (preliminary; name + segment based)
    '600633': '数字文化/大数据', '002555': '手机游戏', '002602': '游戏', '000710': '基因检测', '600872': '调味品/地产', '600076': '集装箱底板',
    '600328': '冰柜/厨具', '600854': '空调', '600216': '医药', '002091': '纺织品贸易', '002077': '房地产/物流', '600241': '贸易', '600255': '铜材/影视',
    '600168': '', '603399': '钼炉料/影视', '600251': '棉花/番茄', '002326': '贸易/医药', '300390': '防静电/医疗', '300409': '陶瓷墨水/前驱体(混合)',
    '000913': '两轮摩托', '002123': '短信通信', '002212': '网络安全', '300209': '软件', '002357': '道路客运', '002062': '建筑施工', '002298': '智慧城市/安防',
    '600470': '复合肥', '600367': '无机盐', '600328 ': '', '603026': '', '600096': '', '600273': '', '000601': '水电/食品',
    '600136': '', '601012': '光伏', '600135': '相纸/光伏背板', '300111': '光伏电池片', '000792': '钾肥(2016-18)', '600426': '肥料/醋酸', '600141': '贸易/草甘膦',
    '600596': '有机硅/农化', '600955': '聚碳酸酯', '600968': '能源物流', '603010': '阻燃剂', '603067': '铬盐', '603978': '铝晶粒细化剂', '300721': '醇醚', '300214': 'ACR助剂',
    '300405': '聚醚/减水剂', '301092': '水处理', '300587': '轨道橡胶', '300172': '污水处理', '002756': '特钢', '688181': '液晶', '002346': '开关设备',
    '600192': '', '000009 ': '', '600522': '商品贸易/光通信', '002491': '光纤光缆', '002882': '电线电缆', '002130': '电线电缆', '600482': '柴油动力(船用)',
    '601168': '铜/锌矿', '600499': '建材机械', '002056': '', '002263': 'BOPET膜', '002012': '工业用纸', '002632': '反光膜', '603823': '颜料', '002455': '酯类化工',
    '300082': '聚醚单体', '002165': '硬泡聚醚', '600328': '冰柜/厨具', '002723': '照明灯具/风扇', '600067': '', '600328  ': '',
}
unrelated = {k.strip(): v for k, v in unrelated.items() if v}
ind['pos_clean'] = ind.pos_original; ind['classification_note'] = ''
for k, (p, n) in move.items():
    m = ind.code == k
    if m.any(): ind.loc[m, 'pos_clean'] = p; ind.loc[m, 'classification_note'] = n
ind['unrelated_flag'] = ind.code.isin(unrelated).astype(int)
ind['classification_basis'] = np.where(ind.main_business.notna(), '2016-18主营构成(segments_2016_2018.csv)', '无分部数据,沿用原分类')
ind.loc[ind.unrelated_flag == 1, 'classification_note'] += ind.loc[ind.unrelated_flag == 1, 'code'].map(lambda c: ('; 与新能源链关联不明显: ' + unrelated[c]))
pos_audit = ind[['code', 'name', 'pos_original', 'pos_clean', 'main_business', 'classification_basis', 'classification_note', 'unrelated_flag']]
pos_audit.to_csv('pos_audit.csv', index=False, encoding='utf-8-sig')

# ---- 2. exposure cleaning ----------------------------------------------------------------------------------------
ind['nev_basis'] = np.where(ind.e_nev.isna(), 'missing', 'revenue')
ind.loc[ind.code.isin(ov.code), 'nev_basis'] = 'manual_override'
ind.loc[ind.code.isin(oem.code), 'nev_basis'] = 'sales_volume'
ind['nev_basis_lowerbound'] = ind.code.isin(['600418', '601238']).astype(int)  # 江淮/广汽 only partial NEV models
ind['has_nev'] = ind.e_nev.notna()
ind['Exposure'] = 10 * ind.e_nev          # one unit = 10 percentage points of NEV business share
ind['grp'] = np.select([ind.e_nev.isna(), ind.e_nev == 0, ind.e_nev <= .1], ['missing', 'zero', 'low'], 'high')
ind['e_grant_w'] = ind.e_grant                                   # already winsorised at p99 in build_indicators.py
# PCA on the two inputs, standardised with PRE-POLICY firm-level data and then fixed
def pca(df, cols):
    X = df[cols]; Z = (X - X.mean()) / X.std(); C_ = np.corrcoef(Z.T.values); w, v = np.linalg.eigh(C_); o = np.argsort(w)[::-1]; w, v = w[o], v[:, o]
    pc = v[:, 0] * (1 if v[0, 0] + v[1, 0] > 0 else -1)
    return Z.values @ pc, dict(corr=float(C_[0, 1]), eig=w.round(3).tolist(), explained=float(w[0] / w.sum()), loadings=pc.round(3).tolist(), n=len(df))
full = ind.dropna(subset=['e_nev', 'e_grant']).copy()
s1, info1 = pca(full, ['e_nev', 'e_grant']); ind['e_comp_complete'] = np.nan; ind.loc[full.index, 'e_comp_complete'] = s1
print('PCA-1 (212 complete):', info1)
filled = ind[['e_nev', 'e_grant']].fillna(ind[['e_nev', 'e_grant']].mean()); s2, info2 = pca(filled, ['e_nev', 'e_grant']); ind['e_comp_imputed'] = s2
print('PCA-2 (253 mean-imputed):', info2); print('corr(e_comp_complete, e_comp_imputed) on 212:', ind[['e_comp_complete', 'e_comp_imputed']].corr().iloc[0, 1].round(3))
print('corr(e_comp_imputed, original e_comp):', np.corrcoef(ind.e_comp_imputed, ind.e_comp)[0, 1].round(3))
ex = ind[['code', 'name', 'pos_original', 'pos_clean', 'unrelated_flag', 'e_nev', 'Exposure', 'nev_basis', 'nev_basis_lowerbound', 'has_nev', 'grp', 'e_grant', 'e_comp', 'e_comp_complete', 'e_comp_imputed']]
ex.to_csv('exposure_clean.csv', index=False, encoding='utf-8-sig'); assert ex.code.is_unique and len(ex) == 253

# ---- 3. descriptive statistics by chain position -----------------------------------------------------------------
def desc(d, k):
    r = d.groupby(k).apply(lambda t: pd.Series(dict(firms=len(t), nev_missing=t.e_nev.isna().sum(), zero=(t.grp == 'zero').sum(), low=(t.grp == 'low').sum(), high=(t.grp == 'high').sum(),
        mean_e_nev=t.e_nev.mean(), median_e_nev=t.e_nev.median(), mean_e_grant=t.e_grant.mean())))
    r.loc['Total'] = pd.Series(dict(firms=len(d), nev_missing=d.e_nev.isna().sum(), zero=(d.grp == 'zero').sum(), low=(d.grp == 'low').sum(), high=(d.grp == 'high').sum(),
        mean_e_nev=d.e_nev.mean(), median_e_nev=d.e_nev.median(), mean_e_grant=d.e_grant.mean())); return r.round(3)
D1 = desc(ind, 'pos_original'); D2 = desc(ind, 'pos_clean'); D3 = desc(ind[ind.unrelated_flag == 0], 'pos_clean')
print('\n== by pos_original ==\n', D1.to_string(), '\n\n== by pos_clean ==\n', D2.to_string(), '\n\n== by pos_clean, excluding unrelated_flag firms ==\n', D3.to_string())
print('\nbasis counts:\n', ind.nev_basis.value_counts().to_string(), '\nunrelated flagged:', ind.unrelated_flag.sum(), ' relabelled:', (ind.pos_original != ind.pos_clean).sum())
print('\ndescribe:\n', ind[['e_nev', 'Exposure', 'e_grant', 'e_comp', 'e_comp_complete']].describe().round(3).T.to_string())
print('\ncorr(e_nev, e_grant) on 212:', ind[['e_nev', 'e_grant']].corr().iloc[0, 1].round(3), ' Spearman:', ind[['e_nev', 'e_grant']].corr(method='spearman').iloc[0, 1].round(3))
print('top-5 e_nev share of sum:', (ind.e_nev.nlargest(5).sum() / ind.e_nev.sum()).round(3))

# ---- 4. final firm-year panel ------------------------------------------------------------------------------------
f = f[f.code.isin(ex.code) & f.year.between(2014, 2022)].sort_values(['code', 'year']).copy()
f['ln_rd'] = np.log(f.rd.where(f.rd > 0)); f['ln_rev'] = np.log(f.rev.where(f.rev > 0)); f['rd_intensity'] = f.rd / f.rev
f['ln_ta'] = np.log(f.ta); f['roa'] = f.np_ / f.ta; f['lev'] = f.tl / f.ta
for c in ['ln_ta', 'roa', 'lev']: f['l_' + c] = f.groupby('code')[c].shift(1)
P = f.merge(ex.drop(columns=['name']), on='code', how='left')
P['post'] = (P.year >= 2019).astype(int); P['post2020'] = (P.year >= 2020).astype(int); P['drop2019'] = (P.year == 2019).astype(int)
assert not P.duplicated(['code', 'year']).any()
P.to_csv('analysis_panel_final.csv', index=False, encoding='utf-8-sig')
chk = pd.DataFrame({'obs': [len(P)], 'firms': [P.code.nunique()], 'years': [f'{P.year.min()}-{P.year.max()}'], 'ln_rd_missing': [P.ln_rd.isna().sum()], 'ln_rev_missing': [P.ln_rev.isna().sum()], 'lagctrl_missing': [P.l_ln_ta.isna().sum()]})
print('\nPANEL CHECK:\n', chk.to_string(index=False)); print(P.groupby('year').ln_rd.count().to_string())
with pd.ExcelWriter('exposure_audit.xlsx') as xw:
    pd.DataFrame({'变量': ['e_nev', 'Exposure', 'e_grant', 'e_comp', 'e_comp_complete', 'e_comp_imputed', 'e_NEVGrant', 'nev_basis', 'pos_clean', 'unrelated_flag'],
        '定义': ['2016-18年新能源业务占比均值(普通企业=新能源相关分部收入/主营收入;整车企业=新能源销量/总销量;个别人工覆盖)', '10×e_nev(系数=占比每提高10个百分点)', '2016-18年(其他收益+营业外收入)/营业收入均值,p99截尾;总体补助依赖,非新能源专项',
        '原PCA:253家,缺失均值填补', '212家完整样本重新PCA(缺失=NaN)', '253家均值填补重估(复现原指标)', '未构造:专项补助明细只在年报附注PDF中,无法批量获取', 'revenue/sales_volume/manual_override/missing', '核查后产业链位置', '主营与新能源链无明显关联(初步标记)']}).to_excel(xw, sheet_name='指标定义', index=False)
    pos_audit.to_excel(xw, sheet_name='pos审计', index=False); ex.to_excel(xw, sheet_name='暴露度(企业层)', index=False); D2.to_excel(xw, sheet_name='按pos_clean描述'); D1.to_excel(xw, sheet_name='按pos_original描述'); chk.to_excel(xw, sheet_name='面板检查', index=False)
