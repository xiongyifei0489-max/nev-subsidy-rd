"""Fetch December cumulative production/sales bulletins (产销快报) for vehicle makers, 2016-2018, and cache the NEV lines."""
import requests, re, io, json, time, pandas as pd
from pypdf import PdfReader
S = requests.Session(); S.headers['User-Agent'] = 'Mozilla/5.0'
codes = {'600066':'宇通客车','000550':'江铃汽车','600006':'东风股份','000957':'中通客车','000951':'中国重汽','000868':'安凯客车','000800':'一汽解放','000572':'海马汽车','600418':'江淮汽车','600375':'汉马科技','600104':'上汽集团','601238':'广汽集团','601127':'赛力斯','600733':'北汽蓝谷','601633':'长城汽车','002594':'比亚迪','000625':'长安汽车'}
def search(code, kw):
    out = []
    for pg in range(1, 25):
        try: r = S.get("https://np-anotice-stock.eastmoney.com/api/security/ann", params=dict(sr=-1, page_size=100, page_index=pg, ann_type="A", client_source="web", stock_list=code, keyword=kw), timeout=25).json()['data']['list']
        except Exception: break
        out += r
        if not r or r[-1]['notice_date'][:4] < '2016': break
    return out
res = {}
for c, n in codes.items():
    ann = search(c, '产销')
    for y in (2016, 2017, 2018):
        cand = [a for a in ann if a['notice_date'][:7] in (f'{y+1}-01', f'{y+1}-02') and re.search('产销|销量|快报', a['title']) and not re.search('回复|问询|会议|召开', a['title'])]
        res[(c, y)] = [(a['title'], a['art_code'], a['notice_date'][:10]) for a in cand]
    print(c, n, {y: len(res[(c, y)]) for y in (2016, 2017, 2018)}, flush=True)
json.dump({f'{k[0]}_{k[1]}': v for k, v in res.items()}, open('oem_bulletins.json', 'w'), ensure_ascii=False, indent=1)
