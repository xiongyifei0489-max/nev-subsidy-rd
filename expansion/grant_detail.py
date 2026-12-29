"""Download 2016-2018 annual reports from cninfo and extract NEV-related government-grant lines (resumable)."""
import requests, json, io, os, re, time, sys
import pandas as pd
from multiprocessing import Pool
from pypdf import PdfReader

H = {'User-Agent': 'Mozilla/5.0', 'Referer': 'http://www.cninfo.com.cn/new/disclosure', 'X-Requested-With': 'XMLHttpRequest'}
KW = re.compile(r'新能源|推广应用|充电|购置补贴|节能与新能源|以奖代补')
NUM = re.compile(r'-?\d[\d,]*\.\d{2}|-?\d[\d,]{5,}')
OUT = 'grant_lines.jsonl'


def session():
    s = requests.Session(); s.headers.update(H); return s


def find_report(s, code, org, year):
    col = 'sse' if code.startswith('6') else 'szse'
    for k in range(4):
        try:
            r = s.post('http://www.cninfo.com.cn/new/hisAnnouncement/query', data=dict(
                stock=f'{code},{org}', tabName='fulltext', pageSize=30, pageNum=1, column=col,
                category='category_ndbg_szsh;', plate='', seDate=f'{year+1}-01-01~{year+1}-12-31',
                searchkey='', secid='', sortName='', sortType='', isHLtitle='true'), timeout=30)
            an = r.json().get('announcements') or []
            for a in an:
                t = a['announcementTitle']
                if '摘要' in t or '英文' in t or '取消' in t or '更正' in t or '补充' in t: continue
                if str(year) in t and '年度报告' in t:
                    return a['adjunctUrl']
            return None
        except Exception:
            time.sleep(3 * (k + 1))
    return None


def work(args):
    code, org, year = args
    s = session()
    try:
        url = find_report(s, code, org, year)
        if not url:
            return dict(code=code, year=year, status='no_report')
        for k in range(3):
            try:
                p = s.get('http://static.cninfo.com.cn/' + url, timeout=180); break
            except Exception:
                time.sleep(5)
        else:
            return dict(code=code, year=year, status='download_fail')
        rd = PdfReader(io.BytesIO(p.content))
        lines, kw_pages = [], 0
        for pg in rd.pages:
            try: t = pg.extract_text() or ''
            except Exception: continue
            if '政府补助' not in t: continue
            for ln in t.split('\n'):
                if KW.search(ln):
                    nums = [float(x.replace(',', '')) for x in NUM.findall(ln)]
                    lines.append(dict(text=ln.strip()[:160], nums=nums[:4]))
        return dict(code=code, year=year, status='ok', url=url, npages=len(rd.pages), lines=lines)
    except Exception as e:
        return dict(code=code, year=year, status='error:' + str(e)[:80])


if __name__ == '__main__':
    firms = pd.read_csv('exposure_clean.csv', dtype={'code': str}, encoding='utf-8-sig')
    s = session()
    org = {x['code']: x['orgId'] for x in s.get('http://www.cninfo.com.cn/new/data/szse_stock.json', timeout=30).json()['stockList']}
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            d = json.loads(l)
            if d['status'] in ('ok', 'no_report'): done.add((d['code'], d['year']))
    jobs = [(c, org[c], y) for c in firms.code if c in org for y in (2016, 2017, 2018) if (c, y) not in done]
    print('jobs', len(jobs), flush=True)
    with Pool(6) as pool, open(OUT, 'a') as f:
        for i, r in enumerate(pool.imap_unordered(work, jobs)):
            f.write(json.dumps(r, ensure_ascii=False) + '\n'); f.flush()
            if i % 20 == 0: print(i, r['code'], r['year'], r['status'], flush=True)
    print('ALLDONE', flush=True)
