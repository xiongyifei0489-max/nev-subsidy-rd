"""Extract NEV sales / revenue sentences from 2016-2018 annual reports of vehicle makers (for manual reading)."""
import io, re, sys
sys.path.insert(0, '.')
from grant_detail import session, find_report
from pypdf import PdfReader
F = {'600166': '福田汽车', '600686': '金龙汽车', '600303': '曙光股份', '601633': '长城汽车', '601127': '赛力斯',
     '600375': '汉马科技', '000800': '一汽解放', '601238': '广汽集团', '600418': '江淮汽车', '002594': '比亚迪', '600733': '北汽蓝谷'}
s = session()
org = {x['code']: x['orgId'] for x in s.get('http://www.cninfo.com.cn/new/data/szse_stock.json', timeout=30).json()['stockList']}
pat = re.compile(r'新能源')
with open('oem_ar_lines.txt', 'w') as out:
    for c, n in F.items():
        for y in (2016, 2017, 2018):
            u = find_report(s, c, org[c], y)
            out.write(f'\n##### {c} {n} {y} {u}\n')
            if not u: continue
            rd = PdfReader(io.BytesIO(s.get('http://static.cninfo.com.cn/' + u, timeout=180).content))
            for i, pg in enumerate(rd.pages[:90]):
                t = (pg.extract_text() or '').replace('\n', '')
                for m in re.finditer(r'[^。]{0,60}新能源[^。]{0,120}(辆|万元|亿元|%|％)[^。]{0,60}', t):
                    out.write(f'[p{i}] {m.group(0)}\n')
            out.flush(); print(c, y, flush=True)
