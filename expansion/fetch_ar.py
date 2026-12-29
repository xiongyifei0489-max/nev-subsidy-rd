"""Slow, resumable downloader of annual-report text (East Money content API is rate-limited)."""
import requests, json, time, os
S = requests.Session(); S.headers['User-Agent'] = 'Mozilla/5.0'
A = json.load(open('ar_codes.json')); U = "https://np-cnotice-stock.eastmoney.com/api/content/ann"
def get(art, p):
    for k in range(6):
        try: return S.get(U, params=dict(art_code=art, client_source="web", page_index=p), timeout=40).json()['data']
        except Exception: time.sleep(20 * (k + 1))
    return None
os.makedirs('ar_text', exist_ok=True)
for c in ['600066', '000957', '600104', '000572', '600006', '000550', '000951', '000868']:
    for y, art in A[c].items():
        fn = f'ar_text/{c}_{y}.txt'
        if os.path.exists(fn): continue
        d = get(art, 1)
        if not d: print('fail', c, y, flush=True); continue
        out = [d['notice_content']]
        for p in range(2, d['page_size'] + 1):
            x = get(art, p); out.append(x['notice_content'] if x else ''); time.sleep(1.2)
        open(fn, 'w').write('\n'.join(out)); print(c, y, d['page_size'], flush=True); time.sleep(3)
print('ALLDONE', flush=True)
