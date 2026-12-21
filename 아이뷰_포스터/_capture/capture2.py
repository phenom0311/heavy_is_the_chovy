# 포스터용 화면 캡처: 로컬 서버(127.0.0.1:8000)를 헤드리스 Chrome으로 열어 2배 해상도 PNG 저장
import json, os, subprocess, sys, time, urllib.request, base64, tempfile
from websockets.sync.client import connect

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = open(os.path.join(HERE, 'capture_log.txt'), 'w', encoding='utf-8')
def log(*a):
    print(*a); print(*a, file=LOG); LOG.flush()

CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
PORT = 9333
prof = tempfile.mkdtemp(prefix='ev_cap_')
proc = subprocess.Popen([CHROME, '--headless=new', f'--remote-debugging-port={PORT}', f'--user-data-dir={prof}',
                         '--window-size=1440,900', '--hide-scrollbars', '--autoplay-policy=no-user-gesture-required',
                         '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader', 'about:blank'])
try:
    ws_url = None
    for _ in range(60):
        try:
            tabs = json.load(urllib.request.urlopen(f'http://127.0.0.1:{PORT}/json/list'))
            pages = [t for t in tabs if t.get('type') == 'page']
            if pages:
                ws_url = pages[0]['webSocketDebuggerUrl']; break
        except Exception:
            pass
        time.sleep(0.5)
    log('ws', ws_url)
    ws = connect(ws_url, max_size=None)
    mid = [0]
    def cmd(method, **params):
        mid[0] += 1; i = mid[0]
        ws.send(json.dumps({'id': i, 'method': method, 'params': params}))
        while True:
            m = json.loads(ws.recv())
            if m.get('id') == i:
                if 'error' in m: log('ERR', method, m['error'])
                return m.get('result', {})
    def js(expr):
        r = cmd('Runtime.evaluate', expression=expr, awaitPromise=True, returnByValue=True)
        return r.get('result', {}).get('value')
    def shot(name):
        r = cmd('Page.captureScreenshot', format='png', captureBeyondViewport=False)
        open(os.path.join(HERE, name), 'wb').write(base64.b64decode(r['data'])); log('saved', name)

    cmd('Page.enable'); cmd('Runtime.enable')
    cmd('Emulation.setDeviceMetricsOverride', width=1440, height=900, deviceScaleFactor=2, mobile=False)

    def open_sample(sample):
        cmd('Page.navigate', url=f'http://127.0.0.1:8000/?sample={sample}')
        t0 = time.time()
        while time.time() - t0 < 240:
            ok = js("(()=>{const s=document.getElementById('videoSeek');const b=document.getElementById('playPause');return !!(s&&b&&s.offsetWidth&&+s.max>0)})()")
            if ok: break
            time.sleep(1)
        log(sample, 'ready', round(time.time() - t0, 1))
        time.sleep(2)
        js("(()=>{const b=document.getElementById('showVideo'); if(b && b.textContent.includes('보기')) b.click();})()")
        time.sleep(1)

    def at(t, name):
        js("(()=>{const v=document.getElementById('vid'); if(v && !v.paused) document.getElementById('playPause').click();})()")
        js(f"(()=>{{const s=document.getElementById('videoSeek'); s.value={t}; s.dispatchEvent(new Event('input',{{bubbles:true}})); s.dispatchEvent(new Event('change',{{bubbles:true}}));}})()")
        time.sleep(3)
        log(name, js("(()=>{const v=document.getElementById('vid');return v?[v.currentTime,v.paused,v.readyState]:null})()"))
        shot(name)

    cmd('Page.navigate', url='http://127.0.0.1:8000/')
    time.sleep(6)
    def clickText(t):
        return js("(()=>{const b=[...document.querySelectorAll('button')].find(b=>b.offsetWidth&&b.textContent.trim()==='%s'); if(b){b.click();return true} return false})()" % t)
    log('sim', clickText('시뮬레이션')); time.sleep(1)
    log('multi', js("(()=>{const b=document.getElementById('simDemoBtn'); if(b && b.textContent.includes('다인원')) b.click(); return b&&b.textContent})()")); time.sleep(1)
    log('auto', js("(()=>{const b=document.getElementById('autoDemoBtn'); b.click(); return b.textContent})()"))
    for k, wait in enumerate((7, 5, 5)):
        time.sleep(wait)
        js("(()=>{const d=document.getElementById('simDock'); if(d) d.style.visibility='hidden';})()")
        time.sleep(0.4)
        shot(f'SIM_{k}.png')
        js("(()=>{const d=document.getElementById('simDock'); if(d) d.style.visibility='';})()")
    log('report', clickText('관람 리포트')); time.sleep(2)
    shot('REPORT.png')
    log('done')
finally:
    proc.terminate()
