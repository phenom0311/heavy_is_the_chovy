// 부스 구역 연동: 구역(이름·3D 위치·크기)만 알면 시선 판정이 된다. 점지도는 보기용(기본 끔).
//  ① 장면 고르기: 공간 스캔 결과(scene/*.json) 또는 '직접 배치'(이름만 넣으면 카메라 기준으로 위치 계산)
//  ② 보정: 거리(1m) · 렌즈(2초)  ③ 실시간: 시선 선 + 지금 보는 구역 사진 + 누적
// 시선 계산은 booth_gaze_demo.html의 3D 모드(booth-gaze 이벤트)를 그대로 사용.
document.addEventListener('DOMContentLoaded', () => {
  const $ = s => document.querySelector(s);
  const PALETTE = ['#58a6ff', '#3fb950', '#f778ba', '#d29922', '#a371f7', '#39c5cf', '#ff7b72', '#e3b341'];
  let scene = null, last = null, view = {az: 0.3, el: 0.18, dist: 1.0}, drawReq = false, showPts = false, ptsCache = null, ptsKey = '';
  const imgs = {};

  // ---------- 화면 ----------
  const card = document.createElement('section');
  card.className = 'card scene-card'; card.id = 'sceneCard';
  card.innerHTML = `
    <div class="service-card-heading"><h3>부스 구역 · 지금 보는 곳</h3><span id="sceneBadge">구역 없음</span></div>
    <div class="scene-steps">
      <label>① 장면 <select id="sceneSel"><option value="">불러오는 중…</option></select></label>
      <input type="file" id="sceneFile" accept=".json" hidden>
      <button type="button" id="sceneDist">② 거리 보정 (1m에 서서)</button>
      <button type="button" id="sceneLens">③ 렌즈 보정 (렌즈 2초 보기)</button>
      <label class="scene-chk"><input type="checkbox" id="scenePts"> 점지도 보기</label>
    </div>
    <div class="scene-quick" id="sceneQuick" hidden>
      <label>구역 이름(왼쪽부터, 쉼표) <input id="qNames" value="A, B, C, D"></label>
      <label>카메라 위치 <select id="qCam"></select></label>
      <label>구역 간격 <input id="qGap" type="number" value="60" min="10" max="300"> cm</label>
      <label>구역 높이 <input id="qH" type="number" value="50" min="10" max="300"> cm</label>
      <label>카메라 대비 높이 <input id="qY" type="number" value="0" min="-150" max="200"> cm</label>
      <button type="button" class="primary" id="qGo">이 배치로 시작</button>
      <p class="scene-status">스캔 없이도 됩니다: 카메라를 기준으로 구역 중심을 간격만큼 좌우에 놓고(카메라 자리는 비움), 각 구역 폭 = 간격.</p>
    </div>
    <div class="scene-grid">
      <div class="scene-3d"><canvas id="sceneCanvas"></canvas><div class="scene-hint">드래그로 회전 · 휠로 확대</div></div>
      <div class="scene-focus" id="sceneFocus"><div class="scene-idle">장면을 고르고 카메라를 켜세요</div></div>
    </div>
    <p class="scene-status" id="sceneStatus"></p>`;
  ($('#service-live') || $('main')).prepend(card);
  const cv = $('#sceneCanvas'), ctx = cv.getContext('2d');
  // 3D 부스 판정이 기본 (4분할은 설정에서 고를 수 있게 남겨둠)
  const ms = $('#modeSel'); if (ms) { ms.value = 'b3d'; ms.dispatchEvent(new Event('change')); }

  // ---------- 공간 스캔 탭: Python 스캔 앱(127.0.0.1:7860)을 이 페이지 안에 띄움 ----------
  const nav = $('.service-nav'), main = $('main');
  const scanBtn = document.createElement('button'); scanBtn.type = 'button'; scanBtn.dataset.page = 'scan';
  scanBtn.setAttribute('aria-pressed', 'false'); scanBtn.textContent = '공간 스캔';
  const scanPage = document.createElement('section'); scanPage.id = 'service-scan'; scanPage.className = 'service-page scan-page'; scanPage.hidden = true;
  const scanUrl = `http://${location.hostname || '127.0.0.1'}:7860`;
  scanPage.innerHTML = `<div class="card"><div class="service-card-heading"><h3>공간 스캔 — 사진·영상으로 부스 구역 만들기</h3><span id="scanState">연결 확인 중</span></div>
    <ol class="scan-steps"><li>부스 사진 여러 장 또는 영상(좌→우로 천천히)을 넣고 <b>3D 복원</b></li><li>사진 속 <b>정면 카메라 위치</b> 클릭</li>
    <li><b>내용 기반 자동 구역</b> 또는 물건마다 <b>구역 중심 찍기</b> → 표에서 이름 수정</li><li><b>배치 저장</b> → '실시간 관찰'의 장면이 자동으로 바뀝니다</li></ol>
    <iframe id="scanFrame" title="공간 스캔"></iframe>
    <p class="scene-status" id="scanHelp">스캔 앱이 꺼져 있으면 run_scan.bat을 실행하세요(run_web.bat이 같이 켭니다). 새 창: <a href="${scanUrl}" target="_blank" rel="noopener">${scanUrl}</a></p></div>`;
  if (nav && main) {
    nav.insertBefore(scanBtn, nav.querySelector('[data-page="live"]'));
    main.append(scanPage);
    const others = () => [...main.children].filter(el => el !== scanPage);
    let hiddenBefore = [];
    scanBtn.onclick = () => {
      hiddenBefore = others().map(el => [el, el.hidden]); others().forEach(el => el.hidden = true);
      $('.service-heading') && ($('.service-heading').hidden = true);
      scanPage.hidden = false; main.classList.add('is-scan');
      nav.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b === scanBtn)));
      const fr = $('#scanFrame'); if (!fr.src) fr.src = scanUrl;
      fetch(scanUrl, {mode: 'no-cors'}).then(() => $('#scanState').textContent = '스캔 앱 연결됨')
        .catch(() => $('#scanState').textContent = '스캔 앱 꺼짐 → run_scan.bat');
    };
    nav.querySelectorAll('button').forEach(b => { if (b !== scanBtn) b.addEventListener('click', () => {
      if (scanPage.hidden) return; scanPage.hidden = true; main.classList.remove('is-scan');
      $('.service-heading') && ($('.service-heading').hidden = false); }, true); });
  }
  $('#sceneDist').onclick = () => window.boothGaze?.calibrateDistance();
  $('#sceneLens').onclick = () => window.boothGaze?.calibrateLens();
  $('#scenePts').onchange = e => { showPts = e.target.checked; redraw(); };
  $('#sceneFile').onchange = async e => { const f = e.target.files[0]; if (f) useScene(JSON.parse(await f.text()), f.name); };

  // ---------- ① 장면 ----------
  function useScene(s, src) {
    scene = s; ptsCache = null;
    s.zones.forEach((z, k) => { z.color ||= PALETTE[k % PALETTE.length];
      if (z.img && !imgs[z.img]) { const im = new Image(); im.onload = redraw; im.src = z.img; imgs[z.img] = im; } });
    window.boothGaze?.setZones(s.zones);
    $('#sceneBadge').textContent = `${s.title || '장면'} · 구역 ${s.zones.length}개`;
    $('#sceneStatus').textContent = `${src} · 구역: ${s.zones.map(z => `${z.name}(${z.x.toFixed(0)}cm)`).join(' · ')} · 3D 부스 모드로 판정`;
    $('#scenePts').disabled = !s.points?.x?.length;
    fit(); redraw(); focus();
  }
  const sel = $('#sceneSel');
  sel.onchange = async () => {
    $('#sceneQuick').hidden = sel.value !== '__quick';
    if (sel.value === '__file') { $('#sceneFile').click(); return; }
    if (sel.value === '__quick' || !sel.value) return;
    try { useScene(await (await fetch('scene/' + sel.value, {cache: 'no-store'})).json(), sel.value); }
    catch { $('#sceneStatus').textContent = `scene/${sel.value}을 읽지 못했습니다.`; }
  };
  let indexSig = '';
  const loadIndex = () => fetch('scene/index.json', {cache: 'no-store'}).then(r => r.ok ? r.json() : []).catch(() => []);
  setInterval(() => loadIndex().then(list => {                 // 스캔 앱에서 '배치 저장'하면 자동 반영
    const sig = JSON.stringify(list); if (!indexSig || sig === indexSig) return; indexSig = sig;
    const newest = list.reduce((a, b) => ((b.t || 0) > (a?.t || 0) ? b : a), null);
    fillSel(list); if (newest) { sel.value = newest.file; sel.dispatchEvent(new Event('change'));
      $('#sceneStatus').textContent = `새 스캔 결과를 불러왔습니다: ${newest.title}`; }
  }), 3000);
  const fillSel = list => { const cur = sel.value; sel.innerHTML = list.map(x => `<option value="${x.file}">${x.title}</option>`).join('') +
    '<option value="__quick">직접 배치 (스캔 없이)</option><option value="__file">파일에서 불러오기…</option>'; if (cur) sel.value = cur; };
  loadIndex()
    .then(list => { indexSig = JSON.stringify(list);
      sel.innerHTML = list.map(x => `<option value="${x.file}">${x.title}</option>`).join('') +
        '<option value="__quick">직접 배치 (스캔 없이)</option><option value="__file">파일에서 불러오기…</option>';
      if (list.length) sel.dispatchEvent(new Event('change'));
      else { sel.value = '__quick'; $('#sceneQuick').hidden = false; $('#sceneStatus').textContent = "공간 스캔 앱에서 '배치 저장'을 하면 여기에 장면이 생깁니다. 지금은 직접 배치로 시작할 수 있습니다."; }
    });
  // 직접 배치: 이름만 넣으면 카메라 기준 위치를 계산
  const qCamOpts = () => { const n = names().length; $('#qCam').innerHTML = Array.from({length: n + 1}, (_, i) =>
    `<option value="${i}" ${i === Math.ceil(n / 2) ? 'selected' : ''}>${i === 0 ? '맨 왼쪽' : i === n ? '맨 오른쪽' : `${names()[i - 1]}와 ${names()[i]} 사이`}</option>`).join(''); };
  const names = () => $('#qNames').value.split(',').map(s => s.trim()).filter(Boolean);
  $('#qNames').oninput = qCamOpts; qCamOpts();
  $('#qGo').onclick = () => {
    const ns = names(), cam = +$('#qCam').value, gap = +$('#qGap').value || 60, h = +$('#qH').value || 50, y = +$('#qY').value || 0;
    const zones = ns.map((name, i) => { const k = i < cam ? i - cam : i - cam + 1;     // 카메라 자리(0)는 비움
      return {name, x: k * gap, y, d: 0, w: gap, h, color: PALETTE[i % PALETTE.length]}; });
    useScene({title: '직접 배치', zones}, '직접 배치');
  };

  // ---------- 시선 이벤트 ----------
  document.addEventListener('booth-gaze', e => { last = e.detail; redraw(); focus(); });

  // ---------- 3D (구역 판 + 사람 + 시선. 점지도는 켰을 때만, 시점이 바뀔 때만 다시 그림) ----------
  let target = [0, 0, 60], radius = 320;
  function fit() {
    const xs = scene.zones.flatMap(z => [z.x - z.w / 2, z.x + z.w / 2]), ys = scene.zones.map(z => z.y);
    const span = Math.max(...xs, 0) - Math.min(...xs, 0);
    target = [(Math.min(...xs, 0) + Math.max(...xs, 0)) / 2, ys.reduce((a, b) => a + b, 0) / ys.length, 70];
    radius = Math.max(200, span * 0.8);
  }
  function camera() {
    const r = radius * view.dist, c = [target[0] + r * Math.sin(view.az) * Math.cos(view.el), target[1] + r * Math.sin(view.el),
      target[2] + r * Math.cos(view.az) * Math.cos(view.el)];
    const sub = (a, b) => a.map((v, i) => v - b[i]), nrm = a => { const l = Math.hypot(...a) || 1; return a.map(v => v / l); };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const fwd = nrm(sub(target, c)), right = nrm(cross(fwd, [0, 1, 0])), up = cross(right, fwd), f = cv.width * 0.85;
    return p => { const v = sub(p, c), z = v[0] * fwd[0] + v[1] * fwd[1] + v[2] * fwd[2];
      return z < 5 ? null : [cv.width / 2 + f * (v[0] * right[0] + v[1] * right[1] + v[2] * right[2]) / z,
                             cv.height / 2 - f * (v[0] * up[0] + v[1] * up[1] + v[2] * up[2]) / z, z]; };
  }
  function seg(P, a, b) { const p = P(a), q = P(b); if (!p || !q) return; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); }
  function redraw() { if (drawReq) return; drawReq = true; requestAnimationFrame(() => { drawReq = false; draw(); }); }
  function draw() {
    const r = cv.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1), W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
    if (W && (cv.width !== W || cv.height !== H)) { cv.width = W; cv.height = H; ptsCache = null; }
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = '#0b1220'; ctx.fillRect(0, 0, cv.width, cv.height);
    if (!scene) return;
    const P = camera();
    if (showPts && scene.points?.x?.length) {
      const key = [view.az, view.el, view.dist, W, H].join();
      if (!ptsCache || ptsKey !== key) { ptsKey = key; ptsCache = document.createElement('canvas'); ptsCache.width = W; ptsCache.height = H;
        const c = ptsCache.getContext('2d'), pt = scene.points; c.globalAlpha = .55;
        for (let i = 0; i < pt.x.length; i += 2) { const q = P([pt.x[i], pt.y[i], pt.d[i]]); if (!q) continue; c.fillStyle = pt.c[i]; c.fillRect(q[0], q[1], 2 * dpr, 2 * dpr); } }
      ctx.drawImage(ptsCache, 0, 0);
    }
    // 바닥 격자(카메라 기준 50cm) — 거리감
    const fy = Math.min(...scene.zones.map(z => z.y - z.h / 2), 0) - 70;
    ctx.strokeStyle = 'rgba(255,255,255,.07)'; ctx.lineWidth = 1;
    for (let x = -300; x <= 300; x += 50) seg(P, [x, fy, -40], [x, fy, 320]);
    for (let d = -40; d <= 320; d += 40) seg(P, [-300, fy, d], [300, fy, d]);
    const looking = new Set((last?.people || []).map(p => p.hit).filter(Boolean));
    // 구역 = 사진을 붙인 판
    for (const z of scene.zones) {
      const tl = P([z.x - z.w / 2, z.y + z.h / 2, z.d]), tr = P([z.x + z.w / 2, z.y + z.h / 2, z.d]),
            br = P([z.x + z.w / 2, z.y - z.h / 2, z.d]), bl = P([z.x - z.w / 2, z.y - z.h / 2, z.d]);
      if (!tl || !tr || !br || !bl) continue;
      const on = looking.has(z.name), im = z.img && imgs[z.img];
      ctx.save();
      ctx.beginPath(); [tl, tr, br, bl].forEach((q, i) => i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])); ctx.closePath();
      if (im && im.complete && im.naturalWidth) {
        ctx.save(); ctx.clip(); ctx.globalAlpha = on ? 1 : .5;
        ctx.setTransform((tr[0] - tl[0]) / im.naturalWidth, (tr[1] - tl[1]) / im.naturalWidth, (bl[0] - tl[0]) / im.naturalHeight, (bl[1] - tl[1]) / im.naturalHeight, tl[0], tl[1]);
        ctx.drawImage(im, 0, 0); ctx.restore();
      } else { ctx.fillStyle = z.color + (on ? 'cc' : '33'); ctx.fill(); }
      ctx.lineWidth = (on ? 4 : 2) * dpr; ctx.strokeStyle = z.color;
      if (on) { ctx.shadowColor = z.color; ctx.shadowBlur = 26 * dpr; }
      ctx.stroke(); ctx.restore();
      ctx.font = `bold ${(on ? 17 : 13) * dpr}px sans-serif`; ctx.fillStyle = z.color; ctx.textAlign = 'center';
      ctx.fillText(z.name, (tl[0] + tr[0]) / 2, Math.min(tl[1], tr[1]) - 6 * dpr); ctx.textAlign = 'left';
    }
    // 정면 카메라
    const c0 = P([0, 0, 0]);
    if (c0) { ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.moveTo(c0[0], c0[1] - 7 * dpr); ctx.lineTo(c0[0] + 7 * dpr, c0[1]); ctx.lineTo(c0[0], c0[1] + 7 * dpr); ctx.lineTo(c0[0] - 7 * dpr, c0[1]); ctx.fill();
      ctx.font = `${11 * dpr}px sans-serif`; ctx.fillText('카메라', c0[0] + 9 * dpr, c0[1] + 14 * dpr); }
    // 사람 + 시선
    for (const p of last?.people || []) {
      const z = scene.zones.find(q => q.name === p.hit), col = z ? z.color : '#c9d1d9';
      let t = 250;
      if (z) { const v = [z.x - p.H[0], z.y - p.H[1], z.d - p.H[2]]; t = Math.max(30, v[0] * p.r[0] + v[1] * p.r[1] + v[2] * p.r[2]); }
      else if (p.r[2] < -0.05) t = Math.min(350, -p.H[2] / p.r[2]);
      const e = p.H.map((v, i) => v + p.r[i] * t), h = P(p.H), ee = P(e), ft = P([p.H[0], fy, p.H[2]]);
      if (h && ft) { ctx.strokeStyle = 'rgba(220,226,235,.4)'; ctx.lineWidth = 5 * dpr; ctx.beginPath(); ctx.moveTo(h[0], h[1]); ctx.lineTo(ft[0], ft[1]); ctx.stroke();
        ctx.fillStyle = 'rgba(220,226,235,.15)'; ctx.beginPath(); ctx.ellipse(ft[0], ft[1], 16 * dpr, 6 * dpr, 0, 0, 7); ctx.fill(); }
      if (h && ee) { ctx.strokeStyle = col; ctx.lineWidth = 5 * dpr; ctx.setLineDash(z ? [] : [10 * dpr, 8 * dpr]);
        ctx.beginPath(); ctx.moveTo(h[0], h[1]); ctx.lineTo(ee[0], ee[1]); ctx.stroke(); ctx.setLineDash([]);
        if (z) { ctx.beginPath(); ctx.arc(ee[0], ee[1], 8 * dpr, 0, 7); ctx.stroke(); } }
      if (h) { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(h[0], h[1], 10 * dpr, 0, 7); ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2 * dpr; ctx.stroke();
        ctx.fillStyle = '#fff'; ctx.font = `bold ${12 * dpr}px sans-serif`; ctx.fillText(`#${p.id} · ${Math.hypot(...p.H).toFixed(0)}cm`, h[0] + 13 * dpr, h[1] - 8 * dpr); }
    }
  }
  function focus() {
    const box = $('#sceneFocus'), p = (last?.people || []).find(q => q.main) || last?.people?.[0];
    const z = p && scene ? scene.zones.find(q => q.name === p.hit) : null;
    box.style.setProperty('--zc', z ? z.color : 'transparent'); box.classList.toggle('on', !!z);
    const key = !scene ? 'noscene' : z ? z.name : (p ? 'none' : 'idle');
    if (box.dataset.key !== key) {
      box.dataset.key = key;
      box.innerHTML = !scene ? '<div class="scene-idle">① 장면을 고르세요</div>'
        : !p ? '<div class="scene-idle">카메라를 켜면 시선을 추적합니다</div>'
        : !z ? '<div class="scene-idle">어느 구역도 보고 있지 않음</div>'
        : `<div class="scene-who">방문객 #${p.id}이 지금 보는 곳</div><div class="scene-name" style="color:${z.color}">${z.name}</div>
           ${z.img ? `<img src="${z.img}" alt="${z.name} 구역 사진">` : `<div class="scene-swatch" style="background:${z.color}"></div>`}<div class="scene-sec" id="sceneSec"></div>`;
    }
    const s = $('#sceneSec'); if (s && p && z) s.textContent = `${p.since.toFixed(1)}초째 · 누적 ${(last.totals?.[z.name] || 0).toFixed(1)}초`;
  }
  // ---------- 회전·확대 ----------
  let drag = null;
  cv.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY, view.az, view.el]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', e => { if (!drag) return; view.az = drag[2] - (e.clientX - drag[0]) * 0.006;
    view.el = Math.max(-0.2, Math.min(1.3, drag[3] + (e.clientY - drag[1]) * 0.006)); redraw(); });
  cv.addEventListener('pointerup', () => drag = null);
  cv.addEventListener('wheel', e => { e.preventDefault(); view.dist = Math.max(0.35, Math.min(2.5, view.dist * (e.deltaY > 0 ? 1.1 : 0.9))); redraw(); }, {passive: false});
  new ResizeObserver(redraw).observe(cv);
});
