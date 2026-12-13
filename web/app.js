// EyeView (아이뷰) — 실시간 3D 다인원 시선 추적 · 정확도 검증 · 전시 통계
import { BoothViewer3D } from './viewer3d.js';

const $ = s => document.querySelector(s);
const PAL = ['#4c8dff', '#3fcf8e', '#ff7ab6', '#f5b041', '#a58bff', '#3fd0d8', '#ff7a6b', '#e7c94a'];
const R2D = 180 / Math.PI, D2R = Math.PI / 180;

const viewer = new BoothViewer3D($('#booth3d'));

const state = {
  scene: null,
  file: null,
  src: 'server_cam',
  samples: [],
  running: false,
  ws: null,
  selectedId: null,
  verifyHistory: [],
  liveState: {
    people: [],
    active_count: 0,
    total_visitors: 0,
    totals: {},
    unique_counts: {},
    fixations: {},
    transitions: [],
    alerts: [],
    heatmap: [],
    fps: 0,
  },
  videoData: null,
  videoFile: null,
  simMulti: false,
};

window.eyeview = state;

const toast = (msg, ms = 2800) => {
  const t = $('#toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { t.hidden = true; }, ms);
};

const products = () => (state.scene?.zones || []).filter(z => !z.cam && z.name !== '카메라');
const zoneByName = n => (state.scene?.zones || []).find(z => z.name === n);
const chip = n => {
  const z = zoneByName(n);
  return `<span class="chip" style="background:${z?.color || '#5a687d'}">${n}</span>`;
};

/* ───────── 설정 팝오버 ───────── */
$('#gearBtn').onclick = e => {
  e.stopPropagation();
  $('#gearPop').hidden = !$('#gearPop').hidden;
};
$('#gearPop').onclick = e => e.stopPropagation();
document.addEventListener('click', () => { $('#gearPop').hidden = true; });

/* ───────── 시스템 · 카메라 · 장면 ───────── */
async function loadSystem() {
  try {
    const sys = await fetch('/api/system').then(r => r.json());
    const pill = $('#sysPill');
    if (sys.cuda) {
      pill.textContent = `${sys.gpu_name || 'CUDA GPU'} · ON`;
      pill.classList.remove('cpu');
    } else {
      pill.textContent = 'CPU';
      pill.classList.add('cpu');
    }
  } catch {
    $('#sysPill').textContent = 'OFFLINE';
  }
}

async function probeCameras() {
  const sel = $('#camSel');
  sel.innerHTML = '<option value="0">탐색 중…</option>';
  try {
    const { cameras } = await fetch('/api/cameras').then(r => r.json());
    if (!cameras?.length) {
      sel.innerHTML = '<option value="0">카메라 0 (기본)</option>';
      return;
    }
    let html = cameras.map(c => `<option value="${c.id}">CAM ${c.id} (${c.w}×${c.h})</option>`).join('');
    if (cameras.length >= 2) {
      const all = cameras.slice(0, 2).map(c => c.id).join(',');
      html = `<option value="${all}">다중 (${cameras.slice(0, 2).map(c => 'CAM' + c.id).join('+')})</option>` + html;
    }
    sel.innerHTML = html;
  } catch {
    sel.innerHTML = '<option value="0">카메라 0 (기본)</option>';
  }
}

async function loadScenes() {
  const list = await fetch('/api/scenes', { cache: 'no-store' }).then(r => r.ok ? r.json() : []).catch(() => []);
  $('#sceneSel').innerHTML = list.map(s => `<option value="${s.file}">${s.title}</option>`).join('')
    || '<option value="">장면 없음</option>';
  return list;
}

async function loadSamples() {
  state.samples = await fetch('/samples/index.json', { cache: 'no-store' }).then(r => r.ok ? r.json() : []).catch(() => []);
}

function renderSamples() {
  const mine = state.samples.filter(v => !v.scene || v.scene === state.file);
  $('#videoSel').innerHTML = mine.map(v => `<option value="${v.file}">${v.title}</option>`).join('')
    + '<option value="__file">내 PC 영상 선택…</option>';
  state.videoFile = null;
}

async function useScene(file) {
  if (!file) return;
  const s = await fetch('/scenes/' + file, { cache: 'no-store' }).then(r => r.json());
  let ci = 0;
  (s.zones || []).forEach(z => {
    z.cam = z.name === '카메라';
    if (!z.color) z.color = z.cam ? '#8592a6' : PAL[ci++ % PAL.length];
    else if (!z.cam) ci++;
  });
  state.scene = s;
  state.file = file;
  viewer.setScene(s);
  renderSamples();

  const ps = products();
  const opts = ps.map(z => `<option value="${z.name}">${z.name}</option>`).join('');
  $('#simTarget').innerHTML = opts;
  $('#verifyZoneSel').innerHTML = opts;
  resetLocalStats();

  await fetch('/api/gaze/scene', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file, tol: +$('#tolSlider').value }),
  }).catch(() => {});

  if (state.src === 'sim') updateSim();
}

function resetLocalStats() {
  const initTotals = {};
  const initCounts = {};
  products().forEach(z => { initTotals[z.name] = 0; initCounts[z.name] = 0; });
  state.liveState = {
    people: [],
    active_count: 0,
    total_visitors: 0,
    totals: initTotals,
    unique_counts: initCounts,
    fixations: { ...initCounts },
    transitions: [],
    alerts: [],
    heatmap: [],
    fps: 0,
  };
  state.selectedId = null;
  renderDashboard();
}

$('#sceneSel').onchange = e => useScene(e.target.value);
$('#probeBtn').onclick = probeCameras;

/* ───────── 소스 전환 ───────── */
function setSource(src) {
  stopAll();
  state.src = src;
  document.querySelectorAll('#srcSeg button').forEach(b => b.classList.toggle('on', b.dataset.src === src));
  $('#videoGroup').hidden = src !== 'video';
  $('#simDock').hidden = src !== 'sim';
  $('#lensBtn').hidden = src !== 'server_cam';
  $('#quickVerifyBtn').hidden = src !== 'server_cam';
  $('#tlRow').hidden = src !== 'video';
  $('#tlPh').hidden = src !== 'video';
  $('#tlCard').hidden = src !== 'video' && $('#alertStrip').hidden;
  $('#runBtn').hidden = src === 'sim';
  $('#runBtn').textContent = src === 'video' ? '영상 분석' : '▶ 시선 추적 시작';

  if (src === 'sim') {
    $('#pip').classList.add('empty');
    updateSim();
  }
}

document.querySelectorAll('#srcSeg button').forEach(b => { b.onclick = () => setSource(b.dataset.src); });

$('#videoSel').onchange = e => {
  if (e.target.value === '__file') {
    const inp = document.createElement('input');
    inp.type = 'file';
    inp.accept = 'video/*';
    inp.onchange = () => {
      const f = inp.files[0];
      if (!f) return;
      state.videoFile = f;
      const opt = document.createElement('option');
      opt.value = '__local';
      opt.textContent = f.name;
      $('#videoSel').prepend(opt);
      $('#videoSel').value = '__local';
    };
    inp.click();
  } else if (e.target.value !== '__local') {
    state.videoFile = null;
  }
};

/* ───────── 실시간 카메라 WebSocket ───────── */
function openWS() {
  if (state.ws && state.ws.readyState <= 1) return state.ws;
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/gaze`);
  ws.onmessage = ev => applyLivePayload(JSON.parse(ev.data));
  ws.onclose = () => { if (state.ws === ws) state.ws = null; };
  state.ws = ws;
  return ws;
}

function applyLivePayload(d) {
  if (d.calib_msg) toast(d.calib_msg, 3400);
  if (d.verify_result) {
    const v = d.verify_result;
    toast(v.msg, 4500);
    if (v.ok) {
      state.verifyHistory.unshift(v);
      renderVerifyBox(v);
    }
  }
  if (d.preview) {
    $('#pip').classList.remove('empty');
    $('#livePreview').hidden = false;
    $('#vid').hidden = true;
    $('#ov').hidden = true;
    $('#livePreview').src = d.preview;
    $('#pipBadge').textContent = `LIVE · ${d.fps || 0} FPS`;
  }
  state.liveState = { ...state.liveState, ...d };
  viewer.updateLive(d.people || [], d.heatmap || []);
  renderDashboard();
}

async function startServerCam() {
  if (state.running) { stopAll(); return; }
  const cams = ($('#camSel').value || '0').split(',').map(Number);
  $('#runBtn').disabled = true;
  $('#runBtn').textContent = '카메라 여는 중…';
  try {
    const r = await fetch('/api/gaze/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cams,
        scene: state.file,
        tol: +$('#tolSlider').value,
        privacy_blur: $('#blurChk').checked,
        flips: cams.map(() => ({ x: $('#flipChk').checked, y: false })),
      }),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || '카메라 시작 실패');
    state.running = true;
    $('#runBtn').textContent = '■ 추적 중지';
    openWS();
    toast('실시간 다인원 추적 시작 — 안정화를 위해 🎯 3초 시선 맞추기를 권장합니다');
  } catch (err) {
    toast(err.message, 3600);
    $('#runBtn').textContent = '▶ 시선 추적 시작';
  }
  $('#runBtn').disabled = false;
}

/* ───────── 녹화 영상 분석 ───────── */
async function analyzeVideo() {
  const val = $('#videoSel').value;
  if (!val) return;
  stopAll();
  const fd = new FormData();
  fd.append('scene_file', state.file || '');
  fd.append('tol', String($('#tolSlider').value));
  fd.append('flip_x', String($('#flipChk').checked));

  let videoUrl = '';
  if (state.videoFile) {
    fd.append('file', state.videoFile);
    videoUrl = URL.createObjectURL(state.videoFile);
  } else {
    fd.append('sample_key', val);
    videoUrl = '/samples/' + val;
  }

  $('#prog').hidden = false;
  $('#prog i').style.width = '40%';
  $('#prog b').textContent = '분석 중…';
  $('#runBtn').disabled = true;

  try {
    const res = await fetch('/api/gaze/analyze_video', { method: 'POST', body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || '영상 분석 실패');
    state.videoData = data;
    $('#prog i').style.width = '100%';
    $('#prog b').textContent = '완료';

    $('#pip').classList.remove('empty');
    $('#livePreview').hidden = true;
    const vid = $('#vid');
    vid.hidden = false;
    $('#ov').hidden = true;
    vid.src = videoUrl;
    vid.currentTime = 0;
    vid.loop = true;
    await vid.play().catch(() => {});
    $('#pipBadge').textContent = `VIDEO · ${data.summary?.total_visitors || 1}명`;
    drawTimeline(data);
    toast(`영상 분석 완료 · 감지 인원 ${data.summary?.total_visitors || 0}명`);
  } catch (err) {
    toast(err.message, 3600);
  }
  setTimeout(() => { $('#prog').hidden = true; }, 700);
  $('#runBtn').disabled = false;
}

function drawTimeline(data) {
  const tl = $('#tlPred');
  const frames = data?.frames || [];
  const D = data?.duration || 1;
  if (!frames.length) { tl.innerHTML = ''; return; }
  const segs = [];
  frames.forEach((f, i) => {
    const lead = f.people?.[0]?.looking_at || null;
    const t1 = frames[i + 1]?.t ?? D;
    const last = segs[segs.length - 1];
    if (last && last.z === lead) last.b = t1;
    else segs.push({ z: lead, a: f.t, b: t1 });
  });
  tl.innerHTML = segs.filter(g => g.z).map(g => {
    const z = zoneByName(g.z);
    return `<i style="left:${g.a / D * 100}%;width:${(g.b - g.a) / D * 100}%;background:${z?.color || '#4c8dff'}">${(g.b - g.a) / D > .06 ? `<em>${g.z}</em>` : ''}</i>`;
  }).join('');
}

$('#tlPred').onclick = e => {
  const vid = $('#vid');
  if (!vid.duration) return;
  const r = e.currentTarget.getBoundingClientRect();
  vid.currentTime = (e.clientX - r.left) / r.width * vid.duration;
};

function videoTick() {
  if (state.src === 'video' && state.videoData?.frames?.length) {
    const vid = $('#vid');
    const t = vid.currentTime || 0;
    const frames = state.videoData.frames;
    let best = frames[0];
    for (let i = 0; i < frames.length; i++) {
      if (frames[i].t <= t) best = frames[i];
      else break;
    }
    const tl = $('#tlPred');
    if (tl.offsetWidth) {
      $('#tlPh').style.left = (tl.offsetLeft + tl.offsetWidth * (t / (state.videoData.duration || vid.duration || 1))) + 'px';
    }
    if (best && state._lastVidT !== best.t) {
      state._lastVidT = best.t;
      const sum = state.videoData.summary || {};
      state.liveState = {
        ...state.liveState,
        people: best.people || [],
        active_count: (best.people || []).length,
        total_visitors: sum.total_visitors || (best.people || []).length,
        totals: best.totals || sum.totals || {},
        unique_counts: sum.unique_counts || {},
        fixations: sum.fixations || {},
        transitions: sum.transitions || [],
      };
      viewer.updateLive(best.people || [], []);
      renderDashboard();
    }
  }
  requestAnimationFrame(videoTick);
}
videoTick();

/* ───────── 시뮬레이션 ───────── */
function rayFrom(y, p) {
  return [Math.sin(y * D2R) * Math.cos(p * D2R), Math.sin(p * D2R), -Math.cos(y * D2R) * Math.cos(p * D2R)];
}

function judgeClient3D(head, ray, zones, tolDeg) {
  let best = null, bestAng = 180, bestPt = null, bestScore = 1e9;
  for (const z of zones) {
    if (z.cam || z.name === '카메라') continue;
    const yaw = (z.yaw || 0) * D2R;
    const right = [Math.cos(yaw), 0, -Math.sin(yaw)];
    const normal = [Math.sin(yaw), 0, Math.cos(yaw)];
    const ctr = [z.x, z.y, z.d];
    const denom = ray[0] * normal[0] + ray[1] * normal[1] + ray[2] * normal[2];
    const diffC = [ctr[0] - head[0], ctr[1] - head[1], ctr[2] - head[2]];
    const t = Math.abs(denom) > 1e-4 ? (diffC[0] * normal[0] + diffC[1] * normal[1] + diffC[2] * normal[2]) / denom : -1;
    let q = ctr, inside = false, pPlane = null;
    if (t > 5) {
      pPlane = [head[0] + t * ray[0], head[1] + t * ray[1], head[2] + t * ray[2]];
      const rel = [pPlane[0] - ctr[0], pPlane[1] - ctr[1], pPlane[2] - ctr[2]];
      const u = rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2];
      const v = rel[1];
      const hw = z.w / 2, hh = z.h / 2;
      inside = Math.abs(u) <= hw && Math.abs(v) <= hh;
      const uc = Math.max(-hw, Math.min(hw, u)), vc = Math.max(-hh, Math.min(hh, v));
      q = [ctr[0] + uc * right[0], ctr[1] + vc, ctr[2] + uc * right[2]];
    }
    const vq = [q[0] - head[0], q[1] - head[1], q[2] - head[2]];
    const dq = Math.hypot(...vq) || 1;
    const angEdge = inside ? 0 : Math.acos(Math.max(-1, Math.min(1, (vq[0] * ray[0] + vq[1] * ray[1] + vq[2] * ray[2]) / dq))) * R2D;
    const dc = Math.hypot(...diffC) || 1;
    const angCtr = Math.acos(Math.max(-1, Math.min(1, (diffC[0] * ray[0] + diffC[1] * ray[1] + diffC[2] * ray[2]) / dc))) * R2D;
    const sc = angEdge + 0.02 * angCtr;
    if (sc < bestScore) { bestScore = sc; best = z; bestAng = angEdge; bestPt = inside ? pPlane : q; }
  }
  return best && bestAng <= tolDeg ? { zone: best, ang: bestAng, pt: bestPt } : { zone: null, ang: bestAng, pt: bestPt };
}

function updateSim() {
  if (state.src !== 'sim' || !state.scene) return;
  const x = +$('#simX').value, d = +$('#simD').value, y = +$('#simY').value;
  const yaw = +$('#simYaw').value, pitch = +$('#simPitch').value, tol = +$('#tolSlider').value;
  $('#simXv').textContent = `${x}cm`;
  $('#simDv').textContent = `${d}cm`;
  $('#simYv').textContent = `${y}cm`;
  $('#simYawv').textContent = `${yaw}°`;
  $('#simPitchv').textContent = `${pitch}°`;

  const ps = products();
  const mkSimPerson = (id, hx, hy, hd, syaw, spitch, sec) => {
    const r = rayFrom(syaw, spitch);
    const hit = judgeClient3D([hx, hy, hd], r, ps, tol);
    return {
      id,
      pos_cm: [hx, hy, hd],
      yaw: syaw,
      pitch: spitch,
      ray: r,
      hit_cm: hit.pt ? hit.pt.map(v => Math.round(v * 10) / 10) : null,
      ang_err: Math.round(hit.ang * 10) / 10,
      looking_at: hit.zone?.name || null,
      cur_sec: sec,
      dwell: hit.zone ? { [hit.zone.name]: sec } : {},
      seq: hit.zone ? [hit.zone.name] : [],
      best_cam: 'SIM',
      gaze_state: 'FIXATION',
      jitter_deg: 0.2,
    };
  };

  const ppl = [mkSimPerson(1, x, y, d, yaw, pitch, 3.2)];
  if (state.simMulti && ps.length >= 2) {
    const z2 = ps[Math.min(1, ps.length - 1)];
    const h2 = [55, 20, 175];
    const v2 = [z2.x - h2[0], z2.y - h2[1], z2.d - h2[2]];
    ppl.push(mkSimPerson(2, ...h2, Math.atan2(v2[0], -v2[2]) * R2D, Math.atan2(v2[1], Math.hypot(v2[0], v2[2])) * R2D, 5.4));
    if (ps.length >= 3) {
      const z3 = ps[ps.length - 1];
      const h3 = [-95, 32, 135];
      const v3 = [z3.x - h3[0], z3.y - h3[1], z3.d - h3[2]];
      ppl.push(mkSimPerson(3, ...h3, Math.atan2(v3[0], -v3[2]) * R2D, Math.atan2(v3[1], Math.hypot(v3[0], v3[2])) * R2D, 2.7));
    }
  }

  const tot = {};
  ps.forEach(z => { tot[z.name] = 0; });
  ppl.forEach(p => { if (p.looking_at) tot[p.looking_at] += p.cur_sec; });

  state.liveState = {
    ...state.liveState,
    people: ppl,
    active_count: ppl.length,
    total_visitors: Math.max(state.liveState.total_visitors, ppl.length),
    totals: tot,
    heatmap: ppl.filter(p => p.looking_at && p.hit_cm).map(p => ({ p: p.hit_cm, z: p.looking_at })),
  };
  viewer.updateLive(ppl, state.liveState.heatmap);
  renderDashboard();
}

$('#simTarget').onchange = () => {
  const z = zoneByName($('#simTarget').value);
  if (!z) return;
  const x = +$('#simX').value, d = +$('#simD').value, y = +$('#simY').value;
  const v = [z.x - x, z.y - y, z.d - d];
  $('#simYaw').value = Math.round(Math.atan2(v[0], -v[2]) * R2D);
  $('#simPitch').value = Math.round(Math.atan2(v[1], Math.hypot(v[0], v[2])) * R2D);
  updateSim();
};

['#simX', '#simD', '#simY', '#simYaw', '#simPitch'].forEach(sel => { $(sel).oninput = updateSim; });
$('#simDemoBtn').onclick = () => {
  state.simMulti = !state.simMulti;
  $('#simDemoBtn').textContent = state.simMulti ? '1인 모드' : '다인원 시연';
  updateSim();
};

/* ───────── 공통 제어 · 보정 · 검증 ───────── */
function stopAll() {
  state.running = false;
  if (state.ws) { state.ws.close(); state.ws = null; }
  fetch('/api/gaze/stop', { method: 'POST' }).catch(() => {});
  $('#vid').pause();
  $('#pip').classList.add('empty');
  if (state.src !== 'video') $('#runBtn').textContent = '▶ 시선 추적 시작';
}

$('#runBtn').onclick = () => state.src === 'video' ? analyzeVideo() : startServerCam();

$('#resetBtn').onclick = async () => {
  await fetch('/api/gaze/reset', { method: 'POST' }).catch(() => {});
  resetLocalStats();
  toast('통계를 초기화했습니다');
};

$('#tolSlider').oninput = () => {
  $('#tolVal').textContent = `${$('#tolSlider').value}°`;
  if (state.src === 'sim') updateSim();
  fetch('/api/gaze/config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tol: +$('#tolSlider').value }),
  }).catch(() => {});
};

$('#blurChk').onchange = () => fetch('/api/gaze/config', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ privacy_blur: $('#blurChk').checked }) }).catch(() => {});
$('#flipChk').onchange = () => fetch('/api/gaze/config', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ flip_x: $('#flipChk').checked }) }).catch(() => {});

$('#lensBtn').onclick = async () => {
  if (!state.running) { toast('먼저 ▶ 시선 추적 시작을 눌러 카메라를 켜세요.'); return; }
  await fetch('/api/gaze/calibrate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ kind: 'lens', duration: 2.0 }) });
  toast('지금 정면 카메라 렌즈를 2초간 똑바로 바라보세요…', 2600);
};

$('#quickVerifyBtn').onclick = async () => {
  if (!state.running) { toast('먼저 ▶ 시선 추적 시작을 눌러 카메라를 켜세요.'); return; }
  const t = products()[0]?.name;
  if (!t) return;
  await fetch('/api/gaze/verify', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ target: t, duration: 3.0 }) });
  toast(`지금 '${t}' 구역을 3초간 바라보세요… (정확도 측정 중)`, 3400);
};

$('#calZoneBtn').onclick = async () => {
  if (!state.running) { toast('2번 탭에서 먼저 카메라를 켜세요.'); return; }
  const target = $('#verifyZoneSel').value;
  await fetch('/api/gaze/calibrate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ kind: 'zone', target, duration: 2.0 }) });
  toast(`지금 '${target}' 구역을 2초간 바라보세요…`, 2600);
};

$('#verifyBtn').onclick = async () => {
  if (!state.running) { toast('2번 탭에서 먼저 카메라를 켜세요.'); return; }
  const target = $('#verifyZoneSel').value;
  await fetch('/api/gaze/verify', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ target, duration: 3.0 }) });
  $('#verifyResult').innerHTML = `<span class="mono">측정 중: '${target}' 구역을 3초간 바라보세요…</span>`;
};

$('#calResetBtn').onclick = async () => {
  await fetch('/api/gaze/calibrate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ kind: 'reset' }) });
  toast('보정값을 기본값으로 되돌렸습니다.');
};

function renderVerifyBox(latest) {
  const histHtml = state.verifyHistory.slice(0, 4).map(v =>
    `<span class="flow-tag">${v.target}: 적중 ${v.hit_rate}% · 오차 ${v.mean_err}° · 흔들림 ±${v.jitter_deg}°</span>`
  ).join('');
  $('#verifyResult').innerHTML = `
    <div class="verify-metric">대상 <b>${latest.target}</b></div>
    <div class="verify-metric">적중률 <b>${latest.hit_rate}%</b></div>
    <div class="verify-metric">평균 오차 <b>${latest.mean_err}°</b></div>
    <div class="verify-metric">흔들림 <b>±${latest.jitter_deg}°</b></div>
    <div class="flows" style="width:100%">${histHtml}</div>`;
}

// 3D 뷰 컨트롤
document.querySelectorAll('.view-tools button[data-preset]').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('.view-tools button[data-preset]').forEach(x => x.classList.remove('on'));
    b.classList.add('on');
    viewer.setPreset(b.dataset.preset);
  };
});
$('#rotBtn').onclick = () => {
  viewer.autoRotate = !viewer.autoRotate;
  $('#rotBtn').classList.toggle('on', viewer.autoRotate);
};
$('#cloudChk').onchange = e => viewer.setCloudVisible(e.target.checked);
$('#heatChk').onchange = e => viewer.setHeatmapVisible(e.target.checked);

/* ───────── 대시보드 렌더링 ───────── */
function renderDashboard() {
  const st = state.liveState;
  const ppl = st.people || [];
  $('#activeCnt').textContent = String(ppl.length);

  if (!ppl.length) {
    $('#roster').innerHTML = '<span class="note">추적을 시작하면 관람객이 표시됩니다</span>';
    state.selectedId = null;
  } else {
    if (!ppl.some(p => p.id === state.selectedId)) state.selectedId = ppl[0].id;
    $('#roster').innerHTML = ppl.map(p => {
      const z = p.looking_at ? zoneByName(p.looking_at) : null;
      const col = z?.color || '#8592a6';
      return `<button class="vpill ${p.id === state.selectedId ? 'on' : ''}" data-vid="${p.id}">
        <i style="background:${col}"></i>
        <b>#${p.id}</b>
        <span>${p.looking_at || `${Math.round(p.pos_cm[2])}cm`}</span>
      </button>`;
    }).join('');
    document.querySelectorAll('.vpill[data-vid]').forEach(b => {
      b.onclick = () => { state.selectedId = +b.dataset.vid; renderDashboard(); };
    });
  }

  const sp = ppl.find(p => p.id === state.selectedId) || ppl[0] || null;
  const focusEl = $('#focus');
  const z = sp?.looking_at ? zoneByName(sp.looking_at) : null;
  focusEl.style.setProperty('--zc', z ? z.color : 'var(--line)');
  focusEl.classList.toggle('on', !!z);

  if (!state.scene) {
    focusEl.innerHTML = '<div class="idle"><b>1. 부스 만들기</b>에서 부스를 먼저 생성하세요</div>';
  } else if (!sp) {
    focusEl.innerHTML = '<div class="idle"><b>▶ 시선 추적 시작</b>을 누르세요<br><small>여러 명이 동시에 서 있어도 각각 추적됩니다</small></div>';
  } else if (!z) {
    const dist = Math.round(Math.hypot(...sp.pos_cm));
    focusEl.innerHTML = `<div class="idle">방문객 #${sp.id} · 구역 밖 응시<br><small>거리 ${dist}cm · 흔들림 ±${sp.jitter_deg ?? 0}° · 가장 가까운 구역까지 ${sp.ang_err ?? '-'}°</small></div>`;
  } else {
    const dist = Math.round(Math.hypot(...sp.pos_cm));
    const cum = (st.totals?.[z.name] || 0).toFixed(1);
    focusEl.innerHTML = `
      <div class="who"><span>방문객 #${sp.id} 지금 보는 곳</span><span class="mono">흔들림 ±${sp.jitter_deg ?? 0}°</span></div>
      <div class="zn" style="color:${z.color}">${z.name}</div>
      ${z.img ? `<img src="${z.img}" alt="${z.name}">` : ''}
      <div class="sec">거리 ${dist}cm · 오차 ${sp.ang_err ?? 0}° · <b>${(sp.cur_sec || 0).toFixed(1)}초째</b> (누적 ${cum}초)</div>`;
  }

  const totMap = st.totals || {};
  const ps = products();
  const sumSec = ps.reduce((a, q) => a + (totMap[q.name] || 0), 0);
  const topZone = ps.reduce((best, q) => (totMap[q.name] || 0) > (totMap[best?.name] || 0) ? q : best, null);
  $('#kpiActive').textContent = `${ppl.length}명`;
  $('#kpiTotal').textContent = `${st.total_visitors || ppl.length}명`;
  $('#kpiSec').textContent = `${sumSec.toFixed(1)}s`;
  $('#kpiTop').textContent = topZone && (totMap[topZone.name] || 0) > 0 ? topZone.name : '-';
  $('#liveInfo').textContent = sp ? `#${sp.id} 거리 ${Math.round(Math.hypot(...sp.pos_cm))}cm` : '';

  const mx = Math.max(1, ...ps.map(q => totMap[q.name] || 0));
  $('#bars').innerHTML = [...ps]
    .sort((a, b) => (totMap[b.name] || 0) - (totMap[a.name] || 0))
    .map(q => {
      const sec = totMap[q.name] || 0;
      const pct = sumSec > 0 ? Math.round(sec / sumSec * 100) : 0;
      return `<div class="bar">
        <span class="zname" title="${q.name}"><i style="background:${q.color}"></i>${q.name}</span>
        <span class="track"><b style="width:${sec / mx * 100}%;background:${q.color}"></b></span>
        <em>${sec.toFixed(1)}s (${pct}%)</em>
      </div>`;
    }).join('');

  const seq = sp?.seq || [];
  $('#path').innerHTML = seq.length
    ? seq.map((n, i) => (i ? '<span class="arr">→</span>' : '') + chip(n)).join('')
    : '<span class="note">방문객이 본 순서가 쌓입니다</span>';
  $('#pathInfo').textContent = seq.length ? `#${sp.id} · ${seq.length}곳` : '';
  $('#flows').innerHTML = (st.transitions || []).slice(0, 4).map(t => `<span class="flow-tag">${t.from} → ${t.to} (${t.n})</span>`).join('');

  const al = st.alerts?.[0];
  if (al) {
    $('#alertStrip').hidden = false;
    $('#alertStrip').innerHTML = `<span>🔔</span><b>${al.msg}</b>`;
    $('#tlCard').hidden = false;
  } else {
    $('#alertStrip').hidden = true;
    if (state.src !== 'video') $('#tlCard').hidden = true;
  }
}

/* ───────── 통계 리포트 ───────── */
function renderReport() {
  const st = state.liveState;
  const ps = products();
  const totMap = st.totals || {};
  const uniq = st.unique_counts || {};
  const fix = st.fixations || {};
  const sumSec = ps.reduce((a, q) => a + (totMap[q.name] || 0), 0);
  const top = ps.reduce((b, q) => (totMap[q.name] || 0) > (totMap[b?.name] || 0) ? q : b, null);

  $('#reportKpis').innerHTML = `
    <div class="kpi"><small>누적 방문객</small><b>${st.total_visitors || 0}명</b></div>
    <div class="kpi"><small>총 시선 집중 시간</small><b>${sumSec.toFixed(1)}초</b></div>
    <div class="kpi"><small>최고 주목 포스터</small><b>${top && (totMap[top.name] || 0) > 0 ? top.name : '-'}</b></div>
    <div class="kpi"><small>감지된 시선 전환</small><b>${(st.transitions || []).reduce((a, b) => a + b.n, 0)}회</b></div>`;

  $('#reportTbl tbody').innerHTML = [...ps]
    .sort((a, b) => (totMap[b.name] || 0) - (totMap[a.name] || 0))
    .map(q => {
      const s = totMap[q.name] || 0, u = uniq[q.name] || 0, f = fix[q.name] || 0;
      const pct = sumSec > 0 ? (s / sumSec * 100).toFixed(1) : '0.0';
      const avg = f > 0 ? (s / f).toFixed(1) : '0.0';
      return `<tr><td><span style="color:${q.color};font-weight:800">●</span> <b>${q.name}</b></td><td>${s.toFixed(1)}초</td><td>${pct}%</td><td>${u}명</td><td>${f}회</td><td>${avg}초</td></tr>`;
    }).join('');

  $('#reportFlows').innerHTML = (st.transitions || []).length
    ? st.transitions.map(t => `<div class="flow-item"><span>${t.from} → ${t.to}</span><b>${t.n}회</b></div>`).join('')
    : '<p class="note">아직 시선 전환 데이터가 없습니다.</p>';

  $('#reportAlerts').innerHTML = (st.alerts || []).length
    ? st.alerts.map(a => `<div class="flow-item"><span>${a.msg}</span><small>${a.sec}s</small></div>`).join('')
    : '<p class="note">6초 이상 집중 응시한 관람객 알림이 여기 기록됩니다.</p>';
}

$('#csvBtn').onclick = () => {
  const st = state.liveState, ps = products(), totMap = st.totals || {};
  const sumSec = ps.reduce((a, q) => a + (totMap[q.name] || 0), 0);
  const rows = [['포스터', '누적응시(초)', '점유율(%)', '관심방문자(명)', '시선고정횟수']];
  ps.forEach(q => {
    const s = totMap[q.name] || 0;
    rows.push([q.name, s.toFixed(1), sumSec > 0 ? (s / sumSec * 100).toFixed(1) : '0.0', st.unique_counts?.[q.name] || 0, st.fixations?.[q.name] || 0]);
  });
  const csv = '\ufeff' + rows.map(r => r.map(c => `"${String(c).replace(/"/g, '""')}"`).join(',')).join('\r\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  a.download = `eyeview_report_${Date.now()}.csv`;
  a.click();
};

$('#jsonBtn').onclick = () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify({ scene: state.file, stats: state.liveState, verify: state.verifyHistory }, null, 2)], { type: 'application/json' }));
  a.download = `eyeview_report_${Date.now()}.json`;
  a.click();
};

/* ───────── 페이지 탭 ───────── */
document.querySelectorAll('#tabs button').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('#tabs button').forEach(x => x.classList.toggle('on', x === b));
    const pg = b.dataset.page;
    $('#page-scan').hidden = pg !== 'scan';
    $('#page-radar').hidden = pg !== 'radar';
    $('#page-report').hidden = pg !== 'report';
    if (pg === 'radar') viewer.resize();
    if (pg === 'report') renderReport();
  };
});

window.addEventListener('scene-saved', async e => {
  await loadScenes();
  $('#sceneSel').value = e.detail;
  await useScene(e.detail);
  document.querySelector('#tabs [data-page="radar"]').click();
});

(async () => {
  setSource('server_cam');
  await loadSystem();
  await probeCameras();
  await loadSamples();
  const list = await loadScenes();
  if (list.length) {
    const b4 = list.find(x => x.file === 'board4z.json') || list[list.length - 1];
    $('#sceneSel').value = b4.file;
    await useScene(b4.file);
  }
})();
