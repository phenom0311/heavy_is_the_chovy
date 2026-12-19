// EyeView (아이뷰) — 실시간 3D 다인원 시선 추적 · 정확도 검증 · 전시 통계
import { BoothViewer3D } from './viewer3d.js';
import { VisitLog } from './visits.js';
import { categoryOf, groupAttention } from './categories.js';

import { artwork } from './exhibit.js';
import { boardPoint } from './viewer3d.js';
import { preview } from './demo.js';
import { attentionReport } from './attention.js';
const $ = s => document.querySelector(s);
const escape = s => String(s ?? '').replace(/[&<>"']/g, x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
const post = async (endpoint,body={}) => {
  const res = await fetch('/api/gaze/'+endpoint,{method:'POST',headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  const data = await res.json();
  if(!res.ok) throw new Error(data.detail || '요청에 실패했어요.');
  return data;
};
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
  simMulti: false, preview: null, lastResult: null, busy: false, journeys: new Map(),
};

window.eyeview = state;

const toast = (msg, ms = 2800) => {
  const t = $('#toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { t.hidden = true; }, ms);
};

function setBusy(value) {
  state.busy=value;
  document.querySelectorAll('#sceneSel,#runBtn,#srcSeg button,#videoSel,#videoMode,#probeBtn').forEach(el=>el.disabled=value);
}
function remember(people) {
  for(const p of people) if(p.visible!==false){
    state.journeys.set(p.id,{id:p.id,seq:[...p.seq],dwell:{...p.dwell}});
  }
}
const products = () => (state.scene?.zones || []).filter(z => !z.cam && z.name !== '카메라');
const zoneByName = n => (state.scene?.zones || []).find(z => z.name === n);
const chip = n => {
  const z = zoneByName(n);
  return `<span class="chip" style="--mark:${z?.color || '#5a687d'}">${escape(n)}</span>`;
};

/* ───────── 설정 팝오버 ───────── */
$('#gearBtn').onclick = e => {
  e.stopPropagation();
  $('#gearPop').hidden = !$('#gearPop').hidden;
};
document.addEventListener('keydown',e=>{ if(e.key==='Escape') $('#gearPop').hidden=true; });
$('#gearPop').onclick = e => e.stopPropagation();
document.addEventListener('click', () => { $('#gearPop').hidden = true; });

/* ───────── 시스템 · 카메라 · 장면 ───────── */
async function loadSystem() {
  try {
    const sys = await fetch('/api/system').then(r => r.json());
    const pill = $('#sysPill');
    $('#preciseChk').checked = sys.cuda;
    $('#sideProfileRow').hidden=!sys.side_profile;
    $('#sideAssist').onchange=()=>{ $('#sideFit').disabled=!$('#sideAssist').checked; };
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

const fieldsOfView = new Map();
const selectedCams = () => ($('#camSel').value || '0').split(',').map(Number);
function showFieldsOfView() {
  const group = $('#fovGroup');
  group.replaceChildren('수평 화각');
  for (const id of selectedCams()) {
    const field = document.createElement('input');
    field.type = 'number';
    field.min = 25;
    field.max = 140;
    field.value = fieldsOfView.get(id) || 70;
    field.setAttribute('aria-label', 'CAM '+id+' 수평 화각');
    field.onchange = () => {
      field.value = field.value && field.validity.valid ? field.value : 70;
      fieldsOfView.set(id, +field.value);
    };
    group.append(field, '°');
  }
}
$('#camSel').onchange = () => {
  state.manualCamera=true;
  showFieldsOfView();
};
showFieldsOfView();

async function probeCameras() {
  const sel = $('#camSel');
  const prior = sel.value;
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
      html += `<option value="${all}">다중 (${cameras.slice(0, 2).map(c => 'CAM' + c.id).join('+')})</option>`;
    }
    sel.innerHTML = html;
    if([...sel.options].some(o=>o.value===prior)) sel.value=prior;
    if(cameras.length===1) toast('카메라 1대를 찾았어요.');
    else toast('사용할 카메라를 선택하세요.');
  } catch {
    sel.innerHTML = '<option value="0">카메라 0 (기본)</option>';
  }
}

async function loadScenes() {
  const list = await fetch('/api/scenes', { cache: 'no-store' }).then(r => r.ok ? r.json() : []).catch(() => []);
  $('#sceneSel').innerHTML = list.map(s => `<option value="${escape(s.file)}">${escape(s.title)}</option>`).join('')
    || '<option value="">장면 없음</option>';
  return list;
}

async function loadSamples() {
  const [samples, notes]=await Promise.all([
    fetch('/samples/index.json',{cache:'no-store'}).then(r=>r.ok?r.json():[]).catch(()=>[]),
    fetch('/sample_notes.json',{cache:'no-store'}).then(r=>r.ok?r.json():{}).catch(()=>({})),
  ]);
  state.samples=samples.map(s=>({...s,review:notes[s.file]}));
}

function renderSamples() {
  const mine = [...state.samples].sort((a,b)=>Number(b.scene===state.file)-Number(a.scene===state.file));
  $('#videoSel').innerHTML = mine.map(v => `<option value="${escape(v.file)}">${escape(v.title)}</option>`).join('')
    + '<option value="__file">내 PC 영상 선택…</option>';
  state.videoFile = null;
}

async function useScene(file) {
  if (!file) return;
  await stopAll();
  if(state.autoHidCloud){
    viewer.setCloudVisible(true);
    $('#cloudChk').checked=true;
    state.autoHidCloud=false;
  }
  const s = await fetch('/scenes/' + file, { cache: 'no-store' }).then(r => r.json());
  let ci = 0;
  (s.zones || []).forEach(z => {
    z.cam = z.name === '카메라' || /^CAM/i.test(z.name);
    delete z.thumbnail;
    if (z.art && file==='gallery.json') z.img = artwork(z,ci);
    if (z.img && !/^data:image\/(png|jpeg|webp);base64,/i.test(z.img)) z.img = null;
    if(!/^#[\da-f]{6}$/i.test(z.color)) z.color=null;
    if (!z.color) z.color = z.cam ? '#8592a6' : PAL[ci++ % PAL.length];
    else if (!z.cam) ci++;
  });
  state.scene = s;
  state.manualCamera=false;
  const device=s.input;
  if(Number.isInteger(device?.id) && device.id>=0 && Number.isFinite(device.hfov) &&
     device.hfov>=25 && device.hfov<=140) {
    const sel=$('#camSel');
    const value=String(device.id);
    if(![...sel.options].some(option=>option.value===value)) {
      sel.add(new Option('CAM '+value+' · '+(device.name || '현장 웹캠'),value));
    }
    sel.value=value;
    fieldsOfView.set(device.id,device.hfov);
    showFieldsOfView();
  }
  prepareCategories(file,s);
  state.verifyHistory = [];
  delete $('#bars').dataset.order;
  $('#pitchSlider').value = s.cams?.[0]?.pitch || 0;
  $('#pitchVal').textContent=$('#pitchSlider').value+'°';
  $('#verifyResult').textContent='카메라를 켠 뒤 한 사람을 선택해 주세요.';
  state.file = file;
  if(s.board && !/^data:image\/jpeg;base64,/i.test(s.board.img)) delete s.board;
  viewer.setScene(s);
  setupBoardMap(s.board);
  const guided=!!s.panel && products().length>=2;
  $('#lensBtn').textContent=guided?'3점 보정':'렌즈 보정';
  $('#lensBtn').title=guided?'렌즈 → 왼쪽 단 중앙 → 오른쪽 단 중앙을 차례로 바라보세요':'렌즈를 2초간 응시하세요';
  $('#distanceTools').hidden=!guided;
  if(s.board){
    state.autoHidCloud=$('#cloudChk').checked;
    viewer.setCloudVisible(false);
    $('#cloudChk').checked=false;
  }
  renderSamples();

  const ps = products();
  const opts = ps.map(z => `<option value="${escape(z.name)}">${escape(z.name)}</option>`).join('');
  $('#simTarget').innerHTML = opts;
  $('#verifyZoneSel').innerHTML = opts;
  resetLocalStats();

  if (state.src === 'sim') updateSim();
  if (state.src === 'server_cam') cameraReady();
  if (state.src === 'video') videoMode();
  $('#stageTitle').textContent=s.title;
}

function cameraReady(){
  state.preview=null;
  $('#lensBtn').hidden=$('#quickVerifyBtn').hidden=true;
  syncMode('카메라 대기',state.scene?.board || state.file==='gallery.json'
    ? '예시 배치 · 현장에서는 공간 스캔부터 시작하세요.' : state.scene?.panel
    ? '카메라 시작 후 관람객을 선택하고 3점 보정을 눌러 주세요.' : '카메라 시작을 누르면 관람객을 찾습니다.');
}
function startPreview(){
  if(!state.scene) return;
  state.preview=preview(products());
  state.selectedId=null;
  $('#modeLabel').classList.remove('live');
  $('#modeLabel').textContent='시연 중';
  $('#stageNote').textContent='가상 관람객을 눌러 기록을 확인하세요.';
  $('#stageTitle').textContent=state.scene.title;
  $('#lensBtn').hidden=$('#quickVerifyBtn').hidden=true;
}
setInterval(()=>{
  if(!state.preview || document.hidden) return;
  const d=state.preview(performance.now());
  if(d) {
    state.liveState=d;
    remember(d.people);
    viewer.updateLive(d.people,d.heatmap);
    renderDashboard();
  }
},100);

function syncMode(label,note) {
  $('#modeLabel').textContent=label;
  $('#stageNote').textContent=note;
  $('#stageTitle').textContent=state.scene?.title || '시선 지도';
  $('#modeLabel').classList.toggle('live',state.running);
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
  state.visits=new VisitLog(state.scene?.board,products());
  state.journeys.clear();
  viewer.updateLive([],[]);
  renderDashboard();
}

$('#sceneSel').onchange = e => useScene(e.target.value);
$('#probeBtn').onclick = async ()=>{
  if(state.running) return toast('카메라를 탐색하려면 측정을 먼저 종료하세요.');
  setBusy(true);
  try { await probeCameras(); }
  finally { showFieldsOfView(); setBusy(false); }
};
window.addEventListener('pagehide',()=>{
  if(state.running && !state.joined) navigator.sendBeacon('/api/gaze/stop');
});

/* ───────── 소스 전환 ───────── */
async function setSource(src) {
  if(state.busy || (src===state.src && state.scene)) return;
  await stopAll();
  resetLocalStats();
  state.src = src;
  document.querySelectorAll('#srcSeg button').forEach(b => b.classList.toggle('on', b.dataset.src === src));
  $('#videoGroup').hidden = src !== 'video';
  $('#simDock').hidden = src !== 'sim';
  $('#lensBtn').hidden = src !== 'server_cam';
  $('#quickVerifyBtn').hidden = src !== 'server_cam';
  $('#tlRow').hidden = true;
  $('#tlCard').hidden = $('#alertStrip').hidden;
  $('#runBtn').hidden = src === 'sim';
  $('#runBtn').textContent = src === 'video' ? '영상 분석' : '카메라 시작';
  syncMode(src==='video'?'녹화 영상':'직접 조작',src==='video'?'영상을 선택하고 분석을 눌러 주세요.':'위치와 각도를 바꿔 판정을 확인하세요.');
  if(src==='server_cam') cameraReady();
  if(src==='video') videoMode();

  if (src === 'sim') {
    $('#pip').classList.add('empty');
    updateSim();
  }
}

document.querySelectorAll('#srcSeg button').forEach(b => { b.onclick = () => setSource(b.dataset.src); });

function clearPlayback() {
  if(!state.videoData && !state.inspectionResult && !state.inspection && $('#streamMeter').hidden) return;
  stopAll();
  resetLocalStats();
  $('#runBtn').textContent='영상 분석';
  syncMode('녹화 영상','선택한 영상을 분석해 주세요.');
}

$('#videoSel').onchange = e => {
  if (e.target.value === '__file') {
    const inp = document.createElement('input');
    inp.type = 'file';
    inp.accept = 'video/*';
    inp.onchange = () => {
      const f = inp.files[0];
      if (!f) return;
      clearPlayback();
      $('#videoSel option[value="__local"]')?.remove();
      state.videoFile = f;
      const opt = document.createElement('option');
      opt.value = '__local';
      opt.textContent = f.name;
      $('#videoSel').prepend(opt);
      $('#videoSel').value = '__local';
      videoMode();
    };
    inp.click();
  } else if (e.target.value !== '__local') {
    clearPlayback();
    $('#videoSel option[value="__local"]')?.remove();
    state.videoFile = null;
    videoMode();
  }
};

/* ───────── 실시간 카메라 WebSocket ───────── */
function hideCameraFrame() {
  $('#pip').classList.add('empty');
  $('#restoreFeed').hidden=true;
  $('#livePreview').removeAttribute('src');
}

function openWS() {
  if (state.ws && state.ws.readyState <= 1) return state.ws;
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/gaze`);
  ws.onmessage = ev => { if(ws === state.ws && state.running) applyLivePayload(JSON.parse(ev.data)); };
  ws.onclose = () => {
    if(state.ws!==ws) return;
    state.ws=null;
    if(state.running) {
      hideCameraFrame();
      state.liveState = {...state.liveState,people:[],active_count:0,fps:0};
      viewer.updateLive([],state.liveState.heatmap);
      renderDashboard();
      syncMode('재연결 중','서버 연결을 확인하고 있어요.');
      setTimeout(async ()=>{
        if(!state.running || state.ws) return;
        const sys = await fetch('/api/system').then(r=>r.json()).catch(()=>null);
        if(!state.running || state.ws) return;
        if(sys?.gaze_running===false) {
          state.running=false;
          await stopAll();
          syncMode('측정 종료','서버가 다시 시작됐어요. 카메라 시작을 눌러 주세요.');
        } else openWS();
      },1200);
    }
  };
  state.ws = ws;
  return ws;
}

function applyLivePayload(d) {
  if(state.joined && !state.received) {
    const names=Object.keys(d.totals || {});
    if(!names.length) return;
    if(names.length!==products().length || products().some(z=>!names.includes(z.name))) {
      stopAll();
      toast('다른 공간에서 측정 중입니다. 기존 시연 창을 확인하세요.');
      return;
    }
    state.received=true;
    state.lastResult=d.result_id;
  }
  if (d.result_id && d.result_id!==state.lastResult) {
    state.lastResult=d.result_id;
    if(guidance && d.calib_msg) advanceGuide(d.calib_msg);
    else {
      finishCue(true);
      const v=d.verify_result;
      toast(d.calib_msg || v?.msg,3800);
      if(v?.ok) { state.verifyHistory.unshift(v); renderVerifyBox(v); }
      else $('#verifyResult').textContent=d.calib_msg || v?.msg;
    }
  }
  const missing = d.offline_cams || [];
  const noSignal = missing.length>0 && missing.length===d.cams?.length;
  if(noSignal) {
    hideCameraFrame();
    syncMode('신호 없음','카메라 연결을 확인하세요. 신호가 돌아오지 않으면 측정을 종료한 뒤 다시 시작하세요.');
  } else if(missing.length) {
    syncMode('일부 연결',missing.join(', ')+' 신호가 없어 연결된 카메라만 사용 중이에요.');
  } else {
    $('#performance').hidden=false;
    $('#performance').textContent=(d.fps || 0)+' FPS · 프레임 처리 '+(d.process_ms || 0)+' ms';
    syncMode('실시간',d.active_count ? '관람객 번호를 누르면 시선 이동을 볼 수 있어요.' : '카메라 앞에서 관심 영역을 바라보세요.');
  }
  $('#modeLabel').classList.toggle('live',!noSignal);
  if (d.preview && !noSignal) {
    $('#pip').classList.toggle('empty',!!state.feedHidden);
    $('#restoreFeed').hidden=!state.feedHidden;
    $('#livePreview').hidden = false;
    $('#vid').hidden = true;
    $('#livePreview').src = d.preview;
    $('#pipBadge').textContent = state.cameraLabel || '실시간';
  }
  const {preview: frame, ...stats} = d;
  state.liveState = stats;
  remember(stats.people||[]);
  state.visits.observe(noSignal ? [] : stats.people||[],stats.t??performance.now()/1000);
  viewer.updateLive(noSignal ? [] : (d.people || []), d.heatmap || []);
  renderDashboard();
}

async function startServerCam() {
  if (state.running) {
    const joined=state.joined;
    await stopAll();
    syncMode(joined?'연결 종료':'측정 종료',joined?'기존 시연 창에서 계속 측정합니다.':'리포트에서 이번 체험을 확인하세요.');
    return;
  }
  setBusy(true);
  if(exhibitionOrbit) viewer.setOrbit(false);
  state.preview=null;
  resetLocalStats();
  syncMode('준비 중','카메라와 모델을 준비하고 있어요.');
  const cams = selectedCams();
  $('#runBtn').disabled = true;
  $('#runBtn').textContent = '카메라 여는 중…';
  try {
    const r = await fetch('/api/gaze/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cams,
        manual_camera: !!state.manualCamera,
        hfovs: cams.map(id => fieldsOfView.get(id) || 70),
        scene: state.file,
        pitch: +$('#pitchSlider').value,
        precise: $('#preciseChk').checked,
        stabilize: $('#stableChk').checked,
        side_assist: $('#sideAssist').checked,
        use_side_profile: $('#sideFit').checked,
        tol: +$('#tolSlider').value,
        privacy_blur: $('#blurChk').checked,
        flips: cams.map(() => ({ x: $('#flipChk').checked, y: false })),
      }),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || '카메라 시작 실패');
    state.cameraLabel=j.camera_name ? '실시간 · '+j.camera_name : '실시간 · CAM '+cams.join(' + ');
    if(j.camera_name) {
      const sel=$('#camSel'), id=String(j.cams[0]);
      const option=[...sel.options].find(o=>o.value===id);
      if(option) option.textContent='CAM '+id+' · '+j.camera_name;
      else sel.add(new Option('CAM '+id+' · '+j.camera_name,id));
      sel.value=id;
      fieldsOfView.set(j.cams[0],state.scene.input.hfov);
      showFieldsOfView();
    }
    state.running = true;
    $('#runBtn').textContent = '측정 종료';
    $('#lensBtn').hidden=$('#quickVerifyBtn').hidden=false;
    state.verifyHistory=[];
    $('#verifyResult').textContent='검증할 사람과 영역을 선택하세요.';
    openWS();
    toast(state.scene.panel?'관람객 선택 후 3점 보정 · 렌즈 → 왼쪽 단 중앙 → 오른쪽 단 중앙':'관람객 번호를 선택하고 렌즈 보정으로 시작하세요.');
  } catch (err) {
    toast(err.message, 3600);
    $('#runBtn').textContent = '카메라 시작';
    cameraReady();
  }
  setBusy(false);
  $('#runBtn').disabled = false;
}

/* ───────── 녹화 영상 분석 ───────── */
// 샘플을 실시간 카메라와 같은 속도로 넣는다. 전체 분석 캐시와 별도 세션이다.
// Reference labels are read only in renderReport. Never mix multiple IDs into one path.
function singleTrack(){
  if(state.visits?.tracks.size===1) return state.visits.tracks.values().next().value;
}
function indexVideo(data){
  state.journeys.clear();
  data.frames.forEach((f,i)=>{
    remember(f.people);
    state.visits.observe(f.people,i/data.fps,1/data.fps);
  });
}
$('#checkReport').onclick=()=>$('#tabs [data-page="report"]').click();
function endInspection(){
  const ws=state.inspection;
  state.inspection=null;
  if(ws) {
    ws.close();
    player.pause();
    syncStream(true);
  }
  $('#resetBtn').disabled=false;
  $('#videoMode').disabled=false;
  $('#videoSel').disabled=false;
  $('#tolSlider').disabled=false;
  $('#modeLabel').classList.remove('live');
  if(state.src==='video') $('#runBtn').textContent='검사 시작';
}
function inspectSample(chosen){
  const query=new URLSearchParams({tol:$('#tolSlider').value,flip_x:$('#flipChk').checked,
    side_assist:$('#sideAssist').checked,use_side_profile:$('#sideFit').checked});
  const url=new URL('/ws/gaze/sample/'+encodeURIComponent(chosen.file),location.href);
  url.protocol=location.protocol==='https:'?'wss:':'ws:';
  url.search=query;
  const ws=state.inspection=new WebSocket(url);
  $('#runBtn').textContent='검사 중지';
  $('#resetBtn').disabled=$('#videoMode').disabled=$('#videoSel').disabled=$('#tolSlider').disabled=true;
  syncMode('영상 준비 중','첫 프레임으로 모델을 준비합니다.');
  viewer.setReview(true);
  let info;
  function finish(note){
    if(state.inspection!==ws) return;
    endInspection();
    syncMode('검사 종료',note);
    if(!$('#page-report').hidden) renderReport();
  }
  ws.onclose=()=>finish('서버 연결이 끊겼습니다. 검사를 다시 시작하세요.');
  ws.onmessage=e=>{
    if(state.inspection!==ws) return;
    const d=JSON.parse(e.data);
    if(d.error) return finish(d.error);
    if(d.start){
      info=d;
      state.referenceFile=chosen.file;
      state.streamTime=0;
      state.streamFile='/samples/'+encodeURIComponent(chosen.file);
      $('#streamProgress').max=info.total;
      $('#streamBands').replaceChildren();
      $('#streamKey').hidden=true;
      $('#streamKey').textContent='연속 응시 추정 · 누적 시간에서 제외';
      $('#streamProgress').value=0;
      $('#streamMeter').hidden=false;
      $('#streamTime').textContent='0:00';
      $('#streamCount').textContent='';
      syncMode('녹화 영상 실시간 검사',info.source_fps.toFixed(0)+' FPS 원본 입력 · 프레임별 추론');
      $('#modeLabel').classList.add('live');
      return;
    }
    if(d.done){
      state.inspectionResult={...d,total:info.total};
      $('#checkReport').hidden=false;
      $('#performance').textContent=d.fps+' FPS · 처리 P95 '+d.p95_ms+' ms';
      finish('사람 감지 '+d.detected+' / 처리 '+d.processed+'프레임 · 건너뜀 '+d.dropped);
      return;
    }
    state.streamTime=d.frame/info.source_fps;
    syncStream();
    $('#streamProgress').value=d.frame+1;
    $('#streamTime').textContent=timeLabel((d.frame+1)/info.source_fps)+' / '+timeLabel(info.total/info.source_fps);
    $('#streamCount').textContent='처리 '+d.processed+' / '+info.total+' · 건너뜀 '+d.dropped;
    $('#performance').hidden=false;
    $('#performance').textContent=d.fps+' FPS · 처리 '+d.process_ms+' ms · 지연 '+d.lag_ms+' ms';
    state.visits.observe(d.people,d.frame/info.source_fps,1/info.source_fps);
    drawStreamBand(info,d);
    state.liveState=d;
    remember(d.people);
    viewer.updateLive(d.people,d.heatmap);
    renderDashboard();
  };
}

function videoMode(){
  const local=!!state.videoFile || !state.samples.length;
  $('#videoMode').hidden=local;
  $('#runBtn').textContent=!local && $('#videoMode').value==='stream' ? '검사 시작' : '영상 분석';
  if(state.src==='video') syncMode('녹화 영상',!local && $('#videoMode').value==='stream'
    ? '원본 속도로 입력해 처리 속도와 시선 판정을 확인합니다.' : '전체 프레임을 분석한 뒤 구간별로 재생합니다.');
}
$('#videoMode').onchange=()=>{clearPlayback();videoMode();};

async function analyzeVideo() {
  if(state.inspection) {
    endInspection();
    syncMode('검사 중지','지금까지의 기록은 관람 리포트에서 확인하세요.');
    return;
  }
  const val = $('#videoSel').value;
  if (!val) return;
  const chosen=state.samples.find(s=>s.file===val);
  if(val==='__file'){ $('#videoSel').onchange({target:$('#videoSel')}); return; }
  await stopAll();
  resetLocalStats();
  if(chosen?.scene && chosen.scene!==state.file){
    $('#sceneSel').value=chosen.scene;
    await useScene(chosen.scene);
    $('#videoSel').value=val;
    syncMode('녹화 영상','영상의 촬영 공간으로 전환했어요.');
  }
  if(chosen && !state.videoFile && $('#videoMode').value==='stream') return inspectSample(chosen);
  setBusy(true);
  const fd = new FormData();
  fd.append('side_assist',String($('#sideAssist').checked));
  fd.append('use_side_profile',String($('#sideFit').checked));
  if(chosen) fd.append('full_rate','true');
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

  syncMode('분석 중','영상에서 관람객의 위치와 시선을 찾고 있어요.');
  $('#prog').hidden = false;
  $('#prog i').style.width = '40%';
  $('#prog b').textContent = '분석 중…';
  $('#runBtn').disabled = true;

  try {
    const res = await fetch('/api/gaze/analyze_video', { method: 'POST', body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || '영상 분석 실패');
    if(!data.frames?.length) throw new Error('영상에서 읽을 수 있는 프레임이 없어요.');
    state.videoData = data;
    state.referenceFile=chosen?.file;
    indexVideo(data);
    state._lastVidT=null;
    if(!$('#page-report').hidden) renderReport();
    state._heat=[];
    for(const f of data.frames) for(const h of f.heat||[]) state._heat.push(h);
    $('#prog i').style.width = '100%';
    $('#prog b').textContent = '완료';

    $('#pip').classList.add('empty','recording');
    $('#showVideo').setAttribute('aria-pressed','false');
    $('#showVideo').textContent='원본 보기';
    $('#livePreview').hidden = true;
    const vid = $('#vid');
    vid.hidden = false;
    vid.loop = true;
    vid.src = videoUrl;
    vid.playbackRate = +$('#videoSpeed').value;
    $('#videoSeek').max = data.duration;
    $('#tlCard').hidden = $('#tlRow').hidden = false;
    $('#pipBadge').textContent = '원본 영상';
    viewer.setReview(!!chosen);
    drawTimeline(data);
    if(chosen && !state.scene.mesh && $('#cloudChk').checked) {
      state.autoHidCloud=true;
      viewer.setCloudVisible(false);
      $('#cloudChk').checked=false;
    }
    syncMode('영상 재생', data.frames.length+'프레임 분석 · '+(data.summary?.total_visitors || 0)+'명 감지');
    await vid.play().catch(() => toast('재생 버튼을 눌러 영상을 시작하세요.'));
    $('#runBtn').textContent='다시 분석';
  } catch (err) {
    if(videoUrl.startsWith('blob:')) URL.revokeObjectURL(videoUrl);
    syncMode('분석 실패',err.message);
    toast(err.message, 3600);
  }
  setTimeout(() => { $('#prog').hidden = true; }, 700);
  setBusy(false);
  $('#runBtn').disabled = false;
}

function drawStreamBand(info,d){
  const track=$('#streamBands');
  const person=d.people.find(p=>p.visible!==false);
  const name=person?.looking_at;
  if(name){
    if(!info.band || name!==info.name || info.last+1<d.frame){
      info.band=document.createElement('i');
      info.begin=d.frame;
      info.band.style.left=(d.frame/info.total*100)+'%';
      info.band.style.background=zoneByName(name)?.color||'#676760';
      track.append(info.band);
    }
    info.band.style.width=((d.frame+1-info.begin)/info.total*100)+'%';
    if(!info.band.firstChild && (d.frame+1-info.begin)/info.total>.06){
      const label=document.createElement('em');
      label.textContent=name;
      info.band.append(label);
    }
  }
  info.last=d.frame;
  info.name=name;
  const shift=singleTrack()?.shifts.at(-1);
  if(shift && shift!==info.shift) {
    track.insertAdjacentHTML('beforeend',movementBand(shift,info.total/info.source_fps));
    info.shift=shift;
    $('#streamKey').hidden=false;
    $('#streamKey').textContent='빗금은 연속 추정 · 화살표는 이동 후보 · 누적 시간에서 제외';
  }
  const gap=singleTrack()?.estimates.at(-1);
  if(gap && gap!==info.gap){
    track.insertAdjacentHTML('beforeend',estimateBand(gap,info.total/info.source_fps));
    info.gap=gap;
    $('#streamKey').hidden=false;
  }
}

function drawTimeline(data) {
  const tl = $('#tlPred');
  const frames = data?.frames || [];
  const D = data?.duration || 1;
  if (!frames.length) { tl.innerHTML = ''; return; }
  const segs = [];
  frames.forEach((f, i) => {
    const lead=f.people?.find(p=>p.visible!==false)?.looking_at || null;
    const t1 = frames[i + 1]?.t ?? D;
    const last = segs[segs.length - 1];
    if (last && last.z === lead) last.b = t1;
    else segs.push({ z: lead, a: f.t, b: t1 });
  });
  tl.innerHTML = segs.filter(g => g.z).map(g => {
    const z = zoneByName(g.z);
    return `<i style="left:${g.a / D * 100}%;width:${(g.b - g.a) / D * 100}%;background:${z?.color || '#4c8dff'}">${(g.b - g.a) / D > .06 ? `<em>${escape(g.z)}</em>` : ''}</i>`;
  }).join('');
  const gaps=singleTrack()?.estimates||[];
  tl.insertAdjacentHTML('beforeend',gaps.map(g=>estimateBand(g,D)).join(''));
  const shifts=singleTrack()?.shifts||[];
  tl.insertAdjacentHTML('beforeend',shifts.map(g=>movementBand(g,D)).join(''));
  $('#gapKey').hidden=!gaps.length && !shifts.length;
  $('#gapKey').textContent=shifts.length ? '빗금은 연속 응시 추정, 화살표는 이동 후보입니다. 누적 시간에서 제외합니다.' :
    '빗금은 연속 응시 추정 구간입니다. 누적 시간에서 제외합니다.';
}

function movementBand(g,duration){
  const label=(g.to-g.from)/duration>.06 ? '<em>→ '+escape(g.toward)+'?</em>' : '';
  return `<i class="motion-band" style="left:${g.from/duration*100}%;width:${(g.to-g.from)/duration*100}%">${label}</i>`;
}

function estimateBand(g,duration){
  const label=(g.to-g.from)/duration>.06 ? '<em>'+escape(g.name)+'</em>' : '';
  return `<i class="estimated" style="--ink:${zoneByName(g.name)?.color||'#73736b'};left:${g.from/duration*100}%;width:${(g.to-g.from)/duration*100}%">${label}</i>`;
}

const player=$('#vid');
const timeLabel=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
function syncPlayer(){
  const paused=player.paused;
  $('#playPause').textContent=paused?'▶':'Ⅱ';
  $('#playPause').setAttribute('aria-label',paused?'재생':'일시정지');
  if(state.videoData) $('#modeLabel').textContent=paused?'일시정지':'영상 재생';
}
player.onpause=player.onplay=syncPlayer;
function setFeedSize(w,h){
  if(!w || !h) return;
  const pip=$('#pip'), ratio=w/h;
  if(pip.style.getPropertyValue('--ratio')!==String(ratio)){
    pip.style.setProperty('--ratio',ratio);
    pip.classList.toggle('portrait',h>w);
  }
}
player.onloadedmetadata=()=>{
  setFeedSize(player.videoWidth,player.videoHeight);
  syncStream(true);
};
$('#livePreview').onload=e=>setFeedSize(e.target.naturalWidth,e.target.naturalHeight);

function syncStream(force=false){
  if(!state.streamFile || $('#pip').classList.contains('empty') || player.readyState<1) return;
  if(force || (!player.seeking && Math.abs(player.currentTime-state.streamTime)>.12))
    player.currentTime=state.streamTime;
  if(state.inspection && player.paused && !player.ended)
    player.play().catch(()=>{});
}

$('#playPause').onclick=()=>{
  if(!player.paused) player.pause();
  else player.play().catch(()=>toast('브라우저에서 영상을 재생할 수 없어요.'));
};
$('#videoSpeed').onchange=e=>{player.playbackRate=+e.target.value;};
$('#videoSeek').oninput=e=>{player.currentTime=+e.target.value; state._jump=true;};
function showOriginal(visible){
  $('#pip').classList.toggle('empty',!visible);
  for(const button of [$('#showVideo'),$('#showStream')]){
    button.setAttribute('aria-pressed',String(visible));
    button.textContent=visible?'원본 숨기기':'원본 보기';
  }
  if(!state.streamFile) return;
  if(!visible) {player.pause();return;}
  $('#pip').classList.add('recording');
  $('#pipBadge').textContent='원본 영상';
  $('#livePreview').hidden=true;
  player.hidden=false;
  player.loop=false;
  player.playbackRate=1;
  if(!player.hasAttribute('src')) player.src=state.streamFile;
  syncStream(true);
}
$('#showVideo').onclick=$('#showStream').onclick=()=>showOriginal($('#pip').classList.contains('empty'));
$('#hideFeed').onclick=()=>{
  if(state.src==='video') return showOriginal(false);
  state.feedHidden=true;
  $('#pip').classList.add('empty');
  $('#restoreFeed').hidden=false;
};
$('#restoreFeed').onclick=()=>{
  state.feedHidden=false;
  $('#pip').classList.remove('empty');
  $('#restoreFeed').hidden=true;
};

function videoTick() {
  if (state.src === 'video' && state.videoData?.frames?.length) {
    const vid = $('#vid');
    const t = vid.currentTime || 0;
    const frames = state.videoData.frames;
    let lo=0, hi=frames.length;
    while(hi-lo>1){
      const mid=(lo+hi)>>1;
      if(frames[mid].t<=t) lo=mid;
      else hi=mid;
    }
    const best=frames[lo];
    const duration=state.videoData.duration || vid.duration || 1;
    $('#tlPh').style.left=100*t/duration+'%';
    $('#videoSeek').value=t;
    const clock=timeLabel(t)+' / '+timeLabel(duration);
    if($('#videoTime').textContent!==clock) $('#videoTime').textContent=clock;
    if (best && state._lastVidT !== best.t) {
      const jump=state._jump || best.t<state._lastVidT || (state._lastVidT!=null && best.t-state._lastVidT>.6);
      state._jump=false;
      state._lastVidT = best.t;
      state.frameIndex=lo;
      const sum = state.videoData.summary || {};
      state.liveState = {
        ...state.liveState,
        people: best.people || [],
        active_count: best.active_count ?? best.people.length,
        total_visitors: sum.total_visitors || (best.people || []).length,
        totals: best.totals || sum.totals || {},
        unique_counts: sum.unique_counts || {},
        fixations: sum.fixations || {},
        transitions: sum.transitions || [],
      };
      viewer.updateLive(best.people || [], state._heat.filter(h=>h.t<=t).slice(-300),jump);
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
  if(state.preview){
    state.preview=null;
    $('#autoDemoBtn').setAttribute('aria-pressed','false');
    $('#autoDemoBtn').textContent='자동 시연';
    resetLocalStats();
  }
  syncMode('시뮬레이션','위치와 각도를 바꿔 판정을 확인하세요.');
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
      hit_cm: hit.zone && hit.pt ? hit.pt.map(v => Math.round(v * 10) / 10) : null,
      ang_err: Math.round(hit.ang * 10) / 10,
      looking_at: hit.zone?.name || null,
      cur_sec: sec,
      dwell: hit.zone ? { [hit.zone.name]: sec } : {},
      seq: hit.zone ? [hit.zone.name] : [],
      best_cam: 'SIM',
      gaze_state: 'FIXATION',
      visible:true,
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
$('#autoDemoBtn').onclick=()=>{
  if(state.preview) return updateSim();
  resetLocalStats();
  startPreview();
  $('#autoDemoBtn').setAttribute('aria-pressed','true');
  $('#autoDemoBtn').textContent='시연 중지';
};
$('#simDemoBtn').onclick = () => {
  state.simMulti = !state.simMulti;
  $('#simDemoBtn').textContent = state.simMulti ? '1인 모드' : '다인원 시연';
  updateSim();
};

/* ───────── 공통 제어 · 보정 · 검증 ───────── */
async function stopAll() {
  const wasRunning=state.running && !state.joined;
  state.joined=false;
  clearInterval(state.joinTimer);
  if(state.inspection) endInspection();
  $('#streamMeter').hidden=$('#performance').hidden=true;
  state.inspectionResult=null;
  state.referenceFile=null;
  $('#checkReport').hidden=true;
  $('#autoDemoBtn').setAttribute('aria-pressed','false');
  $('#autoDemoBtn').textContent='자동 시연';
  state.running = false;
  if(exhibitionOrbit) viewer.setOrbit(false);
  state.preview=null;
  state.videoData=null;
  if(viewer.review) viewer.setReview(false);
  $('#tlRow').hidden=$('#tlCard').hidden=true;
  $('#gapKey').hidden=true;
  state.streamFile=null;
  state.feedHidden=false;
  showOriginal(false);
  $('#pip').classList.remove('recording','portrait');
  $('#pip').style.removeProperty('--ratio');
  if(state.autoHidCloud && !state.scene?.board && !state.scene?.panel){
    viewer.setCloudVisible(true);
    $('#cloudChk').checked=true;
    state.autoHidCloud=false;
  }
  finishCue();
  if(state.ws) {state.ws.close(); state.ws=null;}
  $('#vid').pause();
  if($('#vid').src.startsWith('blob:')) URL.revokeObjectURL($('#vid').src);
  $('#vid').removeAttribute('src');
  $('#vid').load();
  hideCameraFrame();
  $('#lensBtn').hidden=$('#quickVerifyBtn').hidden=true;
  if(state.src==='server_cam') $('#runBtn').textContent='카메라 시작';
  if(wasRunning){
    setBusy(true);
    try {await post('stop');} catch {toast('카메라 종료를 확인하지 못했어요. 서버 연결을 확인하세요.');}
    finally {setBusy(false);}
  }
}

$('#runBtn').onclick = () => state.src === 'video' ? analyzeVideo() : startServerCam();

$('#resetBtn').onclick = async () => {
  if (state.busy) return;
  if (state.running) {
    $('#resetBtn').disabled=true;
    try { await post('reset'); }
    catch(err) { toast(err.message); return; }
    finally { $('#resetBtn').disabled=false; }
  }
  finishCue();
  state.verifyHistory=[];
  $('#verifyResult').textContent='새 측정을 시작하세요.';
  if (state.preview) {resetLocalStats();startPreview();return;}
  if(state.inspectionResult){clearPlayback();videoMode();return;}
  if (state.src==='video') { $('#vid').currentTime=0; state._lastVidT=null; }
  resetLocalStats();
  if(state.src==='sim') updateSim();
  if(state.videoData) indexVideo(state.videoData);
  toast(state.videoData?'처음부터 재생해요.':state.running?'관람 기록과 개인 보정을 초기화했습니다. 카메라는 계속 작동합니다.':'통계를 초기화했습니다');
};

$('#tolSlider').oninput = () => {
  $('#tolVal').textContent = `${$('#tolSlider').value}°`;
  if (state.src === 'sim') updateSim();
  if(!state.running) return;
  fetch('/api/gaze/config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tol: +$('#tolSlider').value }),
  }).catch(() => {});
};

$('#blurChk').onchange = () => fetch('/api/gaze/config', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ privacy_blur: $('#blurChk').checked }) }).catch(() => {});
$('#flipChk').onchange = () => fetch('/api/gaze/config', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ flip_x: $('#flipChk').checked }) }).catch(() => {});

let audio, cueTimer;
function beep(hz) {
  if (!audio || audio.state !== 'running' || !$('#toneChk').checked) return;
  const t = audio.currentTime;
  const osc = audio.createOscillator(), volume = audio.createGain();
  osc.frequency.value = hz;
  volume.gain.setValueAtTime(0,t);
  volume.gain.linearRampToValueAtTime(.12,t+.012);
  volume.gain.exponentialRampToValueAtTime(.0001,t+.24);
  osc.connect(volume).connect(audio.destination);
  osc.start(t);
  osc.stop(t+.25);
}
function finishCue(done=false) {
  if(guidance) {
    clearTimeout(guidance.timeout);
    guidance=null;
    $('#aimGuide').hidden=true;
    $('#lensBtn').disabled=false;
  }
  clearTimeout(cueTimer);
  clearInterval(state.countdown);
  if(done) beep(480);
}

let guidance=null;
async function guidePanel(){
  if(!state.running || guidance) return;
  const id=state.selectedId;
  if(!state.liveState.people.some(p=>p.visible && p.id===id)) return toast('먼저 카메라에 보이는 관람객을 선택하세요.');
  const areas=products().slice().sort((a,b)=>a.x-b.x);
  const steps=[
    {kind:'lens',label:'상단 카메라 렌즈'},
    {kind:'zone',label:'포스터 왼쪽 단 중앙',target:areas[0].name},
    {kind:'zone',label:'포스터 오른쪽 단 중앙',target:areas.at(-1).name},
  ];
  if($('#toneChk').checked && window.AudioContext){
    try { audio ??= new AudioContext(); await audio.resume(); } catch { toast('화면 안내에 맞춰 주세요.'); }
  }
  finishCue();
  guidance={id,steps,index:0};
  $('#lensBtn').disabled=true;
  guideStep(guidance);
}

async function guideStep(session){
  if(!state.running || !state.liveState.people.some(p=>p.visible && p.id===session.id)){
    finishCue(); toast('같은 관람객을 찾을 수 없어 보정을 중단했어요.'); return;
  }
  const step=session.steps[session.index], duration=1.7;
  try {
    await post('calibrate',{kind:step.kind,person:session.id,target:step.target,duration});
  } catch(err) { if(session===guidance){finishCue();toast(err.message);} return; }
  if(session!==guidance) return;
  const start=performance.now()+800;
  beep([580,760,940][session.index]);
  cueTimer=setTimeout(()=>beep(1110),800);
  $('#aimGuide').hidden=false;
  $('#aimPlan').textContent='렌즈 → 왼쪽 단 중앙 → 오른쪽 단 중앙';
  const display=()=>{
    const t=performance.now()-start;
    $('#aimTime').value=Math.max(0,Math.min(1,t/(duration*1000)));
    $('#aimText').textContent='#'+session.id+'  ·  '+(session.index+1)+'/3  '+step.label+(t<0?'  준비':'  응시');
  };
  display();
  state.countdown=setInterval(display,80);
  session.timeout=setTimeout(()=>{finishCue();toast('연결을 확인하고 3점 보정을 다시 시작하세요.');},7500);
}

function advanceGuide(msg){
  clearTimeout(guidance.timeout);
  clearTimeout(cueTimer);
  clearInterval(state.countdown);
  if(!msg.includes('보정 완료') || ++guidance.index===guidance.steps.length){
    const ok=msg.includes('보정 완료');
    finishCue(true);
    $('#verifyResult').textContent=msg;
    toast(ok?msg+' · 3초 검증으로 확인하세요.':msg,3800);
  } else guideStep(guidance);
}

async function measure(kind){
  if(guidance && kind!=='reset') return toast('3점 보정이 끝난 후에 측정하세요.');
  if(!state.running) return toast('시선 지도에서 카메라를 켜 주세요.');
  const target=$('#verifyZoneSel').value;
  const person=+$('#verifyPerson').value;
  const duration=kind==='verify'?3:2;
  if(kind!=='reset' && !person) return toast('측정할 관람객이 보이지 않아요.');
  if(kind!=='reset' && $('#toneChk').checked && window.AudioContext){
    try {
      audio ??= new AudioContext();
      await audio.resume();
    } catch { toast('안내음이 꺼져 있어요. 화면 안내를 따라 주세요.'); }
  }
  try {
    await post(kind==='verify'?'verify':'calibrate',{target,person,kind,duration});
    finishCue();
    if(kind==='reset'){
      $('#verifyResult').textContent='개인 보정값을 지웠어요.';
      toast('개인 보정값을 지웠어요.');
      return;
    }
    beep(700);
    cueTimer = setTimeout(()=>beep(1020),800);
    const end=performance.now()+duration*1000+800;
    const display=()=>{
      const left=Math.max(0,(end-performance.now())/1000);
      const aim=kind==='lens'?'카메라 렌즈를':kind==='dist'?'정면 1m에서 렌즈를':target+' 중앙을';
      const text='#'+person+' · '+aim+' 바라보세요  '+(left>duration?'준비':left.toFixed(1)+'초');
      $('#verifyResult').textContent=text;
      toast(text,850);
      if(!left) clearInterval(state.countdown);
    };
    display(); state.countdown=setInterval(display,100);
  } catch(e){toast(e.message);}
}
$('#lensBtn').onclick=()=>state.scene?.panel && products().length>=2 ? guidePanel() : measure('lens');
$('#singleLensBtn').onclick=()=>{ $('#gearPop').hidden=true; measure('lens'); };
$('#distBtn').onclick=()=>{ $('#gearPop').hidden=true; measure('dist'); };
$('#quickVerifyBtn').onclick=()=>{
  document.querySelector('[data-page="report"]').click();
  $('.verify-panel').scrollIntoView({block:'start'});
};
$('#calZoneBtn').onclick=()=>measure('zone');
$('#verifyBtn').onclick=()=>measure('verify');
$('#calResetBtn').onclick=()=>measure('reset');
$('#pitchSlider').oninput=e=>{ $('#pitchVal').textContent=e.target.value+'°'; };
$('#pitchSlider').onchange=e=>{
  if(state.running) post('config',{pitch:+e.target.value}).then(()=>{
    finishCue();
    $('#verifyResult').textContent='기울기 변경 · 다시 렌즈를 보정하세요.';
    toast($('#verifyResult').textContent);
  }).catch(e=>toast(e.message));
};
$('#verifyPerson').onchange=e=>{state.selectedId=+e.target.value;};
$('#fullBtn').onclick=async()=>{
  if(document.fullscreenElement) await document.exitFullscreen();
  else if(document.body.classList.contains('exhibiting')) setExhibition(false);
  else {
    try { await document.documentElement.requestFullscreen(); }
    catch {
      // 임베디드 브라우저 등이 전체 화면을 허용하지 않아도 전시 조작은 유지한다.
      setExhibition(true);
      toast('전시 모드입니다. 브라우저 메뉴까지 숨기려면 F11을 누르세요.');
    }
  }
};
function renderVerifyBox(latest) {
  const pair=(label,key,suffix)=>'<div class="verify-metric">'+label+'<b>'+latest.before[key]+suffix+' → '+latest[key]+suffix+'</b></div>';
  $('#verifyResult').innerHTML='<strong>#'+latest.person+' · '+escape(latest.target)+'<br>개인 보정 전 → 후</strong>'+
    pair('적중률','hit_rate','%')+pair('중심 평균 오차','mean_err','°')+pair('지터 RMS','jitter_deg','°')+
    '<span class="note">유효 표본 '+latest.n+' / '+latest.frames+' 프레임</span>';
}

// 3D 뷰 컨트롤
const presets=document.querySelectorAll('.view-tools button[data-preset]');
let exhibitionOrbit=false;
viewer.onViewChange=(preset,moving)=>{
  for(const b of presets) b.classList.toggle('on',b.dataset.preset===preset);
  $('#spin').classList.toggle('on',moving);
  $('#spin').setAttribute('aria-pressed',String(moving));
  if(!moving) exhibitionOrbit=false;
};
for(const b of presets) b.onclick=()=>viewer.setPreset(b.dataset.preset);
$('#spin').onclick=()=>{
  exhibitionOrbit=false;
  viewer.setOrbit(!viewer.autoRotate);
};
function setExhibition(active) {
  document.body.classList.toggle('exhibiting',active);
  const btn=$('#fullBtn');
  btn.setAttribute('aria-pressed',String(active));
  btn.title=active?'전시 종료':'전시 전체 화면';
  btn.setAttribute('aria-label',btn.title);
  btn.querySelector('span').hidden=!active;
  if(active && (state.preview || state.running) && !viewer.reduced.matches && !viewer.autoRotate &&
      viewer.preset==='iso' && !$('#page-radar').hidden){
    exhibitionOrbit=true;
    viewer.setOrbit(true);
  } else if(exhibitionOrbit) viewer.setOrbit(false);
}
document.addEventListener('fullscreenchange',()=>setExhibition(!!document.fullscreenElement));
document.addEventListener('keydown',e=>{
  if(e.key==='Escape' && document.body.classList.contains('exhibiting') && !document.fullscreenElement)
    setExhibition(false);
});
$('#anonymous').onchange=e=>viewer.setAnonymous(e.target.checked,state.liveState.people||[],state.liveState.heatmap||[]);
$('#cloudChk').onchange = e => {state.autoHidCloud=false; viewer.setCloudVisible(e.target.checked);};
$('#heatChk').onchange = e => viewer.setHeatmapVisible(e.target.checked);

/* ───────── 대시보드 렌더링 ───────── */
function setupBoardMap(b) {
  const map=$('#boardMap');
  map.hidden=!b;
  if(!b) return;
  const svg=map.querySelector('svg');
  const img=map.querySelector('img');
  img.src=b.img;
  img.style.aspectRatio=b.w+'/'+b.h;
  svg.setAttribute('viewBox','0 0 '+b.w+' '+b.h);
  svg.innerHTML=products().map(z=>
    `<rect x="${z.x-b.x+(b.w-z.w)/2}" y="${b.y-z.y+(b.h-z.h)/2}" width="${z.w}" height="${z.h}" stroke="${z.color}"/>`
  ).join('')+'<circle r="3" visibility="hidden"/><path class="edge" d="M-7 -4 L0 0 L-7 4Z" visibility="hidden"/>';
}

function edgeEvidence(person){
  if(!person || person.looking_at) return null;
  const tr=state.visits?.tracks.get(person.id);
  if(!tr) return null;
  if(!state.videoData) return tr.gap?.to==null ? tr.gap : null;
  const t=state.frameIndex/state.videoData.fps;
  return tr.estimates.find(g=>t>=g.from && t<g.to);
}

function updateBoardMap(person,gap){
  const b=state.scene?.board;
  if(!b) return;
  const point=boardPoint(b,person);
  const mark=$('#boardMap circle');
  mark.setAttribute('visibility',point?.inside?'visible':'hidden');
  if(point?.inside){
    mark.setAttribute('cx',point.x-b.x+b.w/2);
    mark.setAttribute('cy',b.y-point.y+b.h/2);
  }
  const edge=$('#boardMap .edge');
  edge.setAttribute('visibility',gap && point && !point.inside?'visible':'hidden');
  const right=point?.x>b.x;
  if(gap && point && !point.inside)
    edge.setAttribute('transform',`translate(${right?b.w:0},${b.y-point.y+b.h/2}) scale(${right?1:-1},1)`);
  const caption=!person ? '테두리 안쪽이 포스터 판정 영역입니다.' :
    gap ? '포스터 '+gap.name+(right?' 오른쪽 ':' 왼쪽 ')+person.ang_err.toFixed(1)+'° 이탈 · 집계 제외' :
    !point?.inside ? '게시판 밖' : person.gaze_state==='SACCADE' ? '시선 이동 중' :
    person.looking_at ? '포스터 '+person.looking_at+' 응시' : '포스터 밖';
  $('#boardMap figcaption').textContent=caption;
}

let byKind=false;
for(const id of ['byArea','byKind']) $('#'+id).onclick=()=>{
  byKind=id==='byKind';
  $('#byKind').setAttribute('aria-pressed',String(byKind));
  $('#byArea').setAttribute('aria-pressed',String(!byKind));
  renderDashboard();
};
const unit=()=>state.scene?.board?'장':'개';

function renderDashboard() {
  const st=state.liveState;
  const ppl=(st.people||[]).filter(p=>p.visible!==false);
  $('#activeCnt').textContent = ppl.length+'명';
  if(!ppl.some(p=>p.id===state.selectedId)) state.selectedId=ppl[0]?.id??null;
  const sp=ppl.find(p=>p.id===state.selectedId);
  const items=ppl.map(p=>'<button class="person '+(p.id===state.selectedId?'on':'')+'" data-vid="'+p.id+
    '" aria-pressed="'+(p.id===state.selectedId)+'" aria-label="관람객 '+p.id+'">'+String(p.id).padStart(2,'0')+'</button>').join('');
  const roster=items || '<span class="note">감지된 관람객이 없어요.</span>';
  if($('#roster').dataset.signature!==roster) {
    $('#roster').innerHTML=roster; $('#roster').dataset.signature=roster;
  }
  const select=$('#verifyPerson');
  const ids=state.running ? ppl.map(p=>p.id).join(',') : '';
  if(select.dataset.ids!==ids){
    select.dataset.ids=ids;
    select.replaceChildren(...(ids ? ppl.map(p=>new Option('관람객 #'+p.id,p.id)) : [new Option('카메라 대기','')]));
  }
  if(state.running && sp) select.value=sp.id;
  viewer.selectedId=sp?.id;
  const gap=edgeEvidence(sp);
  updateBoardMap(sp,gap);
  const at=state.videoData ? state.frameIndex/state.videoData.fps : null;
  const span=sp && state.visits?.continuation(sp.id,at);
  const shift=sp && state.visits?.movement(sp.id,at);
  const z=zoneByName(sp?.looking_at);
  const focus=$('#focus');
  const focusKey=[sp?.id,z?.name,z?.kind,gap?.name,span?.name,span?.pending,shift?.toward,sp?.gaze_state,state.src,state.file].join('|');
  if(focus.dataset.key!==focusKey || !focus.querySelector('.readout')){
    focus.dataset.key=focusKey;
    const label=shift ? shift.toward+'번 방향 이동' : span ? '포스터 '+span.name+(span.pending?' 유지 후보':' 연속 추정') :
      z ? (state.scene.board ? '포스터 '+z.name : z.name) : sp ? (sp.gaze_state==='SACCADE'?'이동 중':'구역 밖') : '대기 중';
    focus.innerHTML='<div class="readout"><div><div class="who">'+(sp?'관람객 '+String(sp.id).padStart(2,'0')+'의 시선':'현재 시선')+(z && !state.scene.board?' · '+escape(categoryOf(z,state.scene)):'')+'</div>'+
      '<strong class="'+(span || shift?'boundary':'')+'">'+escape(label)+'</strong>'+
      '<div class="duration"></div><div class="detail"></div></div>'+(z?.img && !state.scene.board?'<img src="'+z.img+'" alt="">':'')+'</div>';
  }
  const duration=focus.querySelector('.duration');
  const elapsed=span && (at==null ? span.end : at+1/state.videoData.fps)-span.start;
  const seconds=shift ? '' : span ? Math.max(0,elapsed).toFixed(1) : z?(sp.cur_sec||0).toFixed(1):'';
  if(duration.dataset.time!==seconds){
    duration.dataset.time=seconds;
    duration.innerHTML=seconds?seconds+'<small>초</small>':'';
  }
  focus.querySelector('.detail').textContent=shift ? (z?'직접 판정 '+z.name+'번':'교점 이동 감지')+' · '+shift.toward+'번 응시 미확인' : span
    ? (span.pending?'같은 영역에 다시 잡히면 연속 여부를 확인합니다.':'경계 밖 추정 시간을 포함한 길이입니다.')
    : sp ? '정면 거리 '+Math.round(sp.pos_cm[2])+' cm'+
    (sp.jitter_deg!=null?'   ·   지터 '+sp.jitter_deg.toFixed(2)+'°':'')+(sp.calibrated?'   ·   보정됨':''):'';
  if(sp && !z && state.scene?.panel && sp.gaze_state==='FIXATION'){
    const b=state.scene.panel, p=boardPoint(b,sp);
    if(p && !p.inside){
      const dx=Math.abs(p.x-b.x)-b.w/2, dy=Math.abs(p.y-b.y)-b.h/2;
      const offset=[dx>0?(p.x<b.x?'왼쪽 ':'오른쪽 ')+Math.ceil(dx)+'cm':'',
        dy>0?(p.y<b.y?'아래 ':'위 ')+Math.ceil(dy)+'cm':''].filter(Boolean).join(' · ');
      focus.querySelector('.detail').textContent+=' · 추정 이탈 '+offset;
    }
  }
  const totals=st.totals||{};
  const areas=products();
  const ps=byKind ? groupAttention(state.scene,totals) : areas.slice().sort((a,b)=>(totals[b.name]||0)-(totals[a.name]||0));
  const sum=areas.reduce((s,p)=>s+(totals[p.name]||0),0);
  $('#kpiTotal').textContent=(st.total_visitors||0)+'명';
  $('#kpiSec').textContent=sum.toFixed(1)+'초';
  // 썸네일은 순위나 장면이 바뀔 때만 생성한다.
  const bars=$('#bars');
  const order=JSON.stringify([state.file,byKind,...ps.map(q=>q.name)]);
  if(bars.dataset.order!==order){
    bars.dataset.order=order;
    bars.innerHTML=ps.map((q,i)=>{
      const thumb=q.img && !state.scene.board?'<img src="'+(q.thumbnail||q.img)+'" alt="">':'<span class="mini-print" style="--bar:'+q.color+'"></span>';
      return '<div class="bar"><span class="rank">'+String(i+1).padStart(2,'0')+'</span>'+thumb+
        '<b>'+escape(q.name)+'</b><span class="track"><i></i></span><em></em></div>';
    }).join('');
  }
  ps.forEach((q,i)=>{
    const row=bars.children[i], time=byKind ? q.seconds : totals[q.name]||0;
    row.querySelector('i').style.width=time/Math.max(sum,.1)*100+'%';
    row.querySelector('em').textContent=time.toFixed(1)+'초';
  });
  const until=state.videoData ? state.frameIndex/state.videoData.fps : Infinity;
  const tracked=state.src!=='sim' && sp && state.visits?.tracks.has(sp.id);
  const seq=tracked ? state.visits.sequence(sp.id,until) : sp?.seq||[];
  $('#coverage').hidden=!tracked;
  $('#coverage').textContent=tracked ? new Set(seq).size+' / '+areas.length+unit() : '';
  $('#pathLabel').textContent=tracked?'응시 확인':'본 순서';
  $('#path').innerHTML=seq.length ? seq.slice(-5).map(chip).join('<span class="arr">→</span>') : '<span class="note">첫 응시를 기다리고 있어요.</span>';
  if (!state.videoData && !$('#page-report').hidden && performance.now()-(state.lastReport || 0)>300) renderReport();
  const al = st.alerts?.[0];
  if (al) {
    $('#alertStrip').hidden = false;
    $('#alertStrip').innerHTML = escape(al.msg);
    $('#tlCard').hidden = false;
  } else {
    $('#alertStrip').hidden = true;
    if (state.src !== 'video') $('#tlCard').hidden = true;
  }
}

/* ───────── 통계 리포트 ───────── */
function renderEvidence(track){
  const panel=$('#continuity');
  panel.hidden=!track.estimates.length && !track.shifts.length;
  if(panel.hidden) return;
  panel.innerHTML=track.spans.map(span=>{
    const total=span.end-span.start;
    const when=span.start.toFixed(2)+'–'+span.end.toFixed(2)+'초';
    return '<div class="evidence">'+chip(span.name)+'<span>연속 응시 추정 <b>'+total.toFixed(2)+
      '초</b></span><span>영역 안 <b>'+Math.max(0,total-span.estimated).toFixed(2)+
      '초</b></span><span class="gap-label">경계 밖 <b>'+span.estimated.toFixed(2)+
      '초</b></span><span>'+when+' · 최대 이탈 '+span.maxError.toFixed(1)+'°</span></div>';
  }).join('')+track.shifts.map(s=>
    '<div class="evidence">'+chip(s.name)+'<span>→ '+escape(s.toward)+'번 방향으로 교점 이동 <b>'+s.travel.toFixed(1)+
    'cm</b></span><span>'+escape(s.toward)+'번 응시 미확인</span><span>'+s.from.toFixed(2)+'–'+s.to.toFixed(2)+'초 · 이동 후보 구간</span></div>'
  ).join('')+'<p class="note">경계 밖 고정 구간은 연속 응시로 추정하되, 교점이 옆 영역 쪽으로 크게 이동하면 분리합니다. 추정 시간과 이동 후보는 순위·누적 응시·정확도 계산에서 제외합니다.</p>';
  if(state.videoData){
    const button=document.createElement('button');
    button.id='reviewGap';
    button.className='mini';
    button.textContent=track.shifts.length?'이동 후보 구간 보기 ↗':'연속 응시 구간 보기 ↗';
    button.onclick=()=>{
      const g=track.shifts[0] || track.spans[0];
      $('#tabs [data-page="radar"]').click();
      player.pause();
      player.currentTime=g.from!=null ? (g.from+g.to)/2 : (g.start+g.end)/2;
      state._jump=true;
    };
    panel.append(button);
  }
}

function categoryStorageKey(file,scene) {
  return 'eyeview.kinds.'+JSON.stringify([file,scene.title,scene.zones.map(z=>[z.name,z.kind,z.x,z.y,z.w,z.h])]);
}

function prepareCategories(file,scene) {
  state.kindStorage=categoryStorageKey(file,scene);
  const ps=products();
  const defaults=ps.map(z=>categoryOf(z,scene));
  let edits;
  try { edits=JSON.parse(localStorage.getItem(state.kindStorage)); } catch {}
  if(Array.isArray(edits) && edits.length===ps.length) ps.forEach((z,i)=>{
    if(typeof edits[i]==='string' && edits[i].trim() && edits[i].length<=30) z.kind=edits[i];
  });
  const form=$('#kindForm');
  $('#editKinds').open=false;
  form.replaceChildren(...ps.map(z=>{
    const label=document.createElement('label'), input=document.createElement('input');
    label.textContent=z.name;
    input.value=categoryOf(z,scene);
    input.maxLength=30;
    input.setAttribute('list','reportKinds');
    label.append(input);
    return label;
  }));
  const inputs=[...form.querySelectorAll('input')];
  function suggestions(){
    const names=new Set([...defaults,...inputs.map(el=>el.value.trim()).filter(Boolean)]);
    $('#reportKinds').replaceChildren(...[...names].map(n=>new Option(n,n)));
  }
  suggestions();
  form.onchange=suggestions;
  $('#saveKinds').onclick=()=>{
    const names=inputs.map(el=>el.value.trim() || '미분류');
    ps.forEach((z,i)=>{z.kind=names[i]; inputs[i].value=z.kind;});
    try {
      localStorage.setItem(state.kindStorage,JSON.stringify(names));
      toast('이 브라우저에 분류를 저장했습니다.');
    } catch { toast('저장 공간에 접근할 수 없어 현재 화면에만 적용했습니다.'); }
    $('#editKinds').open=false;
    delete $('#bars').dataset.order;
    renderDashboard();
    renderReport();
  };
  $('#resetKinds').onclick=()=>inputs.forEach((el,i)=>{el.value=defaults[i];});
}

function renderCategories(totals) {
  const groups=groupAttention(state.scene,totals,state.journeys);
  const leader=groups[0];
  $('#kindSummary').textContent=leader?.seconds>0
    ? leader.name+'에 '+leader.share.toFixed(1)+'% · '+leader.seconds.toFixed(1)+'초'
    : '아직 영역에 기록된 시선이 없습니다.';
  $('#kindBars').innerHTML=groups.map(g=>
    '<div class="kind-line"><b>'+escape(g.name)+'</b><span class="track"><i style="width:'+g.share+'%"></i></span>'+
    '<strong>'+g.share.toFixed(1)+'%</strong><span>'+g.seconds.toFixed(1)+'초</span>'+
    '<small>영역 '+g.areas+'개'+(state.journeys.size?' · 관람객 '+g.visitors+'명':'')+
    (g.top?' · 최장 응시 '+escape(g.top):'')+'</small></div>').join('');
  $('#kindNote').textContent='영역 밖 시간은 제외합니다. 같은 분류 안에서 여러 영역을 본 관람객은 추적 ID당 한 번만 셉니다.';
}

function renderReport() {
  state.lastReport=performance.now();
  const st = state.videoData?.summary || state.liveState;
  const demo = state.preview || state.src==='sim';
  $('.report-hero').classList.toggle('measuring',state.running);
  $('.verify-panel').hidden=!state.running && (state.src!=='server_cam' || !state.verifyHistory.length);
  const checked=state.inspectionResult;
  const track=singleTrack();
  const sample=state.samples.find(s=>s.file===state.referenceFile);
  const reference=sample?.truth;
  const seq=track ? state.visits.sequence(track.id) : [];
  $('#orderCheck').hidden=!track || !!demo;
  if(!$('#orderCheck').hidden){
    $('#reportCoverage').textContent=new Set(seq).size+' / '+products().length+unit()+' 응시 확인';
    $('#orderExpected').parentElement.hidden=!reference;
    $('#orderExpected').textContent=reference?.join(' → ') || '';
    $('#orderObserved').textContent=seq.join(' → ') || '아직 0.3초 이상 이어진 응시가 없습니다.';
    $('#referenceNote').hidden=!reference;
    $('#sampleReview').hidden=!sample?.review;
    $('#sampleReview strong').textContent=sample?.review || '';
    renderEvidence(track);
  }
  $('#reportTitle').textContent=checked?'실시간 영상 검사':demo?'가상 관람객 기록':state.videoData?'영상 관람 기록':'관람 기록';
  let context=st.total_visitors ? '측정 종료' : '기록 없음';
  if(checked) context=`${checked.fps} FPS · 감지 ${checked.detected} / 처리 ${checked.processed} · 건너뜀 ${checked.dropped} · 처리 P95 ${checked.p95_ms} ms`;
  else if(state.inspection) context='녹화 영상 검사 중';
  else if(state.videoData) context=timeLabel(state.videoData.duration)+' 전체 영상';
  else if(demo) context='시뮬레이션 예시';
  else if(state.running) context='실시간 측정 중';
  $('#reportContext').textContent=[state.scene?.title,context].filter(Boolean).join('  /  ');
  $('#reportExports').hidden=!!demo;
  $('.verify-panel .ctrl-grp').hidden=!state.running;
  const ps = products();
  const totMap = st.totals || {};
  attentionReport(state.scene,ps,st,state.journeys);
  renderCategories(totMap);
  const uniq = st.unique_counts || {};
  const fix = st.fixations || {};
  const sumSec = ps.reduce((a, q) => a + (totMap[q.name] || 0), 0);
  const top = ps.reduce((b, q) => (totMap[q.name] || 0) > (totMap[b?.name] || 0) ? q : b, null);

  $('#reportKpis').innerHTML = `
    <div class="kpi"><small>누적 추적 ID</small><b>${st.total_visitors || 0}개</b></div>
    <div class="kpi"><small>총 응시 시간</small><b>${sumSec.toFixed(1)}초</b></div>
    <div class="kpi"><small>가장 오래 본 영역</small><b>${top && (totMap[top.name] || 0) > 0 ? escape(top.name) : '-'}</b></div>
    <div class="kpi"><small>영역 간 이동</small><b>${(st.transitions || []).reduce((a, b) => a + b.n, 0)}회</b></div>`;

  $('#reportJourneys').innerHTML=[...state.journeys.values()].slice(-20).reverse().map(p=>{
    const ranked=Object.entries(p.dwell).sort((a,b)=>b[1]-a[1]);
    const best=ranked[0];
    const path=demo ? p.seq : state.visits.sequence(p.id);
    const count=demo ? '' : '<small>'+new Set(path).size+' / '+ps.length+unit()+'</small>';
    return '<div class="journey"><b>'+String(p.id).padStart(2,'0')+'</b><div class="path">'+count+path.slice(-12).map(chip).join('<span>→</span>')+'</div><span>'+
      (best?escape(best[0])+' · '+best[1].toFixed(1)+'초':'응시 대기')+'</span></div>';
  }).join('') || '<span class="note">아직 기록된 동선이 없어요.</span>';
  const headers=Array.from($('#reportTbl thead tr').cells,cell=>escape(cell.textContent));
  $('#reportTbl tbody').innerHTML = [...ps]
    .sort((a, b) => (totMap[b.name] || 0) - (totMap[a.name] || 0))
    .map(q => {
      const s = totMap[q.name] || 0, u = uniq[q.name] || 0, f = fix[q.name] || 0;
      const pct = sumSec > 0 ? (s / sumSec * 100).toFixed(1) : '0.0';
      const avg = f > 0 ? (s / f).toFixed(1) : '0.0';
      const share=`<span class="share"><span class="track"><i style="width:${pct}%"></i></span>${pct}%</span>`;
      const values=[chip(q.name)+'<small class="table-kind">'+escape(categoryOf(q,state.scene))+'</small>',s.toFixed(1)+'초',share,u+'명',f+'회',avg+'초'];
      return '<tr>'+values.map((v,i)=>`<td data-label="${headers[i]}">${v}</td>`).join('')+'</tr>';
    }).join('');

  $('#reportFlows').innerHTML = (st.transitions || []).length
    ? st.transitions.map(t => `<div class="flow-item"><span>${escape(t.from)} → ${escape(t.to)}</span><b>${t.n}회</b></div>`).join('')
    : '<p class="note">아직 시선 전환 데이터가 없습니다.</p>';

  $('#longVisits').hidden=!st.alerts?.length;
  $('#reportAlerts').innerHTML = (st.alerts || []).map(a =>
    `<div class="flow-item"><span>${escape(a.msg)}</span><small>${a.sec}초</small></div>`).join('');
}

$('#csvBtn').onclick = () => {
  const st = state.videoData?.summary || state.liveState, ps = products(), totMap = st.totals || {};
  const sumSec = ps.reduce((a, q) => a + (totMap[q.name] || 0), 0);
  const rows = [['관심 영역', '분류', '누적응시(초)', '점유율(%)', '관심방문자(명)', '시선고정횟수']];
  ps.forEach(q => {
    const s = totMap[q.name] || 0;
    rows.push([q.name, categoryOf(q,state.scene), s.toFixed(1), sumSec > 0 ? (s / sumSec * 100).toFixed(1) : '0.0', st.unique_counts?.[q.name] || 0, st.fixations?.[q.name] || 0]);
  });
  const csv = '\ufeff' + rows.map(r => r.map(c => `"${String(c).replace(/^[=+@-]/, "'$&").replace(/"/g, '""')}"`).join(',')).join('\r\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  a.download = `eyeview_report_${Date.now()}.csv`;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};

$('#jsonBtn').onclick = () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify({ scene: state.file,
    areas:products().map(z=>({name:z.name,category:categoryOf(z,state.scene)})),
    categories:groupAttention(state.scene,(state.videoData?.summary || state.liveState).totals,state.journeys),
    inspection:state.inspectionResult, stable_visits:singleTrack()?.events.map(e=>e.name), visit_evidence:state.visits.export(), stats: state.videoData?.summary || state.liveState, journeys:[...state.journeys.values()], verify: state.src==='server_cam'?state.verifyHistory:[] }, null, 2)], { type: 'application/json' }));
  a.download = `eyeview_report_${Date.now()}.json`;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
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
    if (pg === 'report') { renderReport(); $('#page-report').scrollTop=0; }
  };
});

window.addEventListener('scene-saved', async e => {
  await loadScenes();
  await setSource('server_cam');
  $('#sceneSel').value = e.detail;
  await useScene(e.detail);
  document.querySelector('#tabs [data-page="radar"]').click();
});

(async () => {
  viewer.onPick=id=>{state.selectedId=id; renderDashboard();};
  $('#roster').onclick=e=>{
    const button=e.target.closest('[data-vid]');
    if(button){state.selectedId=+button.dataset.vid; renderDashboard();}
  };
  await setSource('server_cam');
  loadSystem();
  await loadSamples();
  const list = await loadScenes();
  if (list.length) {
    const params=new URLSearchParams(location.search);
    const b4 = list.find(x=>x.file===params.get('scene')) || list.find(x=>x.preferred===true)
      || list.find(x => x.file === 'gallery.json') || list[list.length - 1];
    $('#sceneSel').value = b4.file;
    await useScene(b4.file);
    const sampleKey=params.get('stream') || params.get('sample');
    // A second local report tab must not reopen or close the exhibition camera.
    if(!sampleKey && params.get('join')==='1' && state.scene?.panel) {
      const sys=await fetch('/api/system',{cache:'no-store'}).then(r=>r.json()).catch(()=>null);
      if(sys?.gaze_running && !state.running && state.file===b4.file && state.src==='server_cam'){
        state.joined=state.running=true;
        state.received=false;
        state.cameraLabel='실시간 · CAM '+sys.cam_ids.join(' + ');
        $('#runBtn').textContent='연결 종료';
        $('#lensBtn').hidden=$('#quickVerifyBtn').hidden=false;
        openWS();
        state.joinTimer=setInterval(async()=>{
          const live=await fetch('/api/system',{cache:'no-store'}).then(r=>r.json()).catch(()=>null);
          if(state.joined && live?.gaze_running===false) {
            await stopAll();
            cameraReady();
          }
        },3000);
      }
    }
    const item=state.samples.find(s=>s.file===sampleKey);
    if(item){
      await setSource('video');
      $('#videoSel').value=item.file;
      $('#videoMode').value=params.has('stream')?'stream':'replay';
      videoMode();
      await analyzeVideo();
    } else if(sampleKey) toast('로컬 샘플을 찾지 못했어요. 영상 재생에서 직접 선택하세요.');
  }
})();
