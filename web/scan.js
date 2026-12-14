// 부스 만들기 (공간 스캔): 원클릭 프리셋 OR 사진/영상 3D 복원 → 카메라 위치 → 포스터 자동 탐지/클릭 → 저장
import { BoothViewer3D } from './viewer3d.js';

const $ = s => document.querySelector(s);
$('.scan-side').hidden=true;
let pick = 'camera', data = null, busy = false, dragBox = null;
let scan3d;
const zoneNames = new Map();
const steps = [...document.querySelectorAll('#steps li')];
const stepTo = k => steps.forEach((li, i) => { li.classList.toggle('done', i < k); li.classList.toggle('on', i === k); });
const status = s => {
  $('#scanStatus').textContent=s;
  let msg=$('#uploadMsg');
  if(!msg){msg=document.createElement('div');msg.id='uploadMsg';msg.setAttribute('role','status');$('#drop').append(msg);}
  msg.textContent=s;
};

async function api(path, body, isForm) {
  const r = await fetch('/api/scan/' + path, isForm ? { method: 'POST', body } : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || '서버 오류');
  return j;
}

async function runPreset(preset) {
  if (busy) return;
  busy = true;
  status('즉시 테스트 배치 생성 중…');
  try {
    const r = await api('quick_preset', { preset });
    status(r.msg);
    window.dispatchEvent(new CustomEvent('scene-saved', { detail: r.file }));
  } catch (err) {
    status(err.message);
  }
  busy = false;
}
$('#quickDeskBtn').onclick = () => runPreset('desk2');
$('#quickBoothBtn').onclick = () => runPreset('booth4');

function setView(v) {
  document.querySelectorAll('#viewSeg button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
  const is3 = v === '3d';
  $('#scanCloud').hidden = !is3;
  $('#photoWrap').hidden = is3;
  $('#cloudCap').hidden = !is3;
  if (is3 && data?.cloud) {
    if(!scan3d) scan3d=new BoothViewer3D($('#scanCloud'));
    scan3d.resize();
    if(scan3d.raw !== data.cloud) {
      scan3d.setRawCloud(data.cloud);
      scan3d.raw=data.cloud;
    }
  }
  hint();
}

document.querySelectorAll('#viewSeg button').forEach(b => { b.onclick = () => setView(b.dataset.v); });

const stepK = d => !d.camera ? 1 : !(d.zones || []).length ? 2 : 3;

function hint() {
  if (!data) return;
  const is3 = !$('#scanCloud').hidden;
  if (is3) { $('#scanHint').textContent = '3D 미리보기 (드래그 회전 · 휠 확대)'; return; }
  const map = {
    camera: '1단계: 사진에서 웹캠(정면 카메라) 위치를 클릭하세요',
    sam_poster: '2단계: 포스터 위를 클릭하면 AI가 영역을 자동 추출합니다',
    box: '마우스로 포스터 영역을 드래그해 사각형을 그리세요',
    extra_cam: '추가 카메라(CAM1+) 위치를 클릭하세요',
    stand: '관람객이 서는 바닥 위치를 클릭하세요',
    poster: '포스터 가운데를 왼쪽부터 클릭하세요',
  };
  $('#scanHint').textContent = map[pick] || '포스터 구역을 지정하세요';
}

function show(d) {
  data = { ...data, ...d };
  d = data;
  $('#drop').hidden = true;
  $('.scan-side').hidden=false;
  $('#scanView').hidden = false;
  $('#scanImg').src = d.image;
  const zs = d.zones || [];

  $('#zoneList').innerHTML = !zs.length
    ? '<p class="note">‘포스터 자동 찾기’를 누르거나 사진에서 포스터를 클릭하세요.</p>'
    : zs.map(z => `
      <div class="zrow">
        <span class="chip" style="background:${z.color}">${z.i + 1}</span>
        <input data-i="${z.i}" placeholder="포스터 이름" aria-label="포스터 ${z.i+1} 이름">
        <small>${Math.round(z.w)}×${Math.round(z.h)}cm</small>
        <button class="mini del-zone" data-i="${z.i}" title="삭제">×</button>
      </div>`).join('');

  document.querySelectorAll('#zoneList input').forEach(el=>{
    const z=zs[+el.dataset.i];
    const key=JSON.stringify(z.box);
    el.value=zoneNames.get(key) || z.name;
    el.oninput=()=>zoneNames.set(key,el.value);
  });
  $('#saveBtn').disabled=!zs.length;
  $('#autoPosterBtn').disabled=!d.camera;
  document.querySelectorAll('.del-zone').forEach(b => {
    b.onclick = async () => {
      if (busy) return;
      busy = true;
      try { show(await api('point', { kind: 'delete_zone', index: +b.dataset.i })); }
      catch (err) { status(err.message); }
      busy = false;
    };
  });

  const ecs = d.extra_cams || [];
  $('#extraCamList').innerHTML = ecs.map((c, idx) =>
    `<span class="vpill">${c.name} <button class="mini del-cam" data-i="${idx}" style="padding:1px 5px">×</button></span>`
  ).join('');
  document.querySelectorAll('.del-cam').forEach(b => {
    b.onclick = async () => {
      if (busy) return;
      busy = true;
      try { show(await api('point', { kind: 'delete_cam', index: +b.dataset.i })); }
      catch (err) { status(err.message); }
      busy = false;
    };
  });

  $('#scaleZoneSel').replaceChildren(...(zs.length
    ? zs.map(z => new Option((zoneNames.get(JSON.stringify(z.box)) || z.name)+' ('+Math.round(z.w)+'cm)',z.i))
    : [new Option('구역 없음','')]));

  const k = stepK(d);
  stepTo(k);
  if (k >= 2 && pick === 'camera') setPick('sam_poster');
  $('#pickNote').textContent = !d.camera
    ? '1단계: 먼저 사진 속 웹캠(카메라) 위치를 클릭하세요.'
    : !zs.length
      ? '2단계: ‘포스터 자동 찾기’를 누르거나, 각 포스터를 한 번씩 클릭하세요.'
      : `포스터 ${zs.length}개 지정됨 · 이름을 확인하고 아래 ‘저장’을 누르세요.`;
  hint();
}

function setPick(k) {
  pick = k;
  document.querySelectorAll('#pickSeg button, #pickSegAdv button').forEach(b => b.classList.toggle('on', b.dataset.k === k));
  hint();
}

document.querySelectorAll('#pickSeg button, #pickSegAdv button').forEach(b => {
  b.onclick = () => {
    setPick(b.dataset.k);
    if (data) setView('photo');
  };
});

async function upload(files) {
  if (!files?.length || busy) return;
  busy = true;
  const fd = new FormData();
  for (const f of files) fd.append('files', f);
  $('#drop').classList.add('busy');
  const multi=files.length>1 || files[0].type.startsWith('video/');
  const started=performance.now();
  const input=$('#photoIn');
  input.disabled=true;
  $('#drop').setAttribute('aria-busy','true');
  const progress=()=>{
    const sec=Math.floor((performance.now()-started)/1000);
    status((multi?'여러 시점 복원 중':'정면 사진 복원 중')+' · '+sec+'초'+
      (sec>=15?' · 첫 실행에는 모델 준비 시간이 필요합니다.':''));
  };
  progress();
  const timer=setInterval(progress,1000);
  try {
    const d = await api('photo', fd, true);
    data = null;
    zoneNames.clear();
    setPick('camera');
    show(d);
    setView('photo');
    if (d.cloud) {
      $('#cloudCap').innerHTML = `<b>${d.mode || 'MoGe-2'} 3D 복원</b><span>${d.cloud.mesh ? '사진을 입힌 깊이 메쉬' : (d.cloud.c.length / 3).toLocaleString()+'개 점'}</span>`;
    }
    status(d.msg || '3D 복원 완료');
  } catch (err) {
    status(err instanceof TypeError && err.message==='Failed to fetch'
      ? '서버에 연결할 수 없습니다. 실행 상태를 확인하고 같은 파일을 다시 선택하세요.' : err.message);
  }
  clearInterval(timer);
  input.disabled=false;
  input.value='';
  $('#drop').removeAttribute('aria-busy');
  $('#drop').classList.remove('busy');
  busy = false;
}

$('#photoIn').onchange = e => upload(e.target.files);
$('#reuploadBtn').onclick = () => {
  if (busy) return;
  data = null;
  $('#scanView').hidden = true;
  $('#drop').hidden = false;
  $('.scan-side').hidden=true;
  $('#photoIn').value = '';
  stepTo(0);
};

function imgCoords(e) {
  const img = $('#scanImg');
  const r = img.getBoundingClientRect();
  return [
    Math.max(0, Math.min(data.w-1, (e.clientX - r.left) / r.width * data.w)),
    Math.max(0, Math.min(data.h-1, (e.clientY - r.top) / r.height * data.h)),
  ];
}

function drawBoxPreview() {
  const cv = $('#boxCanvas'), img = $('#scanImg');
  const r = img.getBoundingClientRect();
  cv.style.width = r.width+'px';
  cv.style.height = r.height+'px';
  cv.width = r.width;
  cv.height = r.height;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!dragBox) return;
  const x0 = dragBox.x0 / data.w * cv.width, y0 = dragBox.y0 / data.h * cv.height;
  const x1 = dragBox.x1 / data.w * cv.width, y1 = dragBox.y1 / data.h * cv.height;
  ctx.strokeStyle = '#f59e0b';
  ctx.lineWidth = 2.5;
  ctx.fillStyle = 'rgba(245,158,11,0.2)';
  ctx.fillRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
  ctx.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
}

$('#scanImg').onpointerdown = e => {
  if (!data || busy) return;
  const [x, y] = imgCoords(e);
  if (pick === 'box') {
    dragBox = { x0: x, y0: y, x1: x, y1: y };
    $('#scanImg').setPointerCapture(e.pointerId);
    drawBoxPreview();
  }
};

$('#scanImg').onpointermove = e => {
  if (!dragBox) return;
  const [x, y] = imgCoords(e);
  dragBox.x1 = x;
  dragBox.y1 = y;
  drawBoxPreview();
};

$('#scanImg').onpointercancel = () => {
  dragBox = null;
  drawBoxPreview();
};

$('#scanImg').onpointerup = async e => {
  if (!data || busy) return;
  const [x, y] = imgCoords(e);
  if (pick === 'box' && dragBox) {
    const b = dragBox;
    dragBox = null;
    drawBoxPreview();
    if (Math.abs(b.x1 - b.x0) < 10 || Math.abs(b.y1 - b.y0) < 10) return;
    busy = true;
    $('#scanView').classList.add('working');
    try { show(await api('point', { kind: 'box', x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1 })); }
    catch (err) { status(err.message); }
    busy = false;
    $('#scanView').classList.remove('working');
    return;
  }
  busy = true;
  $('#scanView').classList.add('working');
  try { show(await api('point', { kind: pick, x, y })); }
  catch (err) { status(err.message); }
  busy = false;
  $('#scanView').classList.remove('working');
};

async function autoPosters(fast) {
  if (!data || busy) return;
  if (!data.camera) { status('먼저 사진에서 카메라 위치를 한 번 클릭하세요.'); return; }
  busy = true;
  $('#scanView').classList.add('working');
  status('AI가 포스터를 자동 탐지 중…');
  try {
    const d = await api('auto_posters?fast='+fast, {});
    show(d);
    status(d.msg || '포스터 자동 탐지 완료');
  } catch (err) { status(err.message); }
  busy = false;
  $('#scanView').classList.remove('working');
};

$('#autoPosterBtn').onclick=()=>autoPosters(true);
$('#deepScan').onclick=()=>autoPosters(false);
$('#undoBtn').onclick = async () => {
  if (!data || busy) return;
  busy = true;
  try { show(await api('point', { kind: 'undo' })); }
  catch (err) { status(err.message); }
  busy = false;
};

$('#scaleBtn').onclick = async () => {
  if (!data || busy) return;
  const index = +$('#scaleZoneSel').value;
  const real_cm = +$('#scaleRealCm').value;
  if (!real_cm || real_cm < 10) { status('실제 가로 크기(cm)를 입력하세요.'); return; }
  busy = true;
  try {
    const d = await api('scale', { index, real_cm });
    show(d);
    if (!$('#scanCloud').hidden) setView('3d');
    status(d.msg);
  } catch (err) { status(err.message); }
  busy = false;
};

$('#saveBtn').onclick = async () => {
  if (!data || busy) return;
  const names = (data.zones || []).map(z => z.name);
  document.querySelectorAll('#zoneList input').forEach(inp => {
    const i = +inp.dataset.i;
    if (inp.value.trim()) names[i] = inp.value.trim();
  });
  busy = true;
  try {
    const r = await api('save', { title: $('#titleIn').value.trim() || '컴에듀니온 부스', names });
    stepTo(4);
    status(r.msg);
    window.dispatchEvent(new CustomEvent('scene-saved', { detail: r.file }));
  } catch (err) {
    status(err.message);
  }
  busy = false;
};
