// 사진·영상 복원 → 카메라 기준점 → 관심 영역 편집 → 공간 저장
import { targetAt } from './magnet.js';
import { BoothViewer3D } from './viewer3d.js';

const $ = s => document.querySelector(s);
$('.scan-side').hidden=true;
let pick = 'camera', data = null, busy = false, dragBox = null;
let scan3d, editing = null;
const zoneNames = new Map(), zoneKinds = new Map();
const steps = [...document.querySelectorAll('#steps li')];
const stepTo = k => steps.forEach((li, i) => { li.classList.toggle('done', i < k); li.classList.toggle('on', i === k); });
const status = s => {
  $('#scanStatus').textContent=s;
  $('#uploadMsg').textContent=s;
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

function setView(v, reveal=false) {
  const cloud=data?.cloud, info=data?.capture;
  const multiple=info?.used>1;
  const points=$('[data-v="points"]');
  points.hidden=!cloud?.p?.length;
  points.textContent=multiple?'전체 시점':'공간 점군';
  $('[data-v="3d"]').hidden=!cloud?.mesh;
  if(v==='3d' && !cloud?.mesh) v='points';
  if(v==='points' && points.hidden) v='photo';
  document.querySelectorAll('#viewSeg button').forEach(b => {
    b.classList.toggle('on', b.dataset.v === v);
    b.setAttribute('aria-pressed',String(b.dataset.v===v));
  });
  const is3 = v !== 'photo';
  $('#scanCloud').hidden = !is3;
  $('#photoWrap').hidden = is3;
  $('#cloudCap').hidden = !is3;
  $('#scanNext').hidden=!is3;
  $('#scanNext').textContent=data?.camera?'영역 편집 →':'웹캠 위치 지정 →';
  if (is3 && cloud) {
    try {
      if(!scan3d) scan3d=new BoothViewer3D($('#scanCloud'));
      scan3d.resize();
      if(scan3d.raw !== cloud || scan3d.mode!==v) {
        scan3d.setRawCloud(cloud,v==='points',reveal);
        scan3d.raw=cloud;
        scan3d.mode=v;
      }
    } catch {
      setView('photo');
      status('3D 화면을 열 수 없어 사진에서 계속합니다. 브라우저의 그래픽 가속을 확인하세요.');
      return;
    }
    $('#cloudCap b').textContent=(data.mode || 'MoGe-2')+' · '+(info?.used || 1)+'장 사용';
    $('#cloudCap span').textContent=v==='points'
      ? (multiple?'여러 화면을 합친 ':'')+'3D 점 '+(cloud.p.length/3).toLocaleString()+'개'
      : '기준 사진을 입힌 표면 · 빈 곳은 보간';
    $('#pickNote').textContent=data.camera?'영역 편집을 눌러 범위를 조절하세요.':'복원 결과를 확인한 뒤 웹캠 위치 지정을 누르세요.';
  } else if(data) {
    $('#pickNote').textContent=photoNote(data);
    paint();
  }
  hint();
}

document.querySelectorAll('#viewSeg button').forEach(b => { b.onclick = () => setView(b.dataset.v); });
$('#scanNext').onclick=()=>setView('photo');

const stepK = d => !d.camera ? 1 : !(d.zones || []).length ? 2 : 3;

function hint() {
  if (!data) return;
  const is3 = !$('#scanCloud').hidden;
  if (is3) { $('#scanHint').textContent = '드래그로 회전 · 휠로 확대'; return; }
  const map = {
    camera: '1단계: 사진에서 웹캠(정면 카메라) 위치를 클릭하세요',
    sam_poster: '대상을 클릭해 추가 · 표시된 영역을 클릭해 분류 수정',
    box: '대상을 둘러싸도록 드래그하세요',
    lasso: '윤곽을 따라 드래그 · 놓으면 닫기 · Esc로 취소',
    extra_cam: '추가 카메라(CAM1+) 위치를 클릭하세요',
    stand: '관람객이 서는 바닥 위치를 클릭하세요',
    poster: '포스터 가운데를 왼쪽부터 클릭하세요',
  };
  $('#scanHint').textContent = editing!==null ? (editing+1)+'번 범위를 다시 그리세요 · Esc로 취소' : map[pick] || '관심 영역을 지정하세요';
}

const selected = new Set();
const keyOf = z => JSON.stringify(z.box || z.name);
const rows = () => [...document.querySelectorAll('#zoneList .zrow')];
const kindInput = i => $('#zoneList .zone-kind[data-i="'+i+'"]');
function choices(first=[]) {
  const own = data.zones.map(z=>zoneKinds.get(keyOf(z))).filter(Boolean);
  const options = new Set([...first, ...own, ...data.categories]);
  $('#categoryList').replaceChildren(...[...options].map(name=>new Option(name,name)));
}

function updateSelection(source) {
  $('#batchEdit').hidden = !selected.size;
  $('#applyKind').textContent = selected.size+'개 적용';
  if (!selected.size) $('#batchKind').value='';
  else if (source!=null) $('#batchKind').value=kindInput(source).value;
  rows().forEach((row,i)=>{
    row.querySelector('.zone-check').checked=selected.has(i);
    row.classList.toggle('chosen',selected.has(i));
  });
  paint();
}
$('#cancelKind').onclick = () => { selected.clear(); updateSelection(); };
$('#batchKind').onfocus = () => choices();
$('#applyKind').onclick = () => {
  const kind=$('#batchKind').value.trim();
  if (!kind) { $('#batchKind').focus(); return; }
  for(const i of selected) {
    kindInput(i).value=kind;
    zoneKinds.set(keyOf(data.zones[i]),kind);
  }
  status(selected.size+'개 영역을 ‘'+kind+'’로 분류했습니다.');
  selected.clear();
  updateSelection();
};
$('#batchKind').onkeydown=e=>{ if(e.key==='Enter' && !e.isComposing) $('#applyKind').click(); };

function editZones(zs) {
  selected.clear();
  $('#zoneList').innerHTML = !zs.length
    ? '<p class="note">자동 분류를 시작하거나 사진에서 대상을 클릭하세요.</p>'
    : zs.map(z => `
      <div class="zrow">
        <label class="zone-index" style="--mark:${z.color}"><input type="checkbox" class="zone-check" aria-label="영역 ${z.i+1} 선택">${String(z.i+1).padStart(2,'0')}</label>
        <input class="zone-name" data-i="${z.i}" placeholder="영역 이름" aria-label="영역 ${z.i+1} 이름">
        <input list="categoryList" class="zone-kind" data-i="${z.i}" maxlength="30" placeholder="분류 입력" aria-label="영역 ${z.i+1} 분류">
        <button class="mini del-zone" data-i="${z.i}" aria-label="영역 ${z.i+1} 삭제">×</button>
        <div class="zone-actions">
          <small>${Math.round(z.w)}×${Math.round(z.h)} cm${z.members>1?' · '+z.members+'개 묶음':''}</small>
          <button class="redraw">범위 수정</button>
          ${z.similar?.length ? '<button class="similar">비슷한 '+z.similar.length+'개 선택</button>':''}
        </div>
      </div>`).join('');
  rows().forEach((row,i)=>{
    const z=zs[i], key=keyOf(z), name=row.querySelector('.zone-name'), kind=kindInput(i);
    name.value=zoneNames.get(key) ?? z.name;
    name.oninput=()=>{
      zoneNames.set(key,name.value);
      $('#scaleZoneSel').options[i].text=(name.value || z.name)+' ('+Math.round(z.w)+'cm)';
    };
    kind.value=zoneKinds.get(key) ?? z.category;
    if(z.options?.length) {
      const options=document.createElement('div');
      options.className='kind-options';
      options.textContent='추천';
      z.options.forEach(label=>{
        const b=document.createElement('button');
        b.textContent=label;
        b.onclick=()=>{ kind.value=label; kind.oninput(); };
        options.append(b);
      });
      row.append(options);
    }
    kind.onfocus=()=>{ choices(z.options); kind.select(); };
    kind.oninput=()=>zoneKinds.set(key,kind.value.trim());
    kind.title=z.options?.length ? '추천 순서  '+z.options.join(' · ') : '직접 분류를 입력하세요';
    row.onpointerenter=()=>paint(z);
    row.onpointerleave=()=>paint();
    row.addEventListener('focusin',e=>{
      row.classList.toggle('suggest',e.target===kind || !!e.target.closest('.kind-options'));
      paint(z);
    });
    row.addEventListener('focusout',e=>{
      if(!row.contains(e.relatedTarget)) row.classList.remove('suggest');
      paint();
    });
    row.querySelector('.redraw').onclick=()=>{
      if(busy) return;
      setPick(pick==='lasso' || z.kind==='영역(올가미)'?'lasso':'box');
      editing=i;
      setView('photo');
      paint(z);
      $('#scanView').scrollIntoView({block:'nearest'});
    };
    row.querySelector('.zone-check').onchange=e=>{
      if(e.target.checked) selected.add(i); else selected.delete(i);
      updateSelection(selected.size===1 ? [...selected][0] : null);
    };
    if(z.similar?.length) row.querySelector('.similar').onclick=()=>{
      selected.clear();
      for(const n of [i,...z.similar]) selected.add(n);
      updateSelection(i);
      $('#batchKind').focus({preventScroll:true});
      $('#batchKind').select();
      status('기준 영역을 포함했습니다. 체크를 바꾼 뒤 분류를 적용하세요.');
    };
  });
  updateSelection();
}

function show(d) {
  editing=null;
  if(d.views) {
    $('#scanViews').hidden=d.views.length<2;
    $('#viewStrip').replaceChildren(...d.views.map((src,i)=>{
      const image=new Image();
      image.src=src;
      image.alt=i?'추가 시점 '+i:'기준 사진';
      return image;
    }));
  }
  data = { ...data, ...d };
  d = data;
  $('#drop').hidden = true;
  $('.scan-side').hidden=false;
  $('#scanView').hidden = false;
  $('#scanImg').src = d.image;
  $('[data-k="lasso"]').hidden=!d.lasso;
  const zs = d.zones || [];
  editZones(zs);
  const info=d.capture;
  $('#captureAdvice').textContent=info ? (info.sampled>1 ? info.used+' / '+info.sampled+'장 사용 · 기준 '+info.reference+'번 · ' : '')+info.advice : '';
  $('#undoBtn').disabled=!zs.length;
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
  $('#pickNote').textContent = photoNote(d);
  hint();
}

function photoNote(d) {
  return !d.camera
    ? '1단계: 먼저 사진 속 웹캠(카메라) 위치를 클릭하세요.'
    : !d.zones.length
      ? '자동 분류를 누르거나, 사진에서 대상을 클릭하세요.'
      : `영역 ${d.zones.length}개 · 분류를 직접 입력하거나 여러 개를 체크해 한 번에 바꾸세요.`;
}

document.addEventListener('keydown',e=>{
  if(e.key!=='Escape' || busy) return;
  if(dragBox) { dragBox=null; paint(); hint(); }
  else if(editing!==null || pick==='lasso') setPick('sam_poster');
});

function setPick(k, keepEdit=false) {
  if(!keepEdit) editing=null;
  dragBox=null;
  paint();
  pick = k;
  $('.snap-control').hidden=k==='lasso';
  $('#lassoNote').hidden=k!=='lasso';
  document.querySelectorAll('#pickSeg button, #pickSegAdv button').forEach(b => b.classList.toggle('on', b.dataset.k === k));
  hint();
}

document.querySelectorAll('#pickSeg button, #pickSegAdv button').forEach(b => {
  b.onclick = () => {
    if(busy) return;
    const draw=['box','lasso'].includes(b.dataset.k);
    if(draw && !data?.camera) {
      setPick('camera');
      if(data) setView('photo');
      status('먼저 사진에서 웹캠 위치를 클릭하세요.');
      return;
    }
    setPick(b.dataset.k,draw);
    if (data) setView('photo');
  };
});

async function upload(files) {
  if (!files?.length || busy) return;
  busy = true;
  const fd = new FormData();
  for (const f of files) fd.append('files', f);
  $('#drop').classList.add('busy');
  const job = crypto.randomUUID?.() ?? Date.now()+'-'+Math.random().toString(36).slice(2);
  const started = performance.now();
  const input = $('#photoIn'), quick = $('#quickViewBtn'), elapsed = $('#scanElapsed');
  input.disabled = true;
  $('#drop').setAttribute('aria-busy','true');
  status('파일 전송 중');
  let active = true, polling = false, switching = false, requested = false, details = '';
  async function progress() {
    const sec = Math.floor((performance.now()-started)/1000);
    elapsed.textContent = details + sec + '초 경과';
    if (polling || switching) return;
    polling = true;
    try {
      const r = await fetch('/api/scan/progress/'+job, {cache:'no-store', signal:AbortSignal.timeout(4000)});
      const state = await r.json();
      if (!active || switching || !state.message) return;
      details = state.sampled>1 ? state.used+' / '+state.sampled+'장 사용 · ' : '';
      elapsed.textContent = details + sec + '초 경과';
      if (requested && state.can_quick) return;
      if ($('#uploadMsg').textContent !== state.message) status(state.message);
      quick.hidden = !state.can_quick || requested;
    } catch {
      if (active && !switching) status('진행 상태 다시 확인 중');
    } finally {
      polling = false;
    }
  }
  quick.onclick = async () => {
    quick.disabled = switching = true;
    status('기준 화면으로 전환 요청 중');
    try {
      const result = await api('quick/'+job, {});
      requested = result.accepted;
      if (active && requested) status('다중 시점 계산 종료 중');
    } catch {
      if (active) status('전환 요청 실패 · 복원 진행 중');
    } finally {
      if (active) {
        quick.hidden = true;
        quick.disabled = switching = false;
      }
    }
  };
  const timer = setInterval(progress, 1000);
  try {
    const d = await api('photo?job='+job, fd, true);
    data = null;
    zoneNames.clear();
    zoneKinds.clear();
    setPick('camera');
    show(d);
    status(d.msg || '3D 복원 완료');
    const scan3D=files.length>1 || d.capture?.sampled>1 ||
      [...files].some(f=>f.type.startsWith('video/') || /\.(mp4|mov|avi|mkv|webm|m4v)$/i.test(f.name));
    setView(scan3D?'3d':'photo',scan3D);
  } catch (err) {
    status(err instanceof TypeError && err.message==='Failed to fetch'
      ? '서버에 연결할 수 없습니다. 실행 상태를 확인하고 같은 파일을 다시 선택하세요.' : err.message);
  } finally {
    active = false;
    clearInterval(timer);
    quick.hidden = true;
    quick.disabled = false;
    quick.onclick = null;
    elapsed.textContent = '';
    input.disabled = false;
    input.value = '';
    $('#drop').removeAttribute('aria-busy');
    $('#drop').classList.remove('busy');
    busy = false;
  }
}

$('#photoIn').onchange = e => upload(e.target.files);
$('#reuploadBtn').onclick = () => {
  if (busy) return;
  selected.clear();
  editing=null;
  data = null;
  $('#scanView').hidden = true;
  status('');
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

function paint(zone, path) {
  if(!data || $('#photoWrap').hidden) return;
  const cv=$('#boxCanvas'), r=$('#scanImg').getBoundingClientRect();
  if(!r.width || !r.height) return;
  cv.style.width=r.width+'px';
  cv.style.height=r.height+'px';
  const scale=window.devicePixelRatio || 1;
  const w=Math.round(r.width*scale), h=Math.round(r.height*scale);
  if(cv.width!==w || cv.height!==h){ cv.width=w; cv.height=h; }
  const ctx=cv.getContext('2d');
  ctx.setTransform(w/data.w,0,0,h/data.h,0,0);
  ctx.clearRect(0,0,data.w,data.h);
  const unit=data.w/r.width;
  function outline(p) {
    if(!p?.length) return;
    ctx.beginPath();
    ctx.moveTo(...p[0]);
    for(let i=1;i<p.length;i++) ctx.lineTo(...p[i]);
    ctx.closePath();
    ctx.fillStyle='rgba(255,236,156,.28)';
    ctx.fill('evenodd');
    ctx.lineJoin='round';
    ctx.lineWidth=4*unit;
    ctx.strokeStyle='#181c1d';
    ctx.stroke();
    ctx.lineWidth=2*unit;
    ctx.strokeStyle='#fff594';
    ctx.stroke();
  }
  for(const i of selected) data.zones[i].outline.forEach(outline);
  if(editing!==null) zone=data.zones[editing];
  if(zone && !selected.has(zone.i)) zone.outline.forEach(outline);
  if(path) outline(path);
  if(dragBox) {
    const {x0,y0,x1,y1}=dragBox;
    outline(dragBox.points || [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]);
  }
}

const snapOn=e=>$('#snapChk').checked && !e.altKey;
const target=(e,x,y)=>pick==='sam_poster' && snapOn(e)
  ? targetAt(data,x,y,8*data.w/$('#scanImg').getBoundingClientRect().width) : null;
$('#scanImg').onload=()=>paint();
$('#scanImg').onpointerleave=()=>{ if(!dragBox) { paint(); hint(); } };
$('#snapChk').onchange=()=>{ paint(); hint(); };
new ResizeObserver(()=>paint()).observe($('#scanImg'));

$('#scanImg').onpointerdown = e => {
  if (!data || busy || !['box','lasso'].includes(pick) || e.button!==0 || !e.isPrimary) return;
  const [x,y]=imgCoords(e);
  dragBox={x0:x,y0:y,x1:x,y1:y,snap:snapOn(e),pointer:e.pointerId};
  if(pick==='lasso') dragBox.points=[[x,y]];
  $('#scanImg').setPointerCapture(e.pointerId);
  paint();
};

$('#scanImg').onpointermove = e => {
  if(!data || busy) return;
  const [x,y]=imgCoords(e);
  if (dragBox) {
    if(dragBox.pointer!==e.pointerId) return;
    if(dragBox.points) {
      const [a,b]=dragBox.points.at(-1);
      if(Math.hypot(x-a,y-b)<1.5) return;
      if(dragBox.points.length>=2047) dragBox.points=dragBox.points.filter((_,i)=>i%2===0);
      dragBox.points.push([x,y]);
    }
    dragBox.x1=x; dragBox.y1=y; paint(); return;
  }
  if(pick!=='sam_poster') return;
  const match=target(e,x,y);
  paint(match?.zone,match?.path);
  if(match?.zone) $('#scanHint').textContent='클릭해 '+(match.zone.i+1)+'번 분류 수정 · '+kindInput(match.zone.i).value;
  else if(match) $('#scanHint').textContent='클릭하면 표시된 범위 안에서 윤곽을 찾습니다';
  else hint();
};

$('#scanImg').onpointercancel = $('#scanImg').onlostpointercapture = e => {
  if(dragBox?.pointer===e.pointerId) { dragBox=null; paint(); }
};

$('#scanImg').onpointerup = async e => {
  if (!data || busy || e.button!==0 || !e.isPrimary) return;
  const [x,y]=imgCoords(e);
  const match=target(e,x,y);
  if(match?.zone) {
    const input=kindInput(match.zone.i);
    input.scrollIntoView({block:'nearest'});
    input.focus({preventScroll:true});
    input.select();
    return;
  }
  let payload={kind:pick,x,y};
  if (pick==='box' || pick==='lasso') {
    const box=dragBox;
    if(!box || box.pointer!==e.pointerId) return;
    dragBox=null;
    paint();
    if(box.points) {
      if(box.points.length<3) { status('윤곽을 따라 조금 더 길게 드래그하세요.'); return; }
      payload={kind:'lasso',points:[...box.points,[x,y]],replace:editing};
    } else {
      if(Math.abs(x-box.x0)<8 || Math.abs(y-box.y0)<8) return;
      payload={kind:'box',x0:box.x0,y0:box.y0,x1:x,y1:y,replace:editing,snap:box.snap && snapOn(e)};
    }
  } else if (match) payload={kind:'box', ...match.box, snap:true};
  if (pick==='camera' && data.zones.length && !confirm('카메라를 옮기면 현재 영역이 지워집니다. 계속할까요?')) return;
  busy=true;
  $('#scanView').classList.add('working');
  try {
    const d=await api('point',payload);
    const idx=payload.replace;
    if(idx!=null) {
      const before=keyOf(data.zones[idx]), after=keyOf(d.zones[idx]);
      for(const map of [zoneNames,zoneKinds]) {
        if(map.has(before)) map.set(after,map.get(before));
      }
      setPick('sam_poster');
    }
    show(d);
    const added=idx==null && ['sam_poster','box','lasso'].includes(payload.kind);
    if(added) $('#zoneList').scrollTop=$('#zoneList').scrollHeight;
    status(d.msg || (added?'영역을 추가했습니다. 이름과 분류를 확인하세요.':$('#pickNote').textContent));
  } catch(err) { status(err.message); }
  busy=false;
  $('#scanView').classList.remove('working');
};

async function detectAreas(fast) {
  if (!data || busy) return;
  if (!data.camera) { status('먼저 사진에서 카메라 위치를 한 번 클릭하세요.'); return; }
  if(data.zones?.length && !confirm('현재 영역을 새 탐지 결과로 교체할까요?')) return;
  busy = true;
  setView('photo');
  setPick('sam_poster');
  $('#scanView').classList.add('working');
  const mode=fast ? $('#areaMode').value : 'poster';
  const start=performance.now();
  const progress=()=>status('영역을 찾고 분류하는 중 · '+Math.floor((performance.now()-start)/1000)+'초');
  progress();
  const timer=setInterval(progress,1000);
  try {
    const d = await api(mode==='poster' ? 'auto_posters?fast='+fast : 'areas?fine='+(mode==='fine'), {});
    show(d);
    status(d.msg || '관심 영역 탐지 완료');
  } catch (err) { status(err.message); }
  clearInterval(timer);
  busy = false;
  $('#scanView').classList.remove('working');
};

$('#autoPosterBtn').onclick=()=>detectAreas(true);
$('#deepScan').onclick=()=>detectAreas(false);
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
  const title=$('#titleIn').value.trim() || '컴에듀니온 부스';
  const slug=title.replace(/[^0-9A-Za-z가-힣_-]+/g,'_').slice(0,40);
  const existing=[...$('#sceneSel').options].some(o=>o.value.toLowerCase()===slug.toLowerCase()+'.json');
  if(existing && !confirm('같은 이름의 저장된 공간을 덮어쓸까요?')) return;
  const names = (data.zones || []).map(z => z.name);
  document.querySelectorAll('#zoneList .zone-name').forEach(inp => {
    const i = +inp.dataset.i;
    if (inp.value.trim()) names[i] = inp.value.trim();
  });
  const categories=data.zones.map(z=>kindInput(z.i).value.trim() || '미분류');
  busy = true;
  try {
    const r = await api('save', { categories, title, names });
    stepTo(4);
    status(r.msg);
    window.dispatchEvent(new CustomEvent('scene-saved', { detail: r.file }));
  } catch (err) {
    status(err.message);
  }
  busy = false;
};
