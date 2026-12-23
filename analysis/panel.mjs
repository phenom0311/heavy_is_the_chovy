import './rules.js';
import {Session,csv} from './session.mjs';
import {report,visitorText} from './narrative.mjs';
import {pdf} from './pdf.mjs';

const panel=document.createElement('details');
panel.className='verify-panel';
panel.innerHTML=`<summary style="cursor:pointer">세션 분석 보고서</summary>
  <div class="ctrl-grp" style="flex-wrap:wrap;margin:12px 0">
    <select aria-label="저장한 세션" style="max-width:100%"></select>
    <button>방문객 CSV</button><button>보고서 JSON</button><button>보고서 PDF</button>
    <button>기록 삭제</button>
  </div>
  <p class="note" role="status"></p><article style="white-space:pre-wrap;overflow-wrap:anywhere"></article>`;
document.querySelector('#reportKpis').after(panel);
const menu=panel.querySelector('select'), status=panel.querySelector('p');
const [detail,json,print,remove]=panel.querySelectorAll('button');
const sessions=new Map();
let active;

const db=new Promise((resolve,reject)=>{
  const req=indexedDB.open('aiview-reports',1);
  req.onupgradeneeded=()=>req.result.createObjectStore('reports',{keyPath:'id'});
  req.onsuccess=()=>resolve(req.result);
  req.onerror=()=>reject(req.error);
});
async function storage(method,arg) {
  const database=await db;
  return new Promise((resolve,reject)=>{
    const tx=database.transaction('reports','readwrite');
    const store=tx.objectStore('reports');
    const request=method==='getAll'?store.getAll():store[method](arg);
    tx.oncomplete=()=>resolve(request.result);
    tx.onabort=()=>reject(tx.error);
  });
}
function visitorPanel(profiles) {
  const box=document.createElement('div');
  box.style.cssText='padding:16px 0;border-block:1px solid var(--line);white-space:normal';
  const label=document.createElement('label'), picker=document.createElement('select');
  label.textContent='방문객 상세  ';
  picker.setAttribute('aria-label','익명 방문객 선택');
  picker.style.maxWidth='100%';
  for (const p of profiles) picker.add(new Option(p.id+' · '+p.total+'초 · '+p.items.length+'개 영역',p.id));
  label.append(picker);
  const detail=document.createElement('div');
  detail.style.cssText='white-space:pre-wrap;line-height:1.8;margin-top:10px';
  box.append(label,detail);
  function update() {
    const p=profiles[picker.selectedIndex];
    detail.textContent=visitorText(p);
    if (!p.episodes.length) return;
    const events=document.createElement('details'), summary=document.createElement('summary');
    summary.textContent='안정 응시 시점 보기 · '+p.episodes.length+'구간';
    events.append(summary);
    for (const e of p.episodes) {
      const row=document.createElement('div');
      row.textContent='경로 '+e.segment+'  ·  '+e.name+'  ·  '+e.first+'초 ~ '+e.last+'초';
      events.append(row);
    }
    detail.append(events);
  }
  picker.onchange=update;
  update();
  return box;
}

function draw() {
  const s=sessions.get(menu.value);
  for (const button of [detail,json,print,remove]) button.disabled=!s;
  const body=panel.querySelector('article');
  body.replaceChildren();
  if (!s) return;
  for (const [i,[title,value]] of s.report.sections.entries()) {
    if (i===2 && s.profiles?.length) body.append(visitorPanel(s.profiles));
    const h=document.createElement('h4'), p=document.createElement('p');
    h.textContent=title;
    p.textContent=value;
    body.append(h,p);
  }
}
function display(id) {
  const list=[...sessions.values()].sort((a,b)=>b.ended.localeCompare(a.ended));
  menu.replaceChildren(...list.map(s=>new Option(
    new Date(s.ended).toLocaleString()+' · '+s.source+' · '+s.id.slice(0,6)+' · '+s.report.mode,s.id)));
  if (sessions.has(id)) menu.value=id;
  panel.querySelector('summary').textContent='세션 분석 보고서 · '+list.length+'건';
  draw();
}
menu.onchange=draw;
function failed() {status.textContent='브라우저 저장 실패 · 창을 닫기 전 다운로드하세요.';}
storage('getAll').then(list=>{
  for (const s of list) if (!sessions.has(s.id)) sessions.set(s.id,s);
  display(menu.value);
}).catch(failed);
display();
remove.onclick=async()=>{
  const id=menu.value;
  if (!confirm('선택한 세션의 브라우저 기록을 삭제할까요?')) return;
  sessions.delete(id);
  display();
  try {await storage('delete',id);} catch {status.textContent='저장된 기록을 삭제하지 못했습니다.';}
};
function download(ext,make) {
  const s=sessions.get(menu.value);
  const a=document.createElement('a');
  a.download='aiview_'+s.id+'.'+ext;
  a.href=URL.createObjectURL(make(s));
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
detail.onclick=()=>download('csv',s=>new Blob([csv(s.rows,s.version??1)],{type:'text/csv;charset=utf-8'}));
json.onclick=()=>download('json',s=>new Blob([JSON.stringify(s,null,2)],{type:'application/json'}));
print.onclick=()=>download('pdf',pdf);

export function begin(zones,source) {
  active=new Session(zones,source);
}
export function collect(people,time,visits) {
  active?.observe(people,time,visits);
}
export async function finish(stats) {
  if (!active) return;
  const s=active.snapshot(stats);
  active=null;
  s.report=report(s);
  sessions.set(s.id,s);
  display(s.id);
  panel.open=true;
  status.textContent='브라우저에 저장 중';
  let saved=true;
  try {await storage('put',s);} catch {saved=false;}
  if (!saved) failed();
  else status.textContent='이 브라우저에 저장됨 · 공용 PC에서는 다운로드 후 기록을 삭제하세요.';
}
