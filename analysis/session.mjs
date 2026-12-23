// Only session aliases and measurement fields are exported.
const round = n => +n.toFixed(3);
const pct = (n,total) => total ? round(100*n/total) : 0;
const nonnegative = x => Number.isFinite(x) && x>=0 ? x : 0;
const pathText = parts => parts.map(p=>p.join(' → ')).join(' / ');

function itemFor(tr,name) {
  if (!tr.items.has(name)) tr.items.set(name,{name,seconds:0,bouts:0,stable:0,returns:0});
  return tr.items.get(name);
}

function interrupt(tr) {
  tr.current=null;
  tr.segment=null;
  tr.runStart=null;
}

// Read VisitLog's already-confirmed direct runs. Estimated continuations are excluded.
function recordStable(tr,item,log,time) {
  const run=log?.run;
  if (!run?.stable || run.name!==item.name) return;
  if (tr.runStart===run.start) {
    tr.episodes.at(-1).last=time;
    return;
  }
  tr.runStart=run.start;
  const previous=tr.episodes.at(-1);
  const first=round(time-(log.last-run.start));
  if (!tr.segment || !previous || first-previous.last>1) {
    tr.segment=[];
    tr.paths.push(tr.segment);
    tr.seen=new Set();
  }
  if (tr.segment.at(-1)!==item.name) {
    if (tr.seen.has(item.name)) item.returns++;
    tr.seen.add(item.name);
    tr.segment.push(item.name);
  }
  item.stable++;
  tr.episodes.push({name:item.name,first:Math.max(0,first),last:time,segment:tr.paths.length});
}

export class Session {
  constructor(zones,source) {
    this.id=crypto.randomUUID();
    this.source=source;
    this.tracks=new Map();
    this.zones=new Map(zones.map((z,i)=>[z.name,z.i??i]));
    this.ambiguous=zones.length!==this.zones.size;
    this.gaps=0;
    this.frames=0;
  }

  observe(people,time,visits) {
    if (!Number.isFinite(time) || time<=this.last) return;
    this.start??=time;
    const t=round(time-this.start);
    if (time-this.last>.25) {
      this.gaps++;
      for (const tr of this.present) interrupt(tr);
    }
    this.last=time;
    this.frames++;
    const visible=new Set();
    for (const p of people) {
      if (p.visible===false || p.id==null) continue;
      if (!this.tracks.has(p.id)) {
        this.tracks.set(p.id,{alias:'V'+(this.tracks.size+1),items:new Map(),path:[],
          paths:[],episodes:[],firstSeen:t,samples:0,hits:0});
      }
      const tr=this.tracks.get(p.id);
      if (visible.has(tr)) continue;
      visible.add(tr);
      tr.samples++;
      tr.lastSeen=t;
      const hit=this.zones.has(p.looking_at) ? p.looking_at : null;
      for (const [name,seconds] of Object.entries(p.dwell||{})) {
        if (!this.zones.has(name) || !Number.isFinite(seconds) || seconds<0) continue;
        const item=itemFor(tr,name);
        item.seconds=Math.max(item.seconds,seconds);
      }
      if (hit!==null) {
        const item=itemFor(tr,hit);
        tr.hits++;
        item.first??=t;
        item.last=t;
        if (hit!==tr.current) item.bouts++;
        if (tr.path.at(-1)!==hit) tr.path.push(hit);
        const log=visits?.tracks.get(p.id);
        recordStable(tr,item,log,t);
      }
      tr.current=hit;
    }
    for (const tr of this.present||[]) if (!visible.has(tr)) interrupt(tr);
    this.present=visible;
  }

  snapshot(stats={}) {
    const rows=[],profiles=[],moves=new Map();
    let multiple=0,engaged=0;
    const byArea=new Map([...this.zones.keys()].map(name=>[name,[]]));
    for (const tr of this.tracks.values()) {
      const items=[...tr.items.values()].sort((a,b)=>b.seconds-a.seconds);
      const total=round(items.reduce((sum,x)=>sum+x.seconds,0));
      if (items.length) engaged++;
      if (items.length>1) multiple++;
      const path=pathText(tr.paths);
      const profile={id:tr.alias,firstSeen:tr.firstSeen,lastSeen:tr.lastSeen,total,
        visibleSamples:tr.samples,hitSamples:tr.hits,stablePath:path,
        episodes:tr.episodes.map(x=>({...x})),items:[]};
      profiles.push(profile);
      for (const part of tr.paths) {
        for (let i=1;i<part.length;i++) {
          const from=part[i-1],to=part[i],key=JSON.stringify([from,to]);
          if (!moves.has(key)) moves.set(key,{from,to,n:0,ids:new Set()});
          const edge=moves.get(key);
          edge.n++;
          edge.ids.add(tr.alias);
        }
      }
      for (const x of items) {
        const id=this.zones.get(x.name),share=pct(x.seconds,total);
        profile.items.push({...x,id,share});
        byArea.get(x.name).push(x);
        rows.push([this.id,tr.alias,id,x.name,x.seconds,x.first??null,x.last??null,
          x.bouts,share,tr.path.join(' → '),x.stable,x.returns,path,total]);
      }
      if (!items.length) rows.push([this.id,tr.alias,null,'',0,null,null,0,0,'',0,0,'',0]);
    }
    const areas=[...this.zones].map(([name,id])=>{
      const items=byArea.get(name);
      const positive=items.filter(x=>x.seconds>0);
      const sum=round(positive.reduce((s,x)=>s+x.seconds,0));
      const seconds=nonnegative(stats.totals?.[name]);
      return {name,id,seconds,visitors:nonnegative(stats.unique_counts?.[name]),
        fixations:nonnegative(stats.fixations?.[name]),observed:positive.length,
        stableVisitors:items.filter(x=>x.stable).length,returning:items.filter(x=>x.returns).length,
        mean:positive.length?round(sum/positive.length):null,
        difference:round(seconds-sum),missingTimes:items.filter(x=>x.first==null).length};
    }).sort((a,b)=>b.seconds-a.seconds);
    const seconds=round(areas.reduce((s,x)=>s+x.seconds,0));
    let rank=0;
    areas.forEach((x,i)=>{
      if (!i || x.seconds!==areas[i-1].seconds) rank=i+1;
      x.rank=x.seconds?rank:null;
      x.share=pct(x.seconds,seconds);
    });
    const transitions=(stats.transitions||[]).filter(x=>this.zones.has(x.from)&&this.zones.has(x.to))
      .map(({from,to,n})=>({from,to,n})).sort((a,b)=>b.n-a.n);
    const stableFlows=[...moves.values()].map(({from,to,n,ids})=>({from,to,n,visitors:ids.size}))
      .sort((a,b)=>b.n-a.n);
    return {version:2,id:this.id,source:this.source,ended:new Date().toISOString(),rows,areas,
      profiles,stableFlows,frames:this.frames,gaps:this.gaps,seconds,transitions,tracks:this.tracks.size,
      visitors:stats.total_visitors??this.tracks.size,multiple,engaged,ambiguous:this.ambiguous};
  }
}

export function csv(rows,version=2) {
  const header=['세션 ID','익명 ID','영역 ID','전시물','누적 응시(초)','첫 관측(초)',
    '마지막 관측(초)','관측 응시 구간 수','개인 응시 비율(%)','영역 이동 순서'];
  if (version>=2) header.push('안정 응시 구간 수','다른 영역 후 재응시 횟수','안정 경로','개인 총 응시(초)');
  const cell=v=>'"'+String(v??'').replace(/^[\s\uFEFF]*[=+@-]|^[\t\r\n]/u,"'$&").replaceAll('"','""')+'"';
  return '\uFEFF'+[header,...rows].map(row=>row.map(cell).join(',')).join('\r\n');
}
