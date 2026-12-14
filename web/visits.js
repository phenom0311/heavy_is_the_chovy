// A visit needs direct evidence. A possible continuation is only annotated after
// reacquisition and never changes the tracker, dwell, heatmap or calibration.
const HOLD=.30, MAX_GAP=3, MAX_ERROR=8, MAX_TRAVEL=30;

export function boardPoint(board,person) {
  if(!board || !person?.ray || person.visible===false || person.ray[2]>=-.01) return null;
  const k=(board.d-person.pos_cm[2])/person.ray[2];
  if(k<=0 || k>800) return null;
  const [x,y]=person.pos_cm.map((v,i)=>v+person.ray[i]*k);
  return {x,y,inside:Math.abs(x-board.x)<=board.w/2 && Math.abs(y-board.y)<=board.h/2};
}

// Only the exposed side of an outer poster on a known flat board qualifies.
// Never fill an interior gap between two posters, or infer from a filename.
function outsideEdge(board,zones,previous,p){
  const point=boardPoint(board,p);
  const z=zones.find(q=>q.name===previous);
  if(!point || !z || !Number.isFinite(p.ang_err) || !(p.ang_err>=0 && p.ang_err<=MAX_ERROR)
     || Math.abs(z.d-board.d)>.1 || Math.abs(point.y-z.y)>z.h/2) return false;
  const dx=point.x-z.x;
  const side=Math.sign(dx);
  return Math.abs(dx)>z.w/2 && !zones.some(q=>q!==z && (q.x-z.x)*side>0);
}

// A nearly constant viewing angle does not mean a constant target while walking.
// Track the projected point in the board frame. Even if it re-enters the same
// outside panel, sustained inward travel by half the panel spacing warrants review.
// The direction is evidence of movement only, never a hit on the neighbour.
function watchDrift(board,zones,g,p,t,step) {
  const point=boardPoint(board,p);
  if(!point) return;
  if(!g.axis) {
    const origin=zones.find(z=>z.name===g.name);
    const side=Math.sign(point.x-origin.x);
    const next=zones.filter(z=>(origin.x-z.x)*side>0 && Math.abs(z.d-board.d)<.1 &&
      Math.abs(z.y-origin.y)<(origin.h+z.h)/2).sort((a,b)=>side*(b.x-a.x))[0];
    if(!next) return;
    g.axis={side,next:next.name,spacing:Math.abs(origin.x-next.x),points:[],peak:-Infinity};
  }
  const a=g.axis;
  const window=Math.max(.2,2*step+.001);
  a.points=a.points.filter(row=>t-row.t<window-1e-6);
  a.points.push({t,x:point.x*a.side});
  if(a.points.length<3) return;
  const xs=a.points.map(row=>row.x).sort((x,y)=>x-y);
  const value=(xs[Math.floor(xs.length/2)]+xs[Math.floor((xs.length-1)/2)])/2;
  if(value>=a.peak) { a.peak=value; a.peakAt=t; }
  a.travel=a.peak-value;
  if(a.travel>=a.spacing/2) a.crossed ??= t;
  else a.crossed=null;
}

function interrupt(track){
  track.run=null;
  track.gap=null;
}

export class VisitLog {
  constructor(board,zones){
    this.board=board;
    this.zones=zones;
    this.tracks=new Map();
    this.present=new Set();
  }

  observe(people,t,step=0){
    const seen=new Set();
    for(const p of people){
      if(p.visible===false) continue;
      seen.add(p.id);
      let tr=this.tracks.get(p.id);
      if(!tr){
        tr={id:p.id,events:[],estimates:[],spans:[],shifts:[]};
        this.tracks.set(p.id,tr);
      }
      if(t===tr.last) continue;
      // Local uploads can be sampled at 7.5 Hz. Allow one such interval, never
      // bridge a long stall or an explicit disappearance.
      if(t<tr.last || t-tr.last>Math.max(.125,Math.min(.2,step*1.1))) interrupt(tr);
      tr.last=t;
      if(p.gaze_state!=='FIXATION'){
        interrupt(tr);
        continue;
      }
      const name=p.looking_at;
      if(!name){
        if(tr.run?.stable)
          tr.gap={name:tr.run.name,from:t,origin:tr.run.position,maxError:0,
                  start:tr.run.start,previous:tr.run.span};
        tr.run=null;
        const g=tr.gap;
        if(!g || g.to!=null || t-g.from>MAX_GAP ||
            !outsideEdge(this.board,this.zones,g.name,p) ||
            Math.hypot(...p.pos_cm.map((x,i)=>x-g.origin[i]))>MAX_TRAVEL){
          tr.gap=null;
        }else {
          g.maxError=Math.max(g.maxError,p.ang_err);
          watchDrift(this.board,this.zones,g,p,t,step);
        }
        continue;
      }
      if(p.ang_err!==0){
        interrupt(tr);
        continue;
      }
      if(tr.run?.name!==name){
        tr.run={name,start:t,samples:0};
        if(tr.gap && tr.gap.name===name && t-tr.gap.from<=MAX_GAP) tr.gap.to=t;
        else tr.gap=null;
      }
      const run=tr.run;
      if(tr.gap) watchDrift(this.board,this.zones,tr.gap,p,t,step);
      run.position=p.pos_cm;
      run.samples++;
      if(run.span) run.span.end=t+step;
      if(run.review) run.review.end=t+step;
      if(run.stable || run.samples<3 || t-run.start+Math.min(step,.1)<HOLD-1e-6) continue;
      run.stable=true;
      if(tr.events.at(-1)?.name!==name) tr.events.push({name,at:t});
      if(tr.gap){
        const {from,to,maxError,axis}=tr.gap;
        const shifted=axis?.crossed!=null && t-axis.crossed+Math.min(.1,step)>=.12;
        if(shifted) {
          run.review={name,toward:axis.next,from:axis.peakAt,to:t,crossedAt:axis.crossed,
            travel:axis.travel,confirmedAt:t,end:t+step};
          tr.shifts.push(run.review);
        }
        // After an inward shift, stop the possible hold at the outermost
        // smoothed observation. Do not join the whole return to the old target.
        const end=shifted ? Math.min(to,axis.peakAt) : to;
        if(end>from) {
          tr.estimates.push({name,from,to:end,maxError,confirmedAt:t});
          const span=tr.gap.previous || {name,start:tr.gap.start,estimated:0,maxError:0};
          if(!tr.gap.previous) tr.spans.push(span);
          span.estimated+=end-from;
          span.end=shifted ? end : t+step;
          span.maxError=Math.max(span.maxError,maxError);
          if(!shifted) run.span=span;
        }
        tr.gap=null;
      }
    }
    for(const id of this.present) if(!seen.has(id)) interrupt(this.tracks.get(id));
    this.present=seen;
  }

  continuation(id,t) {
    const tr=this.tracks.get(id);
    if(!tr) return null;
    if(t!=null) return tr.spans.find(s=>s.start<=t && t<s.end);
    if(tr.gap) return {start:tr.gap.previous?.start ?? tr.gap.start,end:tr.last,name:tr.gap.name,pending:true};
    return tr.run?.span;
  }

  movement(id,t) {
    const tr=this.tracks.get(id);
    if(!tr) return null;
    const time=t ?? tr.last;
    const axis=tr.gap?.axis;
    if(t==null && axis?.crossed!=null && time-axis.crossed>=.12) return {toward:axis.next};
    return tr.shifts.find(s=>time>=s.from && time<=s.end);
  }

  sequence(id,until=Infinity){
    return (this.tracks.get(id)?.events||[]).filter(e=>e.at<=until).map(e=>e.name);
  }

  export(){
    return [...this.tracks.values()].map(({id,events,estimates,spans,shifts})=>({id,events,estimates,spans,shifts}));
  }
}
