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
        tr={id:p.id,events:[],estimates:[]};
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
          tr.gap={name:tr.run.name,from:t,origin:tr.run.position,maxError:0};
        tr.run=null;
        const g=tr.gap;
        if(!g || g.to!=null || t-g.from>MAX_GAP ||
            !outsideEdge(this.board,this.zones,g.name,p) ||
            Math.hypot(...p.pos_cm.map((x,i)=>x-g.origin[i]))>MAX_TRAVEL){
          tr.gap=null;
        }else g.maxError=Math.max(g.maxError,p.ang_err);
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
      run.position=p.pos_cm;
      run.samples++;
      if(run.stable || run.samples<3 || t-run.start+Math.min(step,.1)<HOLD-1e-6) continue;
      run.stable=true;
      if(tr.events.at(-1)?.name!==name) tr.events.push({name,at:t});
      if(tr.gap){
        const {from,to,maxError}=tr.gap;
        tr.estimates.push({name,from,to,maxError,confirmedAt:t});
        tr.gap=null;
      }
    }
    for(const id of this.present) if(!seen.has(id)) interrupt(this.tracks.get(id));
    this.present=seen;
  }

  sequence(id,until=Infinity){
    return (this.tracks.get(id)?.events||[]).filter(e=>e.at<=until).map(e=>e.name);
  }

  export(){
    return [...this.tracks.values()].map(({id,events,estimates})=>({id,events,estimates}));
  }
}
