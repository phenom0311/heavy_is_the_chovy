// 카메라 대기 중 레이아웃을 설명하는 예시. 서버에는 전송하지 않는다.
export function preview(zones) {
  const people = [], totals = {}, unique_counts = {}, fixations = {}, heatmap = [];
  const moves = new Map();
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const first = performance.now();
  let prev = 0;
  return function tick(now) {
    const t = reduced ? 0 : (now-first)/1000;
    const dt = Math.min(.2,t-prev);
    prev = t;
    if (!zones.length) return;
    for (let i=0;i<3;i++) {
      const a = i*2.094;
      const duration = [5.8,4.4,6.3][i];
      const phase = t/duration + [.55,.35,.17][i];
      const target = zones[([0,2,3][i] + Math.floor(phase)*(i===1 ? 3 : 1)) % zones.length];
      const p = people[i] ||= {id:i+1,visible:true,seq:[],dwell:{},gaze_state:'FIXATION'};
      const loc = [(i-1)*87+Math.sin(t*.47+a)*19,11+Math.cos(a)*9, [140,192,145][i]+Math.sin(t*.45+a)*13];
      const yaw=(target.yaw||0)*Math.PI/180;
      const shift=Math.sin(t*.92+a)*target.w*.23;
      const point = [target.x+shift*Math.cos(yaw),target.y+target.h*.23*Math.cos(t*.76+a),target.d-shift*Math.sin(yaw)];
      p.pos_cm=loc;
      p.hit_cm=point;
      const diff=point.map((v,k)=>v-loc[k]);
      p.ray=diff.map(v=>v/Math.hypot(...diff));
      const n=target.name;
      if(p.looking_at!==n) {
        if (p.looking_at) {
          const key=JSON.stringify([p.looking_at,n]);
          const move=moves.get(key)||{from:p.looking_at,to:n,n:0};
          move.n++; moves.set(key,move);
        }
        p.looking_at=n;
        p.seq=[...p.seq,n].slice(-12);
        p.cur_sec=0;
        fixations[n]=(fixations[n]||0)+1;
        if(!(n in p.dwell)) unique_counts[n]=(unique_counts[n]||0)+1;
      }
      p.cur_sec+=dt;
      totals[n]=(totals[n]||0)+dt;
      p.dwell[n]=(p.dwell[n]||0)+dt;
      if(!p.lastHeat || t-p.lastHeat>.33) {
        p.lastHeat=t;
        heatmap.push({p:point,z:n});
      }
    }
    if(heatmap.length>150) heatmap.splice(0,heatmap.length-150);
    return {people, heatmap, totals, unique_counts,fixations,active_count:3,total_visitors:3,
      transitions:[...moves.values()].sort((a,b)=>b.n-a.n),alerts:[]};
  };
}
