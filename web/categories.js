// Only aggregate assigned gaze time. Do not infer attention from a nearby ray or from a gap.
export function categoryOf(zone, scene) {
  return (typeof zone.kind==='string' && zone.kind.trim()) ||
    (scene?.board ? '안내물' : zone.art ? '전시·장식' : '미분류');
}

export function groupAttention(scene, totals={}, journeys) {
  const groups=new Map(), byName=new Map();
  let sum=0;
  for(const zone of scene?.zones || []) {
    if(zone.cam || zone.name==='카메라' || /^CAM/i.test(zone.name)) continue;
    const name=categoryOf(zone,scene);
    if(!groups.has(name)) groups.set(name,{
      name, color:zone.color, areas:0, seconds:0, visitors:0, top:null, topSeconds:0
    });
    const group=groups.get(name);
    const value=totals[zone.name];
    const time=Number.isFinite(value) && value>0 ? value : 0;
    sum+=time;
    group.areas++;
    group.seconds+=time;
    if(time>group.topSeconds) { group.topSeconds=time; group.top=zone.name; }
    byName.set(zone.name,group);
  }
  // A person may look at several objects in one category. Count their track once.
  for(const person of journeys?.values() || []) {
    const seen=new Set();
    for(const [name,time] of Object.entries(person.dwell || {})) {
      if(time>0 && byName.has(name)) seen.add(byName.get(name));
    }
    for(const group of seen) group.visitors++;
  }
  const result=[...groups.values()].sort((a,b)=>b.seconds-a.seconds);
  for(const group of result) group.share=sum>0 ? 100*group.seconds/sum : 0;
  return result;
}
