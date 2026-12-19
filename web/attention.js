// Map the original scan texture onto the same physical plane used by the tracker.
// Drawing the mesh's UV triangles also removes perspective from the report view.
function posterImage(scene, canvas) {
  const plane=scene.panel || scene.board;
  const source=scene.panel ? scene.mesh?.texture : scene.board?.img;
  const image=new Image();
  const ctx=canvas.getContext('2d');
  canvas.width=600;
  canvas.height=Math.round(canvas.width*plane.h/plane.w);
  image.onload=()=>{
    if(!canvas.isConnected) return;
    const {width:w,height:h}=canvas;
    if(!scene.panel) { ctx.drawImage(image,0,0,w,h); return; }
    const bytes=s=>Uint8Array.from(atob(s),ch=>ch.charCodeAt(0)).buffer;
    const xyz=new Float32Array(bytes(scene.mesh.xyz)), uv=new Float32Array(bytes(scene.mesh.uv));
    const indices=new Uint16Array(bytes(scene.mesh.faces));
    const pts=Array.from({length:xyz.length/3},(_,i)=>[
      (.5+(xyz[3*i]-plane.x)/plane.w)*w, (.5-(xyz[3*i+1]-plane.y)/plane.h)*h,
      uv[2*i]*image.width, (1-uv[2*i+1])*image.height
    ]);
    for(let k=0;k<indices.length;k+=3){
      const [a,b,c]=[pts[indices[k]],pts[indices[k+1]],pts[indices[k+2]]];
      const u=b[2]-a[2],v=b[3]-a[3],r=c[2]-a[2],s=c[3]-a[3];
      const det=u*s-v*r;
      if(Math.abs(det)<1e-6) continue;
      const weights=i=>[((b[i]-a[i])*s-(c[i]-a[i])*v)/det,((c[i]-a[i])*u-(b[i]-a[i])*r)/det];
      const [xx,xy]=weights(0),[yx,yy]=weights(1);
      ctx.save();
      ctx.beginPath();
      // A subpixel overlap prevents antialias seams between adjacent triangles.
      const mx=(a[0]+b[0]+c[0])/3,my=(a[1]+b[1]+c[1])/3;
      for(const p of [a,b,c]) ctx.lineTo(p[0]+.09*(p[0]-mx),p[1]+.09*(p[1]-my));
      ctx.closePath();
      ctx.clip();
      ctx.setTransform(xx,yx,xy,yy,a[0]-xx*a[2]-xy*a[3],a[1]-yx*a[2]-yy*a[3]);
      const x=Math.min(a[2],b[2],c[2])-6, y=Math.min(a[3],b[3],c[3])-6;
      const sw=Math.max(a[2],b[2],c[2])-x+6, sh=Math.max(a[3],b[3],c[3])-y+6;
      ctx.drawImage(image,x,y,sw,sh,x,y,sw,sh);
      ctx.restore();
    }
  };
  image.src=source;
}

export function locations(plane,hits) {
  return hits.slice(-450).map(({p})=>[.5+(p[0]-plane.x)/plane.w,.5-(p[1]-plane.y)/plane.h])
    .filter(([x,y])=>x>=0 && x<=1 && y>=0 && y<=1);
}

function density(canvas,points,mode){
  const ctx=canvas.getContext('2d'), w=canvas.width,h=canvas.height;
  ctx.clearRect(0,0,w,h);
  if(mode==='image' || !points.length) return;
  const radius=Math.min(w,h)*.085;
  for(const [u,v] of points){
    const x=u*w,y=v*h;
    if(mode==='spots'){
      ctx.fillStyle='#eb4516ce';ctx.strokeStyle='white';ctx.lineWidth=2;
      ctx.beginPath();ctx.arc(x,y,5,0,2*Math.PI);ctx.fill();ctx.stroke();
      continue;
    }
    const ink=ctx.createRadialGradient(x,y,0,x,y,radius);
    ink.addColorStop(0,'rgba(0,0,0,.12)');
    ink.addColorStop(1,'rgba(0,0,0,0)');
    ctx.fillStyle=ink;
    ctx.fillRect(x-radius,y-radius,2*radius,2*radius);
  }
  if(mode!=='density') return;
  const raster=ctx.getImageData(0,0,w,h), pixels=raster.data;
  let peak=1;
  for(let i=3;i<pixels.length;i+=4) peak=Math.max(peak,pixels[i]);
  for(let i=0;i<pixels.length;i+=4){
    const k=pixels[i+3]/peak;
    if(!k) continue;
    pixels[i]=255; pixels[i+1]=235-194*k; pixels[i+2]=45-28*k;
    pixels[i+3]=235*Math.sqrt(k);
  }
  ctx.putImageData(raster,0,0);
}

export function durations(areas,totals){
  const values=areas.map(z=>Math.max(0,Number(totals?.[z.name])||0));
  const total=values.reduce((a,b)=>a+b,0);
  return {values,total,shares:values.map(n=>total?n/total:0)};
}

const $=selector=>document.querySelector(selector);
let previous, signature, mode='density', current;
export function attentionReport(scene,areas,st,journeys){
  const plane=scene?.panel || scene?.board;
  const panel=$('#attentionReport');
  panel.hidden=!plane || (scene.panel && !scene.mesh?.texture);
  if(panel.hidden) return;
  if(previous!==scene){
    previous=scene;
    signature=null;
    const paper=document.createElement('canvas');
    $('#heatPaper').replaceChildren(paper,$('#heatDots'));
    posterImage(scene,paper);
    $('#heatDots').width=paper.width;
    $('#heatDots').height=paper.height;
    $('#heatOptions').onclick=e=>{
      const selected=e.target.closest('[data-layer]');
      if(!selected) return;
      mode=selected.dataset.layer;
      for(const item of $('#heatOptions').children) item.setAttribute('aria-pressed',String(selected===item));
      density($('#heatDots'),current,mode);
    };
  }
  const hits=st.heatmap || [];
  const last=hits.at(-1);
  const key=[hits.length,last?.t,last?.p,mode].join('/');
  if(key!==signature){
    signature=key;
    current=locations(plane,hits);
    density($('#heatDots'),current,mode);
    $('#heatCount').textContent=current.length?'최근 응시 위치 '+current.length+'건':'영역에 시선이 닿으면 표시됩니다.';
  }
  const summary=durations(areas,st.totals);
  const ranked=areas.map((z,i)=>({z,i})).sort((a,b)=>summary.values[b.i]-summary.values[a.i]);
  const rows=ranked.map(({z,i})=>{
    const row=document.createElement('div');
    const name=document.createElement('b'), seconds=document.createElement('strong'), share=document.createElement('span');
    const track=document.createElement('div'), fill=document.createElement('i');
    name.textContent=z.name;
    seconds.textContent=summary.values[i].toFixed(1)+'초';
    share.textContent=(summary.shares[i]*100).toFixed(1)+'%';
    fill.style.width=summary.shares[i]*100+'%';
    fill.style.backgroundColor=z.color;
    track.append(fill);
    row.append(name,seconds,share,track);
    return row;
  });
  $('#timeShares').replaceChildren(...rows);
  const people=[];
  for(const p of [...journeys.values()].reverse()){
    const result=durations(areas,p.dwell);
    if(!result.total) continue;
    const row=document.createElement('div'), strip=document.createElement('div');
    const name=document.createElement('span'), sum=document.createElement('b');
    name.textContent='#'+p.id;
    sum.textContent=result.total.toFixed(1)+'초';
    const names=[];
    areas.forEach((z,i)=>{
      if(!result.values[i]) return;
      const bar=document.createElement('i');
      bar.style.width=result.shares[i]*100+'%';
      bar.style.backgroundColor=z.color;
      bar.title=z.name+' '+result.values[i].toFixed(1)+'초';
      names.push(bar.title);
      strip.append(bar);
    });
    strip.setAttribute('role','img');
    strip.setAttribute('aria-label',names.join(', '));
    row.append(name,strip,sum);
    people.push(row);
    if(people.length===5) break;
  }
  $('#timePeople').replaceChildren(...people);
  if(!people.length) $('#timePeople').textContent='응시 기록이 있는 관람객을 기다리고 있어요.';
}
