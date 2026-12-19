// Rebuild only the display lattice, never the measured depth or gaze surfaces.
// A saved scan stores the regular pixel grid minus rejected triangles.
function lattice(axis) {
  const values = [...new Set(axis)].sort((a,b) => a-b);
  if (values.length < 2) return null;
  let step = Infinity;
  for (let i=1; i<values.length; i++) step = Math.min(step, values[i]-values[i-1]);
  const count = Math.round(1/step);
  if (count<2 || count>256) return null;
  const span=values.at(-1)-values[0];
  step=span/Math.round(span/step);
  const start = values[0] - Math.floor(values[0]/step+.001)*step;
  const size = Math.ceil((1-start)/step - .001);
  const index = v => Math.round((v-start)/step);
  if (size<2 || size>192 || values.some(v => Math.abs((v-start)/step-index(v))>.002)) return null;
  return {size, start, step, index};
}

// Interpolate offsets from the fitted image plane, so missing edge pixels
// continue away from the subject instead of collapsing onto the last good row.
function fill(values, known, w, h) {
  if (w*h===1 || !known.includes(0)) return;
  const cols=Math.ceil(w/2), rows=Math.ceil(h/2);
  const coarse=new Float32Array(cols*rows*3), counts=new Uint8Array(cols*rows);
  for(let i=0;i<known.length;i++) {
    if(!known[i]) continue;
    const k=(Math.floor(i/w)>>1)*cols+((i%w)>>1);
    counts[k]++;
    for(let c=0;c<3;c++) coarse[k*3+c]+=values[i*3+c];
  }
  for(let k=0;k<counts.length;k++) if(counts[k]) {
    for(let c=0;c<3;c++) coarse[k*3+c]/=counts[k];
  }
  fill(coarse,counts,cols,rows);
  for(let i=0;i<known.length;i++) if(!known[i]) {
    const k=(Math.floor(i/w)>>1)*cols+((i%w)>>1);
    for(let c=0;c<3;c++) values[i*3+c]=coarse[k*3+c];
  }
  for(let pass=0;pass<10;pass++) {
    for(let i=0;i<known.length;i++) if(!known[i]) {
      const x=i%w, y=Math.floor(i/w), n=(x>0)+(x<w-1)+(y>0)+(y<h-1);
      for(let j=i*3;j<i*3+3;j++) {
        values[j]=((x>0?values[j-3]:0)+(x<w-1?values[j+3]:0)+
                   (y>0?values[j-w*3]:0)+(y<h-1?values[j+w*3]:0))/n;
      }
    }
  }
}

export function photoGrid(xyz, uv) {
  const n=xyz.length/3;
  if(n<4 || uv.length!==2*n) return null;
  const us=uv.filter((_,i)=>i%2===0), vs=uv.filter((_,i)=>i%2===1).map(v=>1-v);
  const col=lattice(us), row=lattice(vs);
  if(!col || !row) return null;
  const w=col.size, h=row.size;
  const known=new Uint8Array(w*h), coords=new Float32Array(w*h*2);
  const out=new Float32Array(w*h*3), indices=new Uint32Array(n);
  const u0=us.reduce((a,b)=>a+b,0)/n, v0=vs.reduce((a,b)=>a+b,0)/n;
  let uu=0, vv=0, cross=0;
  for(let i=0;i<n;i++) {
    const x=col.index(us[i]), y=row.index(vs[i]), k=y*w+x;
    if(x<0 || x>=w || y<0 || y>=h || known[k]) return null;
    indices[i]=k;
    known[k]=1;
    const u=us[i]-u0, v=vs[i]-v0;
    uu+=u*u; vv+=v*v; cross+=u*v;
  }
  const det=uu*vv-cross*cross;
  if(det<1e-8) return null;
  const du=[], dv=[];
  for(let c=0;c<3;c++) {
    let ux=0, vx=0;
    for(let i=0;i<n;i++) {
      ux+=(us[i]-u0)*xyz[i*3+c];
      vx+=(vs[i]-v0)*xyz[i*3+c];
    }
    du[c]=(ux*vv-vx*cross)/det;
    dv[c]=(vx*uu-ux*cross)/det;
    for(let i=0;i<n;i++) out[indices[i]*3+c]=xyz[i*3+c]-du[c]*us[i]-dv[c]*vs[i];
  }
  fill(out,known,w,h);
  const faces=new Uint16Array((w-1)*(h-1)*6);
  let j=0;
  for(let k=0;k<w*h;k++) {
    const x=k%w, y=Math.floor(k/w);
    const u=x===0?0:x===w-1?1:col.start+x*col.step;
    const v=y===0?0:y===h-1?1:row.start+y*row.step;
    coords[2*k]=u; coords[2*k+1]=1-v;
    for(let c=0;c<3;c++) out[k*3+c]+=du[c]*u+dv[c]*v;
    if(x<w-1 && y<h-1) {
      faces[j++]=k; faces[j++]=k+w; faces[j++]=k+1;
      faces[j++]=k+1; faces[j++]=k+w; faces[j++]=k+w+1;
    }
  }
  for(let i=0;i<n;i++) for(let c=0;c<3;c++) out[indices[i]*3+c]=xyz[i*3+c];
  return {xyz:out, uv:coords, faces};
}
