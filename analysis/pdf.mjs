import {visitorText} from './narrative.mjs';
// Image-only A4 PDF. Rasterize text locally so installed Korean fonts work
// without embedding fonts or sending data to a printing service.
export function pack(pages) {
  const chunks = [], offsets = [0];
  let length = 0;
  function add(value) {
    const bytes = typeof value==='string' ? new TextEncoder().encode(value) : value;
    length += bytes.length;
    chunks.push(bytes);
  }
  function object(id, body, stream) {
    offsets[id] = length;
    add(id+' 0 obj\n<< '+body);
    if (stream) {
      add(' /Length '+stream.length+' >>\nstream\n');
      add(stream);
      add('\nendstream');
    } else add(' >>');
    add('\nendobj\n');
  }
  add('%PDF-1.4\n');
  object(1,'/Type /Catalog /Pages 2 0 R');
  object(2,'/Type /Pages /Count '+pages.length+' /Kids ['+pages.map((_,i)=>(3+i*3)+' 0 R').join(' ')+']');
  pages.forEach((bytes,i)=>{
    const id = 3+i*3;
    object(id,'/Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /XObject << /Im '+
      (id+1)+' 0 R >> >> /Contents '+(id+2)+' 0 R');
    object(id+1,'/Type /XObject /Subtype /Image /Width 1190 /Height 1684 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode',bytes);
    object(id+2,'',new TextEncoder().encode('q 595 0 0 842 0 0 cm /Im Do Q'));
  });
  const start = length;
  add('xref\n0 '+offsets.length+'\n0000000000 65535 f \n');
  for (const n of offsets.slice(1)) add(String(n).padStart(10,'0')+' 00000 n \n');
  add('trailer\n<< /Root 1 0 R /Size '+offsets.length+' >>\nstartxref\n'+start+'\n%%EOF\n');
  return new Blob(chunks,{type:'application/pdf'});
}

export function pdf(s) {
  const canvas = document.createElement('canvas');
  canvas.width=1190;
  canvas.height=1684;
  const g=canvas.getContext('2d'), pages=[];
  let y;
  function save() {
    const raw=atob(canvas.toDataURL('image/jpeg',.94).split(',')[1]);
    pages.push(Uint8Array.from(raw,c=>c.charCodeAt(0)));
  }
  function page() {
    g.fillStyle='white';
    g.fillRect(0,0,1190,1684);
    g.fillStyle='#16305b';
    g.font='bold 36px sans-serif';
    g.fillText('AIView   /   전시 관람 분석',80,105);
    g.font='21px sans-serif';
    g.fillText(s.id+'   ·   '+s.ended+'   /   '+(pages.length+1),80,151);
    g.fillText(s.source+'   ·   '+s.report.mode,80,191);
    y=230;
  }
  page();
  const sections=[...s.report.sections];
  for (const p of s.profiles||[]) sections.push(['방문객 상세 · '+p.id,visitorText(p)]);
  for (const [title,body] of sections) {
    g.font='24px sans-serif';
    const rows=body.split('\n').reduce((n,line)=>n+Math.max(1,Math.ceil(g.measureText(line).width/1020)),0);
    if (y>1450 || (rows<=32 && y+45+38*rows>1578)) {save();page();}
    g.fillStyle='#1557ae';
    g.font='bold 28px sans-serif';
    g.fillText(title,80,y+=45);
    for (const paragraph of body.split('\n')) {
      let line='';
      function flush() {
        if (y>1540) {save();page();}
        g.fillStyle='#162944';
        g.font='24px sans-serif';
        g.fillText(line,80,y+=38);
        line='';
      }
      g.font='24px sans-serif';
      for (const c of paragraph) {
        if (g.measureText(line+c).width>1020) flush();
        line+=c;
      }
      flush();
    }
    y+=12;
  }
  save();
  return pack(pages);
}
