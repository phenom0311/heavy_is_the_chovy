import * as T from 'three';
import { photoGrid } from './photo-grid.js';

// 갤러리 기본 배치에만 쓰는 인쇄용 포스터. 스캔한 장면은 실제 사진을 쓴다.
export function artwork(z, index) {
  const cv = document.createElement('canvas');
  cv.width = 640; cv.height = 906;
  const c = cv.getContext('2d');
  const tau = 2 * Math.PI;
  c.fillStyle = ['#073631', '#f57037', '#142f77', '#ddeb67'][index];
  c.fillRect(0, 0, 640, 906);
  const ink = ['#a5ffdf', '#30190b', '#cddffd', '#18251a'][index];
  c.strokeStyle = c.fillStyle = ink;
  c.save();
  c.translate(320, 480);
  if (index === 0) {
    for (let i=0; i<105; i++) {
      c.beginPath();
      for (let x=-330; x<=330; x+=3) {
        const a = x*.008 + i*.029;
        c.lineTo(x, (i-52)*4.4 + Math.sin(a)*125 + Math.cos(x*.011-i*.025)*65);
      }
      c.lineWidth = 1.9; c.stroke();
    }
  } else if (index === 1) {
    c.rotate(-.55);
    for (let i=0; i<40; i++) {
      c.beginPath(); c.ellipse(0, -115 + i*6, 296-i*2, 86+i*.9, i*.014, 0, tau);
      c.lineWidth = 3; c.stroke();
    }
    c.fillStyle='#ffdbab'; c.beginPath(); c.arc(90,-54,77,0,tau); c.fill();
  } else if (index === 2) {
    for (let i=0; i<85; i++) {
      c.beginPath();
      for (let j=-350; j<355; j+=4) {
        const d = Math.hypot(j*.013, (i-38)*.05);
        c.lineTo(j, i*7-235+Math.sin(d*2.6+i*.026)*54-107*Math.exp(-d*d*.43)-j*.15);
      }
      c.lineTo(360,450); c.lineTo(-360,450); c.fillStyle='#142f77'; c.fill();
      c.lineWidth=2.6; c.stroke();
    }
  } else {
    for (let j=-33;j<=33;j++) for (let i=-33;i<=33;i++) {
      const r=Math.hypot(i,j);
      if(r>32) continue;
      const d=Math.sqrt(1024-r*r);
      c.beginPath(); c.arc(i*9.2,j*9.2,1+(Math.sin(.38*d+i*.13+j*.14)+1)*1.95,0,tau); c.fill();
    }
  }
  c.restore();
  c.font='bold 100px Arial'; c.fillText(z.art, 32, 117);
  c.font='bold 22px monospace'; c.fillText('EYE VIEW    /    0'+(index+1), 38, 861);
  c.fillText('2026',540,861);
  // 축소 이미지에서 촘촘한 선이 깨지지 않도록 미리 보간해 둔다.
  const thumb=document.createElement('canvas');
  thumb.width=50; thumb.height=70;
  const small=thumb.getContext('2d');
  small.imageSmoothingQuality='high';
  small.drawImage(cv,0,0,thumb.width,thumb.height);
  z.thumbnail=thumb.toDataURL('image/png');
  return cv.toDataURL('image/png');
}

export function surface(mesh) {
  const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0)).buffer;
  const geo = new T.BufferGeometry();
  const xyz=new Float32Array(bytes(mesh.xyz)), uv=new Float32Array(bytes(mesh.uv));
  const grid=photoGrid(xyz,uv);
  geo.setAttribute('position', new T.BufferAttribute(grid?.xyz ?? xyz, 3));
  geo.setAttribute('uv', new T.BufferAttribute(grid?.uv ?? uv, 2));
  geo.setIndex(new T.BufferAttribute(grid?.faces ?? new Uint16Array(bytes(mesh.faces)), 1));
  const map = new T.TextureLoader().load(mesh.texture);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 4;
  return new T.Mesh(geo, new T.MeshBasicMaterial({map, side:T.DoubleSide, polygonOffset:true, polygonOffsetFactor:1, polygonOffsetUnits:1}));
}

const vertex = `
  varying vec2 vUv;
  varying vec3 vPos;
  void main(){
    vUv=uv; vPos=position;
    gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
  }`;

export function floorPlane(y) {
  const mat = new T.ShaderMaterial({
    vertexShader: vertex, transparent:true, depthWrite:false,
    fragmentShader:`
    varying vec3 vPos;
    void main(){
      vec2 p=vPos.xy/32.;
      vec2 grid=abs(fract(p-.5)-.5)/max(fwidth(p),vec2(.001));
      float line=1.-min(min(grid.x,grid.y),1.);
      float crossMark=1.-smoothstep(.4,1.5,length(grid));
      float vignette=1.-smoothstep(3.,10.,length(p*vec2(.8,1.)));
      gl_FragColor=vec4(vec3(.23,.22,.20),vignette*(.012+.12*line+.24*crossMark));
    }`
  });
  const floor = new T.Mesh(new T.PlaneGeometry(1250,1100),mat);
  floor.rotation.x=-Math.PI/2; floor.position.set(0,y,105);
  return floor;
}

export function beam() {
  const geo = new T.ConeGeometry(1,1,40,1,true);
  geo.translate(0,-.5,0);
  const mat = new T.ShaderMaterial({
    uniforms: {t:{value:0}, tint:{value:new T.Color()}, strength:{value:1}},
    transparent:true, depthWrite:false, side:T.DoubleSide, blending:T.NormalBlending,
    vertexShader:vertex,
    fragmentShader:`
      varying vec2 vUv;
      uniform vec3 tint;
      uniform float t,strength;
      void main(){
        float u=1.-vUv.y;
        float wave=pow(.5+.5*cos(6.283185*(u*2.-t*.86)),14.);
        float shaft=pow(.5+.5*cos(6.283185*vUv.x*12.),16.);
        float a=(.065+.14*shaft+.10*wave+.18*pow(u,7.))*strength;
        gl_FragColor=vec4(sqrt(tint),a);
      }`
  });
  return new T.Mesh(geo,mat);
}
