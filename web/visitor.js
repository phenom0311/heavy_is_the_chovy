import * as T from 'three';

// 눈을 원점으로 삼는다. 몸과 의상은 관람객의 외모를 추정하지 않는 전시용 캐릭터다.
const outfits = [
  { coat:0x548588, knit:0x31555c, pants:0x273443, hair:0x29232a, skin:0xe4ad8a },
  { coat:0xe9e2d3, knit:0xb7ad9d, pants:0x395374, hair:0x3b2520, skin:0xcd8d6d },
  { coat:0xcd764c, knit:0x804739, pants:0x43414d, hair:0x281e25, skin:0xe9ae89 },
  { coat:0x5679a8, knit:0x283e64, pants:0x908677, hair:0x392620, skin:0xb57755 }
];
const clamp = T.MathUtils.clamp;
const tau = Math.PI * 2;

// 한 관절에 매달리는 모든 부품을 같은 버퍼에 쓴다. 한 줄은 [높이, 가로반경, 깊이반경, x, z]다.
function sculpt(material, build) {
  const vertices=[], colors=[], indices=[];
  function loft(color, rows, {n=24, power=1, shape, fold=0, smooth=2}={}) {
    const dye = new T.Color(color);
    const base = vertices.length / 3;
    const count = (rows.length-1)*smooth;
    for (let i=0;i<=count;i++) {
      const k = Math.min(rows.length-2, Math.floor(i/smooth));
      const t = i/smooth-k;
      const [y,rx,rz,x,z] = [0,1,2,3,4].map(j=>{
        const v = d => rows[clamp(k+d,0,rows.length-1)][j] || 0;
        const a=v(-1), b=v(0), c=v(1), d=v(2);
        return b+.5*t*(c-a+t*(2*a-5*b+4*c-d+t*(3*(b-c)+d-a)));
      });
      const curve = f => Math.sign(f)*Math.pow(Math.abs(f),power);
      for (let j=0;j<n;j++) {
        const u=j*tau/n, sn=Math.sin(u), cs=Math.cos(u);
        const wrinkle = fold*(.6*Math.sin(5*u+y*.086)+.28*Math.sin(u*9-y*.16)+.16*Math.sin(2*u+y*.57));
        const v = {x:x+curve(sn)*Math.max(.005,rx+wrinkle),y,z:z+curve(cs)*Math.max(.005,rz+wrinkle),ao:1};
        shape?.(v,sn,cs,u,i/count);
        vertices.push(v.x,v.y,v.z);
        colors.push(dye.r*v.ao,dye.g*v.ao,dye.b*v.ao);
        if(i===0) continue;
        const a=base+(i-1)*n+j, b=base+(i-1)*n+(j+1)%n;
        indices.push(a,b,a+n,b,b+n,a+n);
      }
    }
    const end=base+count*n;
    for(let j=1;j<n-1;j++) indices.push(base,base+j+1,base+j,end,end+j,end+j+1);
  }
  function oval(color,x,y,z,rx,ry,rz,shape,n=16) {
    const rings=[];
    for(let i=0;i<=10;i++){
      const a=(i/10-.5)*Math.PI;
      rings.push([y+ry*Math.sin(a),rx*Math.cos(a),rz*Math.cos(a),x,z]);
    }
    loft(color,rings,{n,shape,smooth:1});
  }
  build(loft,oval);
  const geometry=new T.BufferGeometry();
  geometry.setAttribute('position',new T.Float32BufferAttribute(vertices,3));
  geometry.setAttribute('color',new T.Float32BufferAttribute(colors,3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return new T.Mesh(geometry,material);
}

function studio() {
  return new T.ShaderMaterial({
    vertexColors:true,
    uniforms:{tint:{value:new T.Color(0x9bc7d7)}, light:{value:.3}},
    vertexShader:`
      varying vec3 pigment, norm, eye;
      void main(){
        vec4 p=modelViewMatrix*vec4(position,1.);
        norm=normalMatrix*normal;
        pigment=color;
        eye=-p.xyz;
        gl_Position=projectionMatrix*p;
      }`,
    fragmentShader:`
      uniform vec3 tint;
      uniform float light;
      varying vec3 pigment,norm,eye;
      void main(){
        vec3 n=normalize(norm), v=normalize(eye);
        vec3 key=normalize(vec3(-.62,.86,.45));
        float l=max(dot(n,key),0.);
        float edge=pow(1.-max(0.,dot(n,v)),3.);
        float sheen=pow(max(0.,dot(normalize(key+v),n)),22.);
        float back=max(0.,dot(n,normalize(vec3(.82,.65,-.55))));
        vec3 c=pigment*(vec3(.21,.26,.34)+(.18+.14*n.y)+l*vec3(.84,.82,.77));
        c+=vec3(.042,.046,.05)*sheen;
        c+=vec3(.17,.22,.28)*(edge*.55+pow(back,3.));
        c+=tint*light*(.015+edge*.46+.23*pow(back,4.));
        gl_FragColor=vec4(c,1.);
        #include <colorspace_fragment>
      }`
  });
}

function head(mat, cloth, cut) {
  const {skin,hair}=cloth;
  return sculpt(mat,(loft,oval)=>{
    // 턱, 광대, 관자놀이, 두개골. 정면은 -Z.
    loft(skin,[[-11,.9,1,0,-5],[-10,4,4.4,0,-3.5],[-7.4,6.2,6.1,0,-2.2],
      [-3,7.5,8.4,0,-.3],[.2,7.8,9.1,0,.7],[4,8.1,9.8,0,1],[8,6.6,8.2,0,1],[10.6,.4,.4,0,1]],
      {power:.88,n:28,shape(v,s,c){v.ao=1-.28*Math.max(0,c)-.32*Math.max(0,-v.y/11);}});
    for(const s of [-1,1]) {
      oval(skin,s*7.65,-1.5,.2,1.25,2.15,1.28);
      oval(0xab6d57,s*8.6,-1.45,.1,.35,1.03,.7);
      oval(0x2c2528,s*3.06,-.2,-8.02,.57,.82,.38);
      oval(hair,s*3.15,1.39,-8.11,1.68,.28,.31,(v)=>{v.z+=.27*(s*v.x-3.1);});
    }
    loft(skin,[[-4.1,.6,.75,0,-8.4],[-3.45,1.28,1.58,0,-8.8],[-2.65,1.02,1.62,0,-8.72],[.45,.52,.44,0,-8.2]],{n:12});
    oval(0x92594b,0,-6.35,-8.38,1.6,.14,.25,v=>{v.y+=.07*v.x*v.x;});
    // 3가지 머리 윤곽. 앞머리 선과 뒤통수 볼륨을 각도에 따라 다르게 만든다.
    const bob=cut===1;
    const cap=Array.from({length:18},(_,i)=>[i,1,1]);
    loft(hair,cap,{n:48,smooth:1,shape(v,s,c,u,t){
      const fringe=Math.max(0,-c);
      const curl=Math.sin(13*u+1.5*t)*.48+.19*Math.cos(22*u+1.8*t);
      const base=-.8+.44*s*s+1.08*fringe**2+(cut===0 ? .15*s*fringe : 0)+.045*curl;
      const a=base+(Math.PI/2-base)*t;
      const r=Math.cos(a)*(1+.022*curl);
      v.x=9.52*r*s;
      v.y=1.6+11.55*Math.sin(a);
      v.z=1.45+11.8*r*c;
      if(cut===0){v.x-=1.5*t;v.y+=fringe*1.05*r;}
      v.ao=.53+.44*t+.19*curl;
    }});
    if (bob) {
      loft(hair,[[-15,8.25,6.8,0,4.3],[-12,9.5,8.6,0,4],[-4,9.6,9.4,0,3],[2,9.34,9.2,0,2.7],[8,7.3,8,0,2.4],[12.5,1.8,3,0,1]],
        {n:40,shape(v,s,c,u,t){
          v.y+=Math.pow(Math.max(0,-c),.62)*19*(1-t)**1.35;
          v.y+=Math.sin(7*u)*.82*(1-t);
          v.x+=.32*Math.sin(u*13+t);
          v.ao=.58+.32*t+.11*Math.cos(14*u+t);
        }});
    } else if(cut===2) {
      oval(hair,0,8.4,10,4.2,3.2,3.2);
      oval(hair,.2,11.4,10.4,6.4,5.8,6.3,(v,s,c,u,t)=>{
        v.x+=.36*Math.cos(u*7+t*4);v.ao=.88+.1*Math.sin(8*u+3*t);
      },28);
      oval(0xb1784f,0,7.8,10,4.8,.69,4.2);
    } else {
      for(let i=-2;i<=2;i++){
        oval(hair,2.6*i,6.4-.55*i*i,-5.6+.55*i*i,3.95,4.35,4.45,(v,s,c,u,t)=>{
          v.x-=t*1.25;v.y+=.35*Math.sin(4*u)*Math.sin(Math.PI*t);
        });
      }
    }
  });
}

function jacket(mat,cloth,style) {
  const {coat,knit,skin}=cloth;
  return sculpt(mat,(loft,oval)=>{
    loft(skin,[[-24,7.3,6.7,0,2],[-17,5.9,5.2,0,2],[-10,5.25,5.3,0,2],[-5,6.3,6,0,1]],
      {shape(v,s,c,u,t){v.ao=.58+.25*t;}});
    const hem=style===2?-62:-69;
    loft(coat,[[hem+1.2,18.33,12,0,3],[hem+3.8,20.2,13.1,0,3],[hem+6,20.5,13,0,3],
      [hem+9,18.9,11.4,0,3.2],[-47,18.1,11.5,0,3.2],[-40,19.2,12.45,0,3],
      [-34,20.2,12.55,0,3.4],[-28,20.9,11.9,0,3.5],[-24,21.5,10.4,0,3.4],
      [-21.5,18.3,9.65,0,3.2],[-18,12.2,8.4,0,2.9],[-16,7.1,7,0,2]],
      {power:.86,n:40,fold:.55,shape(v,s,c,u,t){
        const crease=Math.sin(v.y*.9+4*s);
        v.z+=c*.55*crease*Math.exp(-(((t-.22)*7)**2));
        v.y+=.7*s*Math.cos(v.y*.14)*Math.sin(t*Math.PI);
        v.ao=1-.26*s**6-.26*Math.exp(-(((t-.79)*7)**2))*Math.max(c,0);
      }});
    loft(knit,[[hem-2,18.7,12.55,0,3],[hem+.2,19,12.9,0,3],[hem+2.2,19.4,13,0,3]],
      {power:.84,fold:.12});
    loft(cloth.pants,[[-79.3,4,5.4,0,3],[-76,11.9,9.3,0,3.1],[-71.5,14.9,9.7,0,3.25],[-65,15,9.5,0,3.3],[-60,14.1,8.4,0,3.3]],
      {power:.79,shape(v,s,c,u,t){v.ao=.68+.25*Math.sin(t*Math.PI);}});
    // 옷깃과 등으로 접혀 내려오는 후드
    if(style===1) {
      loft(coat,[[-43,2.7,1.8,0,13.6],[-40,7,3.2,0,14.6],[-34,11.6,4.82,0,14.3],
        [-24,14.4,6.2,0,12.4],[-20,13.7,6,0,10.5],[-18,9.9,4,0,9.5]],{
        fold:.45,n:32,shape(v,s,c,u,t){v.y+=4*s*s;v.z-=s*s*3.4;v.ao=.64+t*.4;}});
      loft(coat,[[-28,14,11.4,0,3.1],[-24,15.1,12,0,3],[-19,12.4,10.8,0,3],[-17,9,9,0,3],[-18,6.6,7,0,2.5]],
        {fold:.32,shape(v,s,c){v.y+=2*c;v.ao=.88;}});
      for (const s of [-1,1]) loft(0xf8f6ed,[[-40,.34,.36,s*3,-9.7],[-30,.38,.37,s*4,-9.5],[-23,.38,.42,s*4,-7.8]],{n:8});
    } else {
      loft(knit,[[-23,11.2,9.65,0,2.4],[-20,10.1,9.4,0,2.2],[-13,9,8.8,0,2],[-12.58,8.45,8.3,0,2],[-13.6,6.2,6.2,0,2]],
        {shape(v,s,c){v.y+=1.95*c;}});
      loft(knit,[[hem,.42,.55,0,-9.8],[hem+5,.5,.52,0,-10.44],[-48,.55,.48,0,-8.91],[-38,.54,.6,0,-9.8],[-29,.55,.55,0,-9.3],[-19,.53,.52,0,-7.3]],{n:8});

    }
    if(style===0) {
      // 뒤판의 배색 요크
      loft(knit,[[-34,19.7,12.73,0,3.5],[-33,20.4,12.85,0,3.45],[-29,21.17,12.7,0,3.5],
        [-24,21.43,10.92,0,3.4],[-21,17.9,9.91,0,3.2],[-17.2,10.5,8.7,0,2.9]],
        {n:40,power:.83,shape(v,s,c,u,t){
          v.y+=1.6*s*s*(1-t);
          v.z+=.78*Math.max(0,c);v.ao=.91+.06*Math.sin(6*u+t*4);
        }});
      loft(0xc4dfd8,[[-34.35,19.7,12.92,0,3.88],[-33.82,19.8,13.04,0,3.88]],
        {power:.85,n:36,shape(v,s,c){v.y+=1.64*s*s;v.z+=c*.62;}});
    }
    if(style===2) {
      // 몸 곡면에 맞춘 크로스백과 웨빙 스트랩
      loft(0x37303a,[[-60,1.68,.67,-14,10],[-51,1.86,.7,-7,14.5],[-40,1.92,.75,1,15.65],[-29,1.86,.78,9,14.65],[-22,1.87,.7,13,10],[-21,1.64,.65,13.5,5]],{power:.54});
      loft(0x302f38,[[-65,7.5,3.6,-11.7,14],[-62,9.5,4.8,-11.7,14],[-51,9.8,4.5,-11.7,14],[-49,8.1,3,-11.7,14]],
        {power:.55,shape(v){v.y+=(v.x+11)*.28;v.z+=(v.x+11)*.26;}});
      oval(0xd4b488,-7,-55,20,1.7,.67,.38);
    }
  });
}

function arm(mat,cloth,s,pocket) {
  return sculpt(mat,(loft,oval)=>{
    if (pocket) {
      // 손은 앞주머니에 두고 팔꿈치는 등 뒤로 약간 뺀다.
      loft(cloth.coat,[[-66,3,3,13*s,-9],[-62,5.2,5.5,16*s,-7.2],
        [-58,6.6,7.5,20.4*s,-3],[-54,7.2,9.55,23.2*s,2.4],
        [-49,7.6,9.9,24.8*s,8],[-45,7.16,8.28,24.3*s,10.1],
        [-36,7.45,8.2,22*s,6.4],[-29,7.55,8.3,20*s,4],
        [-24.8,6.24,7.5,18.9*s,3.3],[-21.4,3.3,4.4,17.6*s,3.1],[-21,.7,1,16*s,3.2]],
        {fold:.29,shape(v,sn,c,u,t){v.ao=.79+.18*sn*s;v.y+=.65*Math.sin(u*3-5*t);}});
      return;
    }
    // 살짝 굽힌 팔꿈치와 손목, 손바닥, 엄지
    loft(cloth.coat,[[-73,4.15,4.62,23*s,-.4],[-70,5.55,6.15,23.3*s,.75],
      [-66,5.78,6.35,23.65*s,1.7],[-57,6.25,6.9,23.7*s,4.4],[-52,6.5,7.1,23.55*s,5.8],
      [-49,6.16,6.81,23.4*s,5.55],[-46,6.8,7.3,23.1*s,5.6],[-35,7.3,8.3,21.3*s,4.4],
      [-29,7.17,8.22,19.9*s,3.25],[-25,6.1,7.45,19.44*s,3.34],[-22.4,4.31,5.2,18.7*s,3.36],[-21.64,1.12,2.28,18.1*s,3]],
      {fold:.29,n:20,shape(v,sn,c,u,t){
        v.y+=.68*Math.sin(2*u+t*8)*Math.sin(Math.PI*t);
        v.y-=.95*sn*s*t;
        v.x+=.36*Math.sin(1.2*v.y+2*c)*Math.exp(-(((t-.45)*7)**2));
        v.ao=.82+.19*sn*s;
      }});
    loft(cloth.knit,[[-77,3.6,4.2,22.8*s,-1.15],[-72,4.67,5.3,23*s,0]],{n:16});
    loft(cloth.skin,[[-91,1.14,1.8,21.9*s,-1.7],[-89,1.8,3.5,22.65*s,-1.94],
      [-83,2.05,4,23*s,-1.63],[-78,2.4,3.1,22.74*s,-1.43],[-74,2.7,3.25,22.81*s,-.65]],{n:16});
    oval(cloth.skin,s*21.6,-82.7,-5,1.28,3.8,1.65,v=>{v.z+=.25*(v.y+82);});
  });
}

function trouser(mat,cloth,s) {
  return sculpt(mat,(loft)=>{
    loft(cloth.pants,[[-150,6.65,7.1,11.6*s,2.6],[-147.2,7.1,7.52,11.6*s,3.1],
      [-145,6.47,7.4,11.52*s,3.34],[-142,6.7,7,11.42*s,3.31],[-125,6.92,8.3,10.7*s,4.5],
      [-115,6.83,7.86,10.32*s,2.33],[-109,7.32,8.1,10.07*s,1.2],[-105,7.05,8.25,9.6*s,1.35],
      [-94,8.56,9.87,9.1*s,2.34],[-83,9.31,11.54,8.6*s,3],[-76,9.4,10.6,7.96*s,3.25],
      [-68,8.37,8.5,7.6*s,3.14],[-58,6.78,6.6,6.3*s,3]],
      {power:.88,fold:.27,shape(v,sn,c,u,t){
        const cuff=Math.max(0,1-3*t);
        v.y+=cuff*(1.1*sn+.64*c);
        v.ao=(.84+.16*s*sn)*(1-.4*t**4);
        v.z+=c*.5*Math.sin(v.y*1.45+2*sn)*(cuff+Math.exp(-(((v.y+111)/5)**2)));
      }});
    const x=11.6*s;
    const shoe=(v,sn,c)=>{v.x-=s*.105*v.z;v.y+=Math.max(0,-v.z-10)**2*.021;};
    loft(0xe3ded1,[[-159,4.81,11.95,x,-1.67],[-158,5.72,13.05,x,-1.7],[-155.75,5.79,13.16,x,-1.75],[-155,5.37,12.84,x,-1.65]],
      {shape:shoe,power:.68});
    loft(0xa9acaa,[[-155.5,5.56,12.8,x,-1.65],[-153,5.42,12.52,x,-1.65],[-151,4.94,10.22,x,.08],
      [-147,4.75,6.9,x,3.3],[-143,4.12,5.72,x,3.37]],{power:.75,shape:shoe});
    loft(0x4b5960,[[-154.55,3.5,2.8,x,8],[-150,3.4,2.41,x,8],[-147,3,1.91,x,8]],{power:.72});
  });
}

// 신체 치수와 신원을 재구성하지 않는다. 모든 ID에 같은 무표정 실루엣을 쓴다.
function silhouette(mat,side=0){
  const ink=0x272932;
  const surface=rows=>sculpt(mat,loft=>loft(ink,rows,{n:28,smooth:3,power:.95}));
  if(side){
    const s=side;
    const sleeve=surface([
      [-89,.4,.5,22*s,-2],[-86,2.1,3,22*s,-1.6],[-81,2.55,3.6,22.6*s,-1.5],
      [-75,2.58,2.68,23*s,.2],[-62,4.15,4.6,23.7*s,4],[-52,3.97,4.35,23.2*s,6],
      [-38,5.4,6,21*s,3.5],[-28,6.1,6.7,18.8*s,3],[-23,4.6,5.8,17.2*s,3],[-20,.8,1.4,15*s,2]]);
    const leg=surface([
      [-159,4.9,11,10.8*s,-1],[-157.2,5.3,12,10.8*s,-1.5],[-154,5.1,11.2,10.8*s,-1.1],
      [-151,4.1,6.6,10.8*s,2],[-145,3.9,4.3,10.7*s,3.5],[-128,5.9,6.8,10*s,4.9],
      [-111,5.3,6.5,9.4*s,1.8],[-99,7.2,8.4,8.8*s,2.4],[-83,8.7,10,8.1*s,3.3],
      [-72,8.7,10.8,7*s,2.9],[-63,6,7,6*s,2.6]]);
    return {sleeve,leg};
  }
  const face=surface([[-11,.7,1,0,-4],[-10,4.3,4.8,0,-3.2],[-7.2,6.6,6.75,0,-2],
    [-2,8.2,9.25,0,.4],[3.3,8.85,10.6,0,1],[8.3,7.25,8.7,0,1.5],
    [11.3,4.3,5.2,0,1.5],[12.5,.4,.4,0,1.5]]);
  const upper=surface([[-79,5,5.6,0,3],[-76,13.8,10.4,0,3],[-69,16.3,11.6,0,3],
    [-60,15.4,10.2,0,3.2],[-52,14.7,10.1,0,3.3],[-39,17.8,12,0,2.5],[-29,19.5,12.1,0,3],
    [-24,19.1,10.55,0,3],[-20,14.8,8.3,0,3.3],[-16,7.6,6,0,2.6],[-12,5.25,5.2,0,2],
    [-5,5.9,5.7,0,1.2]]);
  return {face,upper};
}

export function avatar(id,anonymous=true) {
  const style=(id-1)%outfits.length, cloth=outfits[style];
  const material=studio(), root=new T.Group();
  const {face,upper}=anonymous ? silhouette(material)
    : {face:head(material,cloth,style%3),upper:jacket(material,cloth,style)};
  root.add(face,upper);
  const joints=[-1,1].map(s=>{
    const pocket=!anonymous && ((style===0 && s<0) || style===1);
    const {sleeve,leg}=anonymous ? silhouette(material,s)
      : {sleeve:arm(material,cloth,s,pocket),leg:trouser(material,cloth,s)};
    sleeve.geometry.translate(-s*19,27,-3);
    sleeve.position.set(s*19,-27,3);
    leg.geometry.translate(-s*8,73,-3);
    root.add(sleeve,leg);
    return {s,sleeve,leg,pocket};
  });
  const forward=new T.Vector3(0,0,-1), last=new T.Vector3(), light=material.uniforms;
  let heading=0, torso=0, pitch=0, phase=0, stride=0, initialized=false;
  const turn=(from,to,k)=>from+Math.atan2(Math.sin(to-from),Math.cos(to-from))*k;
  root.userData.pose=(eye,floor,aim,headDir,color,active,t,dt,snap)=>{
    const instant=snap || !initialized;
    const ease=rate=>instant ? 1 : 1-Math.exp(-dt*rate);
    const height=Math.max(30,eye.y-floor);
    // 바닥에서 추정 눈 위치까지의 길이만 맞추고 머리 폭을 키에 비례해 키우지 않는다.
    const size=height/159;
    root.position.copy(eye);
    if(anonymous){
      root.scale.set(1,size,1);
      face.scale.y=1/size;
    } else root.scale.setScalar(size);
    const gaze=Math.atan2(-aim.x,-aim.z);
    if(headDir) forward.fromArray(headDir);
    else forward.copy(aim);
    const yaw=clamp(Math.atan2(-forward.x,-forward.z),-1.35,1.35);
    const tilt=clamp(Math.atan2(forward.y,Math.hypot(forward.x,forward.z)),-.64,.64);
    heading=turn(heading,headDir ? yaw : gaze*.77,ease(13));
    pitch+=(tilt*(headDir?1:.68)-pitch)*ease(12);
    torso=turn(torso,heading*.38+.04*Math.sin(id*4),ease(3.6));
    root.rotation.y=torso;
    face.rotation.set(pitch,heading-torso,.016*Math.sin(id*7),'YXZ');
    const distance=instant ? 0 : Math.hypot(eye.x-last.x,eye.z-last.z);
    last.copy(eye);
    const speed=distance/Math.max(dt,.001);
    phase+=Math.min(distance,dt*180)*tau/118;
    stride+=(clamp((speed-10)/58,0,1)-stride)*ease(6);
    const breath=.23*Math.sin(1.85*t+id*2);
    upper.position.y=breath;
    for(const {s,sleeve,leg,pocket} of joints){
      const swing=s*stride*Math.sin(phase);
      const step=.047*s+.21*swing;
      leg.rotation.x=step;
      leg.position.set(8*s,-73-86*(1-Math.cos(step))+3.2*stride*Math.max(0,s*Math.cos(phase)),3);
      sleeve.rotation.x=pocket ? -.014 : -.043*s-.18*swing+.022*Math.sin(t*.91+id);
      sleeve.position.y=-27+breath;
    }
    light.tint.value.lerp(color,ease(8));
    light.light.value+=((active ? (anonymous ? .32 : .94) : .10)-light.light.value)*ease(7);
    initialized=true;
  };
  return root;
}
