// EyeView 3D WebGL 부스 뷰어 (Three.js)
// - 수만~10만+ 포인트 클라우드 실시간 60fps 렌더링
// - 3D 포스터 구역(테두리·썸네일·라벨·활성 글로우) + 카메라(CAM0/CAM1) + 서는 자리
// - 다인원 관람객 아바타(바닥 수직선·머리 마커·시선 광선·교점 링) + 3D 히트맵
import * as THREE from 'three';
import { avatar } from './visitor.js';
import { surface, floorPlane, beam } from './exhibit.js';
import { OrbitControls } from '/vendor/OrbitControls.js';

import { boardPoint } from './visits.js';
export { boardPoint };

function makeSpriteLabel(text, color = '#252520', bg = null, fontSize = 34) {
  const cv = document.createElement('canvas');
  const ctx = cv.getContext('2d');
  ctx.font = `800 ${fontSize}px "Pretendard","Malgun Gothic",sans-serif`;
  const padX = 13, padY = 12;
  const w = Math.ceil(ctx.measureText(text).width) + padX * 2;
  const h = fontSize + padY * 2;
  cv.width = Math.max(64, w);
  cv.height = Math.max(32, h);
  ctx.font = `800 ${fontSize}px "Pretendard","Malgun Gothic",sans-serif`;
  if(bg) {
    ctx.fillStyle = bg;
    ctx.beginPath();
    ctx.roundRect(1, 1, cv.width - 2, cv.height - 2, cv.height/2);
    ctx.fill();
  }
  ctx.fillStyle = color;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, cv.width / 2, cv.height / 2 + 1);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false, depthWrite:false });
  const sp = new THREE.Sprite(mat);
  sp.scale.set(cv.width * 0.14, cv.height * 0.14, 1);
  sp.renderOrder = 20;
  return sp;
}

function makeSoftSplatMaterial(baseSize = 5.6, density = .92) {
  return new THREE.ShaderMaterial({
    uniforms: { uSize: { value: baseSize }, uDensity:{value:density} },
    vertexShader: `
      attribute vec3 color;
      varying vec3 vColor;
      uniform float uSize;
      void main() {
        vColor = color;
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = clamp(uSize * (280.0 / max(10.0, -mvPosition.z)), 1.6, 14.0);
        gl_Position = projectionMatrix * mvPosition;
      }
    `,
    fragmentShader: `
      varying vec3 vColor;
      uniform float uDensity;
      void main() {
        vec2 c = gl_PointCoord - vec2(0.5);
        float d = length(c);
        if (d > 0.5) discard;
        float soft = 1.0 - smoothstep(0.24, 0.5, d);
        gl_FragColor = vec4(vColor, uDensity * soft);
      }
    `,
    transparent: true,
    depthTest: true,
    depthWrite: true,
  });
}

function makeGlowTex() {
  const cv = document.createElement('canvas');
  cv.width = 64; cv.height = 64;
  const ctx = cv.getContext('2d');
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  g.addColorStop(0, 'rgba(255,255,255,1)');
  g.addColorStop(0.35, 'rgba(255,255,255,0.65)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const t = new THREE.CanvasTexture(cv);
  return t;
}

export class BoothViewer3D {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.reduced = matchMedia('(prefers-reduced-motion: reduce)');
    this.preset = 'iso';

    this.camera = new THREE.PerspectiveCamera(48, 1, 1, 5000);
    this.camera.position.set(55, 78, 250);

    this.renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);

    const canvas=this.renderer.domElement;
    this.controls = new OrbitControls(this.camera, canvas);
    let press;
    canvas.addEventListener('pointerdown',e=>{press=[e.clientX,e.clientY];});
    canvas.addEventListener('pointerup',e=>{
      if(!press || Math.hypot(e.clientX-press[0],e.clientY-press[1])>5) return;
      const rect=canvas.getBoundingClientRect();
      const ray=new THREE.Raycaster();
      ray.setFromCamera({x:2*(e.clientX-rect.left)/rect.width-1,y:1-2*(e.clientY-rect.top)/rect.height},this.camera);
      const hits=[];
      for(const [id,n] of this.visitorNodes) {
        if(!n.body.visible) continue;
        const first=ray.intersectObjects([n.badge,n.body],true)[0];
        if(first) hits.push({id,distance:first.distance});
      }
      if(hits.length) this.onPick?.(hits.sort((a,b)=>a.distance-b.distance)[0].id);
    });
    this.controls.enableDamping = true;
    this.controls.addEventListener('start', () => {
      this.scanReveal = null;
      this.preset = null;
      this.setOrbit(false);
    });
    this.controls.dampingFactor = 0.08;
    this.controls.maxDistance = 1200;
    this.controls.minDistance = 40;
    this.controls.target.set(0, 10, 40);

    this.root = new THREE.Group();
    this.scene.add(this.root);

    this.cloudGroup = new THREE.Group();
    this.zoneGroup = new THREE.Group();
    this.camGroup = new THREE.Group();
    this.peopleGroup = new THREE.Group();
    this.heatGroup = new THREE.Group();
    this.envGroup = new THREE.Group();
    this.root.add(this.envGroup, this.cloudGroup, this.zoneGroup, this.camGroup, this.heatGroup, this.peopleGroup);

    this.zoneMeshes = new Map();
    this.visitorNodes = new Map();
    this.anonymous = true;
    this.glowTex = makeGlowTex();
    this.floorY = -85;
    this.showHeatmap = true;
    this.showCloud = true;
    this.autoRotate = false;
    this.sceneData = null;
    this.texLoader = new THREE.TextureLoader();

    const ro = new ResizeObserver(() => this.resize());
    ro.observe(container);
    this.feed=container.parentElement.querySelector('.pip');
    if(this.feed) ro.observe(this.feed);
    this.resize();
    this._anim();
  }

  resize() {
    const w = this.container.clientWidth || 640;
    const h = this.container.clientHeight || 420;
    // Keep the board centred in the unobstructed area without cropping the floor.
    const inset=this.feed?.clientWidth && !matchMedia("(max-width:720px)").matches ? Math.min(this.feed.offsetWidth+32,w*.42) : 0;
    this.camera.clearViewOffset();
    this.camera.aspect = (w-inset)/h;
    if(inset) this.camera.setViewOffset(w-inset,h,0,0,w,h);
    this.camera.updateProjectionMatrix();
    this.labelUnit=2/(h*this.camera.projectionMatrix.elements[5]);
    this.renderer.setSize(w, h, false);
    if (this.sceneData && this.preset) this.fitView();
    if (this.scanGeometry && this.container.clientWidth) this.fitScan();
  }

  _clear(group) {
    while (group.children.length) {
      const ch = group.children[0];
      group.remove(ch);
      ch.traverse?.(o => {
        o.geometry?.dispose?.();
        if (o.material) {
          const ms = Array.isArray(o.material) ? o.material : [o.material];
          ms.forEach(m => { if (m.map !== this.glowTex) m.map?.dispose?.(); m.dispose?.(); });
        }
      });
    }
  }

  setScene(s) {
    this.scanGeometry = null;
    this.sceneData = s;
    this.standMarker=null;
    this.crowdBounds=null;
    this.preset = 'iso';
    this.setOrbit(false);
    this._clear(this.cloudGroup);
    this._clear(this.zoneGroup);
    this._clear(this.camGroup);
    this._clear(this.envGroup);
    this._clear(this.heatGroup);
    this._clear(this.peopleGroup);
    this.zoneMeshes.clear();
    this.visitorNodes.clear();

    if (!s) return;
    const zs = s.zones || [];
    const ysMin = zs.length ? Math.min(...zs.map(z => z.y - z.h / 2)) : -30;
    this.floorY = s.stand ? s.stand.y : ysMin - 75;

    // 1. 바닥 그리드
    this.envGroup.add(floorPlane(this.floorY));
    if (s.mesh) {
      const model=surface(s.mesh);
      if(s.panel) model.material.polygonOffset=false;
      (s.panel ? this.envGroup : this.cloudGroup).add(model);
    }
    if (s.panel) this._easel(s.panel);
    this.cloudGroup.visible = this.showCloud;

    // 2. 포인트 클라우드
    const pts = s.points;
    if ((!s.mesh || s.panel) && pts?.x?.length) {
      const n = pts.x.length;
      const pos = new Float32Array(n * 3);
      const col = new Float32Array(n * 3);
      const tmp = new THREE.Color();
      let count=0;
      for (let i = 0; i < n; i++) {
        // Suppress the scanned tripod where the solid easel is displayed.
        if(s.panel && Math.abs(pts.x[i]-s.panel.x)<s.panel.w*.64 && pts.d[i]>-58) continue;
        const j=3*count++;
        pos[j] = pts.x[i];
        pos[j+1] = pts.y[i];
        pos[j+2] = pts.d[i];
        tmp.set(pts.c[i] || '#9aa8bd');
        tmp.convertLinearToSRGB();
        if(s.panel) tmp.multiplyScalar(.58).addScalar(.39);
        tmp.toArray(col,j);
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos.subarray(0,3*count), 3));
      geo.setAttribute('color', new THREE.BufferAttribute(col.subarray(0,3*count), 3));
      const mat = s.panel ? makeSoftSplatMaterial(10,.11) : makeSoftSplatMaterial(12,.16);
      mat.depthWrite=false;
      const cloudPts = new THREE.Points(geo, mat);
      cloudPts.renderOrder=-2;
      cloudPts.visible = this.showCloud;
      this.cloudGroup.add(cloudPts);
    }

    // 정합한 게시판은 한 장의 고정 텍스처다. 포스터는 아래에서 경계만 그린다.
    if(s.board) {
      const b=s.board, board=new THREE.Group();
      board.position.set(b.x,b.y,b.d);
      const tex=this.texLoader.load(b.img);
      tex.colorSpace=THREE.SRGBColorSpace;
      tex.anisotropy=Math.min(8,this.renderer.capabilities.getMaxAnisotropy());
      const surface=new THREE.Mesh(new THREE.PlaneGeometry(b.w,b.h),
        new THREE.MeshBasicMaterial({map:tex}));
      const frame=new THREE.Mesh(new THREE.BoxGeometry(b.w+2,b.h+2,3),
        new THREE.MeshBasicMaterial({color:0x494a45}));
      frame.position.z=-1.6;
      board.add(frame,surface);
      this._partition(board,b.w+28,this.floorY-b.y,b.h/2+22);
      this.envGroup.add(board);
    }

    // 3. 포스터 3D 구역
    for (const z of zs) {
      if (z.cam || z.name === '카메라') continue;
      const g = new THREE.Group();
      g.position.set(z.x, z.y, z.d);
      if (z.yaw) g.rotation.y = (z.yaw * Math.PI) / 180;

      const color = new THREE.Color(z.color || '#4c8dff');
      const planeGeo = new THREE.PlaneGeometry(z.w, z.h);
      const fillMat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: z.img || s.mesh ? 0.0 : 0.35,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const fillMesh = new THREE.Mesh(planeGeo, fillMat);
      g.add(fillMesh);

      let imgMesh = null;
      if (z.img && !s.mesh && !s.board) {
        const tex = this.texLoader.load(z.img);
        tex.colorSpace = THREE.SRGBColorSpace;
        const imgMat = new THREE.MeshBasicMaterial({
          map: tex,
          transparent: true,
          opacity: 0.9,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        imgMesh = new THREE.Mesh(new THREE.PlaneGeometry(z.w * 0.99, z.h * 0.99), imgMat);
        imgMesh.position.z = 0.4;
        if (z.art) {
          this._partition(g, z.w+10, this.floorY-z.y, z.h/2+23);
          const backing = new THREE.Mesh(new THREE.BoxGeometry(z.w+1.2,z.h+1.2,3),
            new THREE.MeshBasicMaterial({color:0x48473f}));
          backing.position.z=-1.7;
          g.add(backing);
        }
        g.add(imgMesh);
      }

      const edges = new THREE.EdgesGeometry(planeGeo);
      const lineMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 });
      const border = new THREE.LineSegments(edges, lineMat);
      border.position.z = 0.7;
      g.add(border);

      // 활성 시 두꺼운 외곽 글로우 프레임
      const glowFrame = new THREE.LineSegments(
        edges,
        new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.0 })
      );
      glowFrame.scale.set(1.03, 1.03, 1);
      glowFrame.position.z = 1.0;
      g.add(glowFrame);

      const label = s.panel ? makeSpriteLabel(z.caption || z.name,'#ffffff',z.color,30)
        : s.board ? makeSpriteLabel(z.name,'#ffffff','#22221e',31) : makeSpriteLabel(z.name);
      label.scale.multiplyScalar(s.panel ? 1.35 : 1.52);
      const pool = new THREE.Mesh(new THREE.PlaneGeometry(z.w*2,Math.max(135,z.h*2)),
        new THREE.MeshBasicMaterial({color,map:this.glowTex,transparent:true,depthWrite:false,
          opacity:.1}));
      pool.rotation.x=-Math.PI/2;
      pool.position.set(0,this.floorY-z.y+.12,27);
      g.add(pool);
      const wash = new THREE.Sprite(new THREE.SpriteMaterial({color,map:this.glowTex,
        transparent:true,blending:THREE.AdditiveBlending,depthWrite:false,opacity:.1}));
      wash.scale.set(z.w*2.4,z.h*1.9,1); wash.position.z=-4; g.add(wash);
      label.position.set(0, s.board ? s.board.y+s.board.h/2+10-z.y : z.h/2+12, 2);
      if(s.board || s.panel){
        fillMesh.position.z=.2;
        pool.visible=wash.visible=false;
      }
      g.add(label);

      this.zoneGroup.add(g);
      this.zoneMeshes.set(z.name, { group: g, fillMat, imgMesh, lineMat, glowFrame, label, color, z, pool, wash, intensity:0, target:0 });
    }

    // 4. 카메라 마커 (CAM0 + 추가 카메라)
    const cams = s.cams?.length ? s.cams : [{ name: 'CAM0', x: 0, y: 0, d: 0 }];
    for (const c of cams) {
      const cg = new THREE.Group();
      cg.position.set(c.x || 0, c.y || 0, c.d || 0);
      // 렌즈 중심이 CAM0 원점이다.
      const housing=new THREE.Mesh(new THREE.BoxGeometry(12,7.5,3.4),
        new THREE.MeshBasicMaterial({color:0x252523}));
      housing.position.z=-2.2;
      const rim=new THREE.Mesh(new THREE.RingGeometry(2.1,2.85,32),
        new THREE.MeshBasicMaterial({color:0xf6f3dc}));
      const lens=new THREE.Mesh(new THREE.CircleGeometry(2.12,32),
        new THREE.MeshBasicMaterial({color:0x101217}));
      const glass=new THREE.Mesh(new THREE.CircleGeometry(.68,16),
        new THREE.MeshBasicMaterial({color:0xf9f7ed}));
      glass.position.set(-.73,.81,.03);
      cg.add(housing,rim,lens,glass);

      // 시야각(FOV) 가이드 콘
      const fovPts = new Float32Array([
        0, 0, 0, -28, 16, 42,
        0, 0, 0, 28, 16, 42,
        0, 0, 0, 28, -16, 42,
        0, 0, 0, -28, -16, 42,
      ]);
      const fg = new THREE.BufferGeometry();
      fg.setAttribute('position', new THREE.BufferAttribute(fovPts, 3));
      cg.add(new THREE.LineSegments(fg, new THREE.LineBasicMaterial({ color: 0x2c3130, transparent: true, opacity: s.panel ? 0 : 0.18 })));

      const lbl = makeSpriteLabel(c.name, '#33332e', null, 30);
      lbl.position.set(0, -10, 0);
      lbl.scale.multiplyScalar(1.1);
      cg.add(lbl);
      if (s.panel && c.name==='CAM0') {
        lbl.visible=false;
        cg.scale.setScalar(.72);
      }
      this.camGroup.add(cg);
    }

    // 5. 서는 자리 마커
    if (s.stand && !s.zones.some(z=>z.art)) {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(16, 20, 36),
        new THREE.MeshBasicMaterial({ color: 0xf5b041, side: THREE.DoubleSide, transparent: true, opacity: 0.75 })
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(s.stand.x, this.floorY + 0.5, s.stand.d);
      this.standMarker=ring;
      this.camGroup.add(ring);
    }

    this.fitView();
  }

  /** 스캔 직후 원본 포인트 클라우드 미리보기 (OpenCV m: x 오른쪽, y 아래, z 앞) */
  fitScan(angle=.085) {
    // Fit the measured vertices inside the preview, including narrow phones.
    const geo = this.scanGeometry;
    const center = geo.boundingSphere.center;
    const axis = new THREE.Vector3(Math.sin(angle),.075,Math.cos(angle)).normalize();
    const right = new THREE.Vector3().crossVectors(this.camera.up,axis).normalize();
    const up = new THREE.Vector3().crossVectors(axis,right);
    const tan = Math.tan(THREE.MathUtils.degToRad(this.camera.fov*.5));
    const vertex = new THREE.Vector3();
    const pos = geo.getAttribute('position');
    let distance = this.controls.minDistance;
    for (let i=0; i<pos.count; i++) {
      vertex.fromBufferAttribute(pos,i).sub(center);
      const z = vertex.dot(axis);
      distance = Math.max(distance, z + Math.abs(vertex.dot(right))/(tan*this.camera.aspect*.92),
        z + Math.abs(vertex.dot(up))/(tan*.78));
    }
    this.controls.maxDistance = Math.max(1200,distance*2);
    this.controls.target.copy(center);
    this.camera.position.copy(center).addScaledVector(axis,distance);
    this.controls.update();
  }

  setRawCloud(d, pointsOnly=false, reveal=false) {
    this.scanReveal = null;
    this.scanGeometry = null;
    this._clear(this.cloudGroup);
    this._clear(this.zoneGroup);
    this._clear(this.camGroup);
    this._clear(this.envGroup);
    this._clear(this.heatGroup);
    this._clear(this.peopleGroup);
    if (d.mesh && !pointsOnly) {
      const model = surface(d.mesh);
      this.cloudGroup.add(model);
      model.geometry.computeBoundingSphere();
      this.scanGeometry = model.geometry;
      this.startScanView(reveal);
      return;
    }
    if (!d?.p?.length) return;
    const n = d.c.length / 3;
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      pos[i * 3] = d.p[i * 3] * 100;
      pos[i * 3 + 1] = -d.p[i * 3 + 1] * 100;
      pos[i * 3 + 2] = -d.p[i * 3 + 2] * 100;
      col[i * 3] = d.c[i * 3] / 255;
      col[i * 3 + 1] = d.c[i * 3 + 1] / 255;
      col[i * 3 + 2] = d.c[i * 3 + 2] / 255;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    geo.computeBoundingSphere();
    const mat = makeSoftSplatMaterial(8.5,1);
    this.cloudGroup.add(new THREE.Points(geo, mat));
    this.scanGeometry = geo;
    this.startScanView(reveal);
  }

  startScanView(reveal) {
    this.scanReveal = reveal && !this.reduced.matches ? performance.now() : null;
    this.fitScan(this.scanReveal===null ? .085 : -.36);
  }

  _easel({x,y,d,w,h}) {
    const base=y-h/2;
    const part=(width,height,depth,px,py,pd,color)=>{
      const obj=new THREE.Mesh(new THREE.BoxGeometry(width,height,depth),
        new THREE.MeshBasicMaterial({color}));
      obj.position.set(px,py,pd);
      this.envGroup.add(obj);
      return obj;
    };
    part(w+.65,h+.65,1.2,x,y,d-1.05,0xaaa9a2);
    part(w*.8,1.6,5,x,base-.55,d-1,0x343631);
    const start=new THREE.Vector3(x,base+19,d-5);
    for(const [dx,dz] of [[-w*.39,8],[w*.39,8],[0,-w*.54]]) {
      const foot=new THREE.Vector3(x+dx,this.floorY,d+dz);
      const center=foot.clone().lerp(start,.5);
      const rod=part(2.3,start.distanceTo(foot),2.3,center.x,center.y,center.z,0x373935);
      rod.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),start.clone().sub(foot).normalize());
      part(3.1,2.8,3.1,foot.x,this.floorY+1.4,foot.z,0x232420);
    }
  }

  _partition(parent,width,bottom,top) {
    // 전시 연출용 파티션과 부드러운 접지 그림자. 판정용 평면에는 변화가 없다.
    const faces=[0xbebdb5,0xd0cec6,0xfffef9,0xa8a69d,0xfaf9f4,0xe1e0d9];
    const wall=new THREE.Mesh(new THREE.BoxGeometry(width,top-bottom,5),
      faces.map(color=>new THREE.MeshBasicMaterial({color})));
    wall.position.set(0,(bottom+top)/2,-6);
    const shadow=new THREE.Mesh(new THREE.PlaneGeometry(width*2,85),
      new THREE.MeshBasicMaterial({map:this.glowTex,transparent:true,color:0x352f28,opacity:.28,depthWrite:false}));
    shadow.rotation.x=-Math.PI/2;
    shadow.position.set(4,bottom+.15,-2);
    parent.add(wall,shadow);
  }

  fitView() {
    const zs = (this.sceneData?.zones || []).filter(z => !z.cam && z.name !== '카메라');
    if (!zs.length) {
      this.controls.target.set(0, 10, 40);
      this.camera.position.set(45, 70, 240);
      this.controls.update();
      return;
    }
    if(this.sceneData.board) zs.push(this.sceneData.board);
    const xs = zs.flatMap(z => [z.x - z.w / 2, z.x + z.w / 2]).concat([0]);
    const ys = zs.flatMap(z => [z.y - z.h / 2, z.y + z.h / 2]);
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2;
    const span = Math.max(235, Math.max(...xs)-Math.min(...xs));
    const distance = Math.max(405, 170+span*1.05/Math.max(.35,this.camera.aspect), (Math.max(...ys)-this.floorY)*2.12);
    const side=this.review && this.preset==='iso';
    const center = new THREE.Vector3(cx, (Math.max(...ys)+this.floorY)*.5+9, side?44:84);
    const offset = this.preset === 'top' ? [0,1,.04] : this.preset === 'front' ? [0,.035,1] : side ? [.76,.49,.66] : [.25,.46,.89];
    const axis=new THREE.Vector3(...offset).normalize();
    let radius=side && this.camera.aspect>1.15 ? distance*.92 : distance;
    if (this.sceneData.panel && this.preset!=='top' && !this.crowdBounds) {
      center.set(cx,this.floorY*.48,38);
      axis.set(this.preset==='front' ? 0 : .24,this.preset==='front' ? .035 : .28,1).normalize();
      radius=Math.max(320,170/this.camera.aspect);
    }
    if(this.crowdBounds){
      // Project the board, ID labels and feet into the actual camera frustum.
      // The effective aspect already excludes the live video pane.
      const crowd=this.crowdBounds.clone().expandByVector(new THREE.Vector3(16,32,16));
      crowd.min.y=Math.min(crowd.min.y,this.floorY);
      const wall=new THREE.Box3(
        new THREE.Vector3(Math.min(...xs)-12,this.floorY,Math.min(...zs.map(z=>z.d))-5),
        new THREE.Vector3(Math.max(...xs)+12,Math.max(...ys)+28,Math.max(...zs.map(z=>z.d))+5)
      );
      const aim=wall.clone().union(crowd).getCenter(new THREE.Vector3());
      center.copy(aim);
      const right=new THREE.Vector3().crossVectors(this.camera.up,axis).normalize();
      const up=new THREE.Vector3().crossVectors(axis,right);
      const tan=Math.tan(THREE.MathUtils.degToRad(this.camera.fov/2));
      const delta=new THREE.Vector3();
      for(const box of [wall,crowd]){
        for(const x of [box.min.x,box.max.x]) for(const y of [box.min.y,box.max.y])
          for(const z of [box.min.z,box.max.z]){
            delta.set(x,y,z).sub(center);
            const along=delta.dot(axis);
            radius=Math.max(radius,along+Math.abs(delta.dot(right))/(tan*this.camera.aspect*.90),
              along+Math.abs(delta.dot(up))/(tan*.79));
          }
      }
    }
    this.controls.maxDistance=Math.max(1200,radius*1.2);
    this.controls.target.copy(center);
    this.camera.position.copy(center).addScaledVector(axis,radius);
    this.controls.update();
  }

  setAnonymous(value,people,heatmap) {
    this.anonymous=value;
    this._clear(this.peopleGroup);
    this.visitorNodes.clear();
    this.updateLive(people,heatmap,true);
  }

  setReview(enabled) {
    this.setOrbit(false);
    this.review=enabled;
    if (this.preset==='iso') this.fitView();
  }

  setPreset(mode) {
    this.preset = mode;
    this.setOrbit(false);
    this.fitView();
  }

  setOrbit(enabled) {
    if(enabled && this.preset!=='iso'){
      this.preset='iso';
      this.fitView();
    }
    this.autoRotate=enabled;
    if(enabled){
      this.orbitCenter=this.review ? .73 : 0;
      this.orbitArc=this.review ? .23 : .51;
      const start=(this.controls.getAzimuthalAngle()-this.orbitCenter)/this.orbitArc;
      this.orbitPhase=Math.PI-Math.asin(THREE.MathUtils.clamp(start,-1,1));
    }
    this.onViewChange?.(this.preset,enabled);
  }

  _orbit(dt) {
    // 벽을 등지거나 포스터 뒤로 넘어가지 않는 왕복 이동.
    const target=this.controls.target;
    const eye=this.camera.position;
    const radius=Math.hypot(eye.x-target.x,eye.z-target.z);
    this.orbitPhase+=dt*.27;
    const angle=this.orbitCenter+this.orbitArc*Math.sin(this.orbitPhase);
    eye.x=target.x+radius*Math.sin(angle);
    eye.z=target.z+radius*Math.cos(angle);
  }

  setCloudVisible(v) {
    this.showCloud = v;
    this.cloudGroup.visible = v;
    this.cloudGroup.children.forEach(c => { c.visible = v; });
  }

  setHeatmapVisible(v) {
    this.showHeatmap = v;
    this.heatGroup.visible = v;
  }

  updateLive(people = [], heatmap = [], jump = false) {
    if(this.sceneData){
      // Grow in discrete steps. A manual orbit/zoom keeps control until a preset is chosen.
      const visible=people.filter(p=>p.visible!==false);
      let refit=false;
      if(!people.length && this.crowdBounds){
        this.crowdBounds=null;
        refit=true;
      }
      if(!this.crowdBounds && visible.some(({pos_cm:[x,y,d]})=>d>205 || Math.abs(x)>144 || Math.abs(y)>75))
        this.crowdBounds=new THREE.Box3();
      if(this.crowdBounds){
        const v=new THREE.Vector3();
        for(const p of visible){
          v.fromArray(p.pos_cm);
          if(this.crowdBounds.containsPoint(v)) continue;
          this.crowdBounds.expandByPoint(v.clone().addScalar(-20));
          this.crowdBounds.expandByPoint(v.addScalar(20));
          refit=true;
        }
      }
      if(refit && this.preset) this.fitView();
    }
    if(this.standMarker) this.standMarker.visible=!people.some(p=>p.visible!==false);
    const lookedCounts = new Map();
    for (const p of people) {
      if (p.looking_at) lookedCounts.set(p.looking_at, (lookedCounts.get(p.looking_at) || 0) + 1);
    }

    // 구역 하이라이트
    for (const [name, zm] of this.zoneMeshes) {
      const cnt = lookedCounts.get(name) || 0;
      zm.target = cnt ? Math.min(1, .48 + Math.max(...people.filter(p=>p.looking_at===name).map(p=>p.cur_sec||0))*.17) : 0;
    }

    // 다인원 방문객 노드 갱신
    const activeIds = new Set(people.map(p => p.id));
    for (const [id, node] of this.visitorNodes) {
      if (!activeIds.has(id)) {
        this.peopleGroup.remove(node.group);
        node.group.traverse(o => {
          o.geometry?.dispose?.();
          if (o.material) { if (o.material.map !== this.glowTex) o.material.map?.dispose?.(); o.material.dispose?.(); }
        });
        this.visitorNodes.delete(id);
      }
    }

    for (const p of people) {
      let node = this.visitorNodes.get(p.id);
      if (!node) {
        const g = new THREE.Group();
        const body = avatar(p.id,this.anonymous);
        const contact = new THREE.Mesh(new THREE.PlaneGeometry(70,54),
          new THREE.MeshBasicMaterial({map:this.glowTex,transparent:true,opacity:.51,color:0x221f18,depthWrite:false}));
        contact.rotation.x=-Math.PI/2;
        g.add(contact);
        const footRing = new THREE.Mesh(
          new THREE.RingGeometry(8.4, 9, 64),
          new THREE.MeshBasicMaterial({ color: 0xd0dbe8, side: THREE.DoubleSide, transparent: true, opacity: 0.5 })
        );
        footRing.rotation.x = -Math.PI / 2;

        const rayGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, -100)]);
        const rayLine = new THREE.Line(rayGeo, new THREE.LineBasicMaterial({ color: 0xf5b041, transparent: true, opacity: 0.95 }));

        // 3D 시선 콘(Cone): 눈 위치에서 시작해 시선 허용각에 맞춰 퍼지는 반투명 볼류메트릭 콘
        const gazeCone = beam();

        const hitRing = new THREE.Mesh(
          new THREE.RingGeometry(2.5, 4.1, 32),
          new THREE.MeshBasicMaterial({ color: 0xf5b041, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
        );
        const hitGlow = new THREE.Sprite(new THREE.SpriteMaterial({
          map: this.glowTex, color: 0xf5b041, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false,
        }));
        hitGlow.scale.set(24, 24, 1);
        hitRing.add(hitGlow);

        const badge = makeSpriteLabel(String(p.id).padStart(2,'0'), '#fffef9', '#201f1d', 31);
        badge.material.sizeAttenuation=false;
        badge.center.set(.5,-.14);
        const dropLine=new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3(0,-1,0)]),
          new THREE.LineDashedMaterial({color:0x383835,dashSize:.024,gapSize:.025,transparent:true,opacity:.44})
        );
        dropLine.computeLineDistances();
        g.add(body,footRing,gazeCone,rayLine,hitRing,badge,dropLine);
        this.peopleGroup.add(g);
        node = {group:g, body, contact, dropLine, footRing, gazeCone, rayLine, hitRing, hitGlow, badge,
          start:new THREE.Vector3(...p.pos_cm), end:new THREE.Vector3(), to:new THREE.Vector3(),
          target:new THREE.Vector3(), initial:true, id:p.id};
        const track = new THREE.BufferGeometry();
        track.setAttribute('position',new THREE.BufferAttribute(new Float32Array(3*32),3));
        track.setAttribute('color',new THREE.BufferAttribute(new Float32Array(3*32),3));
        track.setDrawRange(0,0);
        node.history=[];
        node.trail=new THREE.Line(track,new THREE.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.56,depthWrite:false}));
        node.trail.frustumCulled=false;
        g.add(node.trail);
        rayLine.frustumCulled = false;
        this.visitorNodes.set(p.id,node);
      }
      const zone = this.zoneMeshes.get(p.looking_at);
      const col = zone?.color || new THREE.Color('#a3b6c0');
      node.to.set(...p.pos_cm);
      if (jump) {
        node.history.length=0;
        node.sample=0;
        node.snap=node.initial=true;
        node.start.copy(node.to);
      }
      const now=performance.now();
      if(p.visible!==false && (!node.sample || now-node.sample>80)){
        node.sample=now;
        node.history.push([p.pos_cm[0],this.floorY+.8,p.pos_cm[2]]);
        if(node.history.length>32) node.history.shift();
        const geo=node.trail.geometry;
        node.history.forEach((pt,i)=>{
          const k=(i+1)/node.history.length;
          geo.attributes.position.setXYZ(i,...pt);
          geo.attributes.color.setXYZ(i,k*col.r,k*col.g,k*col.b);
        });
        geo.setDrawRange(0,node.history.length);
        geo.attributes.position.needsUpdate=geo.attributes.color.needsUpdate=true;
      }
      const on = !!zone && !!p.hit_cm && p.visible !== false;
      // 허용각으로 선택된 경계점이 광선의 실제 교점처럼 보이지 않게 한다.
      const ray=new THREE.Vector3(...(p.ray || [0,0,-1])).normalize();
      const b=this.sceneData?.board || this.sceneData?.panel;
      const point=boardPoint(b,p);
      if(point) node.target.set(point.x,point.y,b.d);
      else if(on) node.target.set(...p.hit_cm);
      else node.target.copy(node.to).addScaledVector(ray,130);
      if (node.initial) node.end.copy(node.target);
      node.initial = false;
      node.headDir=p.head_dir;
      node.lit=!!on;
      node.footRing.material.color.copy(col);
      node.rayLine.material.color.copy(col);
      node.gazeCone.material.uniforms.tint.value.copy(col);
      node.gazeCone.material.uniforms.strength.value=on ? .95 : .18;
      node.hitRing.visible=!!(on || point?.inside);
      node.hitRing.rotation.y = THREE.MathUtils.degToRad(zone?.z.yaw || 0);
      node.hitRing.material.color.copy(col);
      node.hitGlow.material.color.copy(col);
      node.rayLine.visible=node.gazeCone.visible=p.visible!==false;
      node.body.visible=p.visible!==false;
      node.group.visible=p.visible!==false;
    }

    if (!heatmap.length) {
      if (this.heatGroup.children.length) this._clear(this.heatGroup);
      return;
    }
    let hm = this.heatGroup.children[0];
    if (!hm) {
      const geo = new THREE.BufferGeometry();
      for(const a of ['position','color']) geo.setAttribute(a,new THREE.BufferAttribute(new Float32Array(900),3));
      hm = new THREE.Points(geo, new THREE.PointsMaterial({size:21,map:this.glowTex,vertexColors:true,
        transparent:true,opacity:.2,depthWrite:false,blending:THREE.AdditiveBlending}));
      hm.frustumCulled = false;
      this.heatGroup.add(hm);
    }
    const {position,color} = hm.geometry.attributes;
    const hits = heatmap.slice(-300);
    hits.forEach((h,i)=>{
      const c=this.zoneMeshes.get(h.z)?.color || new THREE.Color(0xffffff);
      position.setXYZ(i,h.p[0],h.p[1],h.p[2]+1.2);
      color.setXYZ(i,c.r,c.g,c.b);
    });
    position.needsUpdate = color.needsUpdate = true;
    hm.geometry.setDrawRange(0,hits.length);
  }

  _motion(t,alpha,dt) {
    for(const z of this.zoneMeshes.values()) {
      z.intensity += (z.target-z.intensity)*alpha;
      const v=z.intensity;
      if(z.imgMesh) z.imgMesh.material.opacity=.92+.08*v;
      if(this.sceneData?.mesh) z.fillMat.opacity=(this.showCloud || this.sceneData.panel ? 0 : .22)+.17*v;
      z.wash.material.opacity=.03+.13*v;
      z.pool.material.opacity=.02+.12*v;
      z.glowFrame.material.opacity=v*(.58+.2*Math.sin(3*t));
      z.lineMat.opacity=(this.sceneData?.board ? .6 : .24)+.4*v;
      if(this.sceneData?.board) z.fillMat.opacity=.03+.15*v;
    }
    for(const n of this.visitorNodes.values()) {
      const a=n.start.lerp(n.to,alpha), b=n.end.lerp(n.target,alpha);
      const dir = new THREE.Vector3().subVectors(b,a);
      const len = dir.length();
      n.body.userData.pose(a,this.floorY,dir,n.headDir,n.footRing.material.color,n.lit,t,dt,
        this.reduced.matches || n.snap);
      n.snap=false;
      n.dropLine.visible=this.anonymous && a.y-this.floorY>36;
      n.dropLine.position.set(a.x,a.y-36,a.z);
      n.dropLine.scale.y=Math.max(0,a.y-36-this.floorY);
      n.contact.position.set(a.x,this.floorY+.4,a.z);
      n.contact.scale.setScalar(this.anonymous ? .7 : Math.max(.4,(a.y-this.floorY)/159));
      n.badge.material.opacity=n.id===this.selectedId ? 1 : .82;
      n.footRing.material.opacity=n.id===this.selectedId ? .8 : .3;
      n.footRing.position.set(a.x,this.floorY+.65,a.z);
      n.footRing.scale.setScalar((this.anonymous ? 1.52 : Math.max(1.45,(a.y-this.floorY)/65))+.044*Math.sin(3*t));
      const px=n.id===this.selectedId ? 26 : this.visitorNodes.size>5 ? 19 : 23;
      n.badge.scale.set(px*1.15*this.labelUnit,px*this.labelUnit,1);
      n.badge.position.set(a.x,a.y+(this.anonymous ? 13 : Math.max(5,(a.y-this.floorY)*.084)),a.z);
      const line=n.rayLine.geometry.attributes.position;
      line.setXYZ(0,a.x,a.y,a.z); line.setXYZ(1,b.x,b.y,b.z);
      line.needsUpdate=true;
      n.gazeCone.position.copy(a);
      n.gazeCone.quaternion.setFromUnitVectors(new THREE.Vector3(0,-1,0),dir.normalize());
      const radius=Math.min(18,len*.083);
      n.gazeCone.scale.set(radius,len,radius);
      n.gazeCone.material.uniforms.t.value=t;
      n.hitRing.position.copy(b); n.hitRing.position.z+=1.7;
      n.hitRing.scale.setScalar(.7+.12*Math.sin(t*4));
      n.hitGlow.scale.setScalar(33);
    }
  }

  _anim() {
    requestAnimationFrame(() => this._anim());
    if (!this.container.clientWidth || document.hidden) return;
    const t=performance.now()*.001;
    const dt=Math.min(.1,t-(this.lastTime || t-.016));
    this.lastTime=t;
    this._motion(this.reduced.matches ? 0 : t, this.reduced.matches ? 1 : 1-Math.exp(-dt*17),dt);
    if(this.autoRotate) this._orbit(dt);
    if(this.scanReveal!=null && this.scanGeometry) {
      const p=Math.min(1,(performance.now()-this.scanReveal)/3200);
      this.fitScan(.085-.445*Math.cos(p*Math.PI*1.5)*(1-p*p));
      if(p===1) this.scanReveal=null;
    }
    this.controls.update(dt);
    this.renderer.render(this.scene, this.camera);
  }
}
