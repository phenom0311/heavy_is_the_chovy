// EyeView 3D WebGL 부스 뷰어 (Three.js)
// - 수만~10만+ 포인트 클라우드 실시간 60fps 렌더링
// - 3D 포스터 구역(테두리·썸네일·라벨·활성 글로우) + 카메라(CAM0/CAM1) + 서는 자리
// - 다인원 관람객 아바타(바닥 수직선·머리 마커·시선 광선·교점 링) + 3D 히트맵
import * as THREE from 'three';
import { OrbitControls } from '/vendor/OrbitControls.js';

function makeSpriteLabel(text, color = '#e8edf4', bg = 'rgba(8,12,20,0.82)', fontSize = 34) {
  const cv = document.createElement('canvas');
  const ctx = cv.getContext('2d');
  ctx.font = `800 ${fontSize}px "Pretendard","Malgun Gothic",sans-serif`;
  const padX = 22, padY = 14;
  const w = Math.ceil(ctx.measureText(text).width) + padX * 2;
  const h = fontSize + padY * 2;
  cv.width = Math.max(64, w);
  cv.height = Math.max(32, h);
  ctx.font = `800 ${fontSize}px "Pretendard","Malgun Gothic",sans-serif`;
  ctx.fillStyle = bg;
  ctx.strokeStyle = color;
  ctx.lineWidth = 3;
  const r = 14;
  ctx.beginPath();
  ctx.roundRect(2, 2, cv.width - 4, cv.height - 4, r);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, cv.width / 2, cv.height / 2 + 1);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
  const sp = new THREE.Sprite(mat);
  sp.scale.set(cv.width * 0.14, cv.height * 0.14, 1);
  sp.renderOrder = 20;
  return sp;
}

function makeSoftSplatMaterial(baseSize = 5.6) {
  return new THREE.ShaderMaterial({
    uniforms: { uSize: { value: baseSize } },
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
      void main() {
        vec2 c = gl_PointCoord - vec2(0.5);
        float d = length(c);
        if (d > 0.5) discard;
        float soft = smoothstep(0.5, 0.24, d);
        gl_FragColor = vec4(vColor, 0.92 * soft);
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
    this.scene.background = new THREE.Color('#070b12');

    this.camera = new THREE.PerspectiveCamera(48, 1, 1, 5000);
    this.camera.position.set(55, 78, 250);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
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
    this.glowTex = makeGlowTex();
    this.floorY = -85;
    this.showHeatmap = true;
    this.showCloud = true;
    this.autoRotate = false;
    this.sceneData = null;
    this.texLoader = new THREE.TextureLoader();

    const ro = new ResizeObserver(() => this.resize());
    ro.observe(container);
    this.resize();
    this._anim();
  }

  resize() {
    const w = this.container.clientWidth || 640;
    const h = this.container.clientHeight || 420;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  _clear(group) {
    while (group.children.length) {
      const ch = group.children.pop();
      ch.traverse?.(o => {
        o.geometry?.dispose?.();
        if (o.material) {
          const ms = Array.isArray(o.material) ? o.material : [o.material];
          ms.forEach(m => { m.map?.dispose?.(); m.dispose?.(); });
        }
      });
    }
  }

  setScene(s) {
    this.sceneData = s;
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
    const grid = new THREE.GridHelper(600, 12, 0x263854, 0x131d2d);
    grid.position.set(0, this.floorY, 130);
    this.envGroup.add(grid);

    // 2. 포인트 클라우드
    const pts = s.points;
    if (pts?.x?.length) {
      const n = pts.x.length;
      const pos = new Float32Array(n * 3);
      const col = new Float32Array(n * 3);
      const tmp = new THREE.Color();
      for (let i = 0; i < n; i++) {
        pos[i * 3] = pts.x[i];
        pos[i * 3 + 1] = pts.y[i];
        pos[i * 3 + 2] = pts.d[i];
        tmp.set(pts.c[i] || '#9aa8bd');
        col[i * 3] = tmp.r;
        col[i * 3 + 1] = tmp.g;
        col[i * 3 + 2] = tmp.b;
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
      const mat = makeSoftSplatMaterial(5.8);
      const cloudPts = new THREE.Points(geo, mat);
      cloudPts.visible = this.showCloud;
      this.cloudGroup.add(cloudPts);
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
        opacity: 0.16,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const fillMesh = new THREE.Mesh(planeGeo, fillMat);
      g.add(fillMesh);

      let imgMesh = null;
      if (z.img) {
        const tex = this.texLoader.load(z.img);
        tex.colorSpace = THREE.SRGBColorSpace;
        const imgMat = new THREE.MeshBasicMaterial({
          map: tex,
          transparent: true,
          opacity: 0.42,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        imgMesh = new THREE.Mesh(new THREE.PlaneGeometry(z.w * 0.94, z.h * 0.94), imgMat);
        imgMesh.position.z = 0.4;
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

      const label = makeSpriteLabel(z.name, z.color || '#4c8dff');
      label.position.set(0, z.h / 2 + 12, 2);
      g.add(label);

      this.zoneGroup.add(g);
      this.zoneMeshes.set(z.name, { group: g, fillMat, imgMesh, lineMat, glowFrame, label, color, z });
    }

    // 4. 카메라 마커 (CAM0 + 추가 카메라)
    const cams = s.cams?.length ? s.cams : [{ name: 'CAM0', x: 0, y: 0, d: 0 }];
    for (const c of cams) {
      const cg = new THREE.Group();
      cg.position.set(c.x || 0, c.y || 0, c.d || 0);
      const dia = new THREE.Mesh(
        new THREE.OctahedronGeometry(5.5, 0),
        new THREE.MeshBasicMaterial({ color: 0xffffff })
      );
      cg.add(dia);

      // 시야각(FOV) 가이드 콘
      const fovPts = new Float32Array([
        0, 0, 0, -28, 16, 42,
        0, 0, 0, 28, 16, 42,
        0, 0, 0, 28, -16, 42,
        0, 0, 0, -28, -16, 42,
      ]);
      const fg = new THREE.BufferGeometry();
      fg.setAttribute('position', new THREE.BufferAttribute(fovPts, 3));
      cg.add(new THREE.LineSegments(fg, new THREE.LineBasicMaterial({ color: 0x62a4ff, transparent: true, opacity: 0.35 })));

      const lbl = makeSpriteLabel(c.name, '#ffffff', 'rgba(18,26,40,0.86)', 26);
      lbl.position.set(0, -13, 0);
      lbl.scale.multiplyScalar(0.8);
      cg.add(lbl);
      this.camGroup.add(cg);
    }

    // 5. 서는 자리 마커
    if (s.stand) {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(16, 20, 36),
        new THREE.MeshBasicMaterial({ color: 0xf5b041, side: THREE.DoubleSide, transparent: true, opacity: 0.75 })
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(s.stand.x, this.floorY + 0.5, s.stand.d);
      this.camGroup.add(ring);
    }

    this.fitView();
  }

  /** 스캔 직후 원본 포인트 클라우드 미리보기 (OpenCV m: x 오른쪽, y 아래, z 앞) */
  setRawCloud(d) {
    this._clear(this.cloudGroup);
    this._clear(this.zoneGroup);
    this._clear(this.camGroup);
    this._clear(this.envGroup);
    this._clear(this.heatGroup);
    this._clear(this.peopleGroup);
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
    const mat = makeSoftSplatMaterial(5.4);
    this.cloudGroup.add(new THREE.Points(geo, mat));
    const bs = geo.boundingSphere;
    if (bs) {
      this.controls.target.copy(bs.center);
      this.camera.position.set(bs.center.x + bs.radius * 0.35, bs.center.y + bs.radius * 0.25, bs.center.z + bs.radius * 1.35);
      this.controls.update();
    }
  }

  fitView() {
    const zs = (this.sceneData?.zones || []).filter(z => !z.cam && z.name !== '카메라');
    if (!zs.length) {
      this.controls.target.set(0, 10, 40);
      this.camera.position.set(45, 70, 240);
      this.controls.update();
      return;
    }
    const xs = zs.flatMap(z => [z.x - z.w / 2, z.x + z.w / 2]).concat([0]);
    const ys = zs.flatMap(z => [z.y - z.h / 2, z.y + z.h / 2]);
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2;
    const cy = (Math.min(...ys) + Math.max(...ys)) / 2 - 14;
    const span = Math.max(240, Math.max(...xs) - Math.min(...xs));
    this.controls.target.set(cx, cy, 68);
    this.camera.position.set(cx + span * 0.22, cy + span * 0.42, Math.max(370, span * 1.92));
    this.controls.update();
  }

  setPreset(mode) {
    const t = this.controls.target.clone();
    if (mode === 'iso') return this.fitView();
    if (mode === 'top') this.camera.position.set(t.x, t.y + 320, t.z + 40);
    if (mode === 'front') this.camera.position.set(t.x, t.y + 15, t.z + 250);
    if (mode === 'side') this.camera.position.set(t.x + 280, t.y + 35, t.z + 20);
    this.controls.update();
  }

  setCloudVisible(v) {
    this.showCloud = v;
    this.cloudGroup.children.forEach(c => { c.visible = v; });
  }

  setHeatmapVisible(v) {
    this.showHeatmap = v;
    this.heatGroup.visible = v;
  }

  updateLive(people = [], heatmap = []) {
    const lookedCounts = new Map();
    for (const p of people) {
      if (p.looking_at) lookedCounts.set(p.looking_at, (lookedCounts.get(p.looking_at) || 0) + 1);
    }

    // 구역 하이라이트
    for (const [name, zm] of this.zoneMeshes) {
      const cnt = lookedCounts.get(name) || 0;
      const on = cnt > 0;
      zm.fillMat.opacity = on ? 0.38 : 0.12;
      if (zm.imgMesh) zm.imgMesh.material.opacity = on ? 0.92 : 0.42;
      zm.lineMat.opacity = on ? 1.0 : 0.72;
      zm.glowFrame.material.opacity = on ? 0.85 : 0.0;
    }

    // 다인원 방문객 노드 갱신
    const activeIds = new Set(people.map(p => p.id));
    for (const [id, node] of this.visitorNodes) {
      if (!activeIds.has(id)) {
        this.peopleGroup.remove(node.group);
        node.group.traverse(o => {
          o.geometry?.dispose?.();
          if (o.material) { o.material.map?.dispose?.(); o.material.dispose?.(); }
        });
        this.visitorNodes.delete(id);
      }
    }

    for (const p of people) {
      let node = this.visitorNodes.get(p.id);
      if (!node) {
        const g = new THREE.Group();
        const headMesh = new THREE.Mesh(
          new THREE.SphereGeometry(6.5, 20, 20),
          new THREE.MeshBasicMaterial({ color: 0xe8edf4 })
        );
        const halo = new THREE.Sprite(new THREE.SpriteMaterial({
          map: this.glowTex, color: 0x4c8dff, transparent: true, opacity: 0.75, blending: THREE.AdditiveBlending, depthWrite: false,
        }));
        halo.scale.set(28, 28, 1);
        headMesh.add(halo);

        const stemGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, -100, 0)]);
        const stem = new THREE.Line(stemGeo, new THREE.LineBasicMaterial({ color: 0xd0dbe8, transparent: true, opacity: 0.55 }));

        const footRing = new THREE.Mesh(
          new THREE.RingGeometry(6, 9, 24),
          new THREE.MeshBasicMaterial({ color: 0xd0dbe8, side: THREE.DoubleSide, transparent: true, opacity: 0.5 })
        );
        footRing.rotation.x = -Math.PI / 2;

        const rayGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, -100)]);
        const rayLine = new THREE.Line(rayGeo, new THREE.LineBasicMaterial({ color: 0xf5b041, transparent: true, opacity: 0.95 }));

        // 3D 시선 콘(Cone): 눈 위치에서 시작해 시선 허용각에 맞춰 퍼지는 반투명 볼류메트릭 콘
        const coneGeo = new THREE.ConeGeometry(1, 1, 24, 1, true);
        coneGeo.translate(0, -0.5, 0);
        const gazeCone = new THREE.Mesh(
          coneGeo,
          new THREE.MeshBasicMaterial({
            color: 0xf5b041,
            transparent: true,
            opacity: 0.14,
            side: THREE.DoubleSide,
            depthWrite: false,
            blending: THREE.AdditiveBlending,
          })
        );

        const hitRing = new THREE.Mesh(
          new THREE.RingGeometry(4.5, 8.5, 24),
          new THREE.MeshBasicMaterial({ color: 0xf5b041, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
        );
        const hitGlow = new THREE.Sprite(new THREE.SpriteMaterial({
          map: this.glowTex, color: 0xf5b041, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false,
        }));
        hitGlow.scale.set(24, 24, 1);
        hitRing.add(hitGlow);

        const badge = makeSpriteLabel(`#${p.id}`, '#ffffff', 'rgba(10,16,28,0.88)', 26);
        badge.scale.multiplyScalar(0.85);

        g.add(headMesh, stem, footRing, gazeCone, rayLine, hitRing, badge);
        this.peopleGroup.add(g);
        node = { group: g, headMesh, halo, stem, footRing, gazeCone, rayLine, hitRing, hitGlow, badge, labelKey: '' };
        this.visitorNodes.set(p.id, node);
      }

      const [hx, hy, hd] = p.pos_cm;
      const zm = p.looking_at ? this.zoneMeshes.get(p.looking_at) : null;
      const colHex = zm ? zm.z.color : '#b8c4d6';
      const col = new THREE.Color(colHex);

      node.headMesh.position.set(hx, hy, hd);
      node.headMesh.material.color.copy(col);
      node.halo.material.color.copy(col);

      const sPos = node.stem.geometry.attributes.position;
      sPos.setXYZ(0, hx, hy - 5, hd);
      sPos.setXYZ(1, hx, this.floorY, hd);
      sPos.needsUpdate = true;

      node.footRing.position.set(hx, this.floorY + 0.6, hd);
      node.footRing.material.color.copy(col);

      let ex = hx, ey = hy, ed = 0;
      if (p.hit_cm) {
        [ex, ey, ed] = p.hit_cm;
      } else if (p.ray) {
        ex = hx + p.ray[0] * 180;
        ey = hy + p.ray[1] * 180;
        ed = hd + p.ray[2] * 180;
      }
      const rPos = node.rayLine.geometry.attributes.position;
      rPos.setXYZ(0, hx, hy, hd);
      rPos.setXYZ(1, ex, ey, ed);
      rPos.needsUpdate = true;
      node.rayLine.material.color.copy(col);

      // 볼류메트릭 3D 시선 콘 방향 및 길이/반경 업데이트
      const dirVec = new THREE.Vector3(ex - hx, ey - hy, ed - hd);
      const distLen = dirVec.length();
      if (distLen > 5) {
        dirVec.normalize();
        node.gazeCone.visible = true;
        node.gazeCone.position.set(hx, hy, hd);
        node.gazeCone.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), dirVec);
        const rad = Math.min(28, distLen * 0.14);
        node.gazeCone.scale.set(rad, distLen, rad);
        node.gazeCone.material.color.copy(col);
        node.gazeCone.material.opacity = p.gaze_state === 'SACCADE' ? 0.06 : (p.looking_at ? 0.18 : 0.09);
      } else {
        node.gazeCone.visible = false;
      }

      node.hitRing.visible = !!p.looking_at && !!p.hit_cm;
      if (node.hitRing.visible) {
        node.hitRing.position.set(ex, ey, ed + 1.5);
        node.hitRing.material.color.copy(col);
        node.hitGlow.material.color.copy(col);
      }

      const lk = `#${p.id} ${p.looking_at || `${Math.round(hd)}cm`}`;
      node.badge.position.set(hx, hy + 15, hd);
      if (node.labelKey !== lk) {
        node.labelKey = lk;
        const fresh = makeSpriteLabel(lk, colHex, 'rgba(10,16,28,0.88)', 26);
        node.badge.material.map?.dispose?.();
        node.badge.material.map = fresh.material.map;
        node.badge.material.needsUpdate = true;
        node.badge.scale.copy(fresh.scale).multiplyScalar(0.85);
      }
    }

    // 3D 히트맵
    if (this.showHeatmap && heatmap.length) {
      this._clear(this.heatGroup);
      const n = heatmap.length;
      const pos = new Float32Array(n * 3);
      const col = new Float32Array(n * 3);
      const c = new THREE.Color();
      for (let i = 0; i < n; i++) {
        const h = heatmap[i];
        pos[i * 3] = h.p[0];
        pos[i * 3 + 1] = h.p[1];
        pos[i * 3 + 2] = h.p[2] + 1.2;
        const zm = this.zoneMeshes.get(h.z);
        c.set(zm ? zm.z.color : '#f5b041');
        col[i * 3] = c.r;
        col[i * 3 + 1] = c.g;
        col[i * 3 + 2] = c.b;
      }
      const hg = new THREE.BufferGeometry();
      hg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      hg.setAttribute('color', new THREE.BufferAttribute(col, 3));
      const hm = new THREE.PointsMaterial({
        size: 14,
        map: this.glowTex,
        vertexColors: true,
        transparent: true,
        opacity: 0.45,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      this.heatGroup.add(new THREE.Points(hg, hm));
    }
  }

  _anim() {
    requestAnimationFrame(() => this._anim());
    if (this.autoRotate) {
      this.controls.autoRotate = true;
      this.controls.autoRotateSpeed = 1.1;
    } else {
      this.controls.autoRotate = false;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
