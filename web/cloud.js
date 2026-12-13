// 3D 포인트 클라우드 (공간 스캔 직후 한 번 보여줌) — 점이 사진 평면에서 깊이로 펼쳐지며 조립되고, 천천히 좌우로 돈다.
// 입력: {p:[x,y,z..] 카메라 좌표(x 오른쪽, y 아래, z 앞), c:[r,g,b..], v:[0..1 세로 위치]}
export function makeCloud(cv) {
  const ctx = cv.getContext('2d');
  let P = null, C = null, V = null, N = 0, ctr = [0, 0, 0], span = 1, t0 = 0, lab = null, zc = [], marks = [];
  let yaw = 0, pitch = .22, area = 1, drag = null, user = false, raf = 0, on = false;
  const ease = t => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);

  function set(d) {
    N = d.c.length / 3; P = Float32Array.from(d.p); C = Uint8Array.from(d.c); V = Float32Array.from(d.v);
    const med = a => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
    const xs = [], ys = [], zs = []; for (let i = 0; i < N; i++) { xs.push(P[i * 3]); ys.push(P[i * 3 + 1]); zs.push(P[i * 3 + 2]); }
    ctr = [med(xs), med(ys), med(zs)];
    const q = a => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length * .95)] - s[Math.floor(s.length * .05)]; };
    span = Math.max(q(xs), q(ys), 1e-3); area = q(xs) * q(ys); t0 = performance.now(); user = false; yaw = -.5; lab = null; marks = [];
  }
  function zones(labels, colors) { lab = labels ? Int16Array.from(labels) : null; zc = colors.map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16))); }
  function markers(m) { marks = m.filter(x => x.p); }
  function frame() {
    if (!on) return; raf = requestAnimationFrame(frame);
    const r = cv.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1), W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
    if (!W || !H) return;
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    ctx.fillStyle = '#05080e'; ctx.fillRect(0, 0, W, H);
    if (!N) return;
    const el = (performance.now() - t0) / 1000, a = ease((el - .1) / 1.8);
    if (!user) yaw = -.5 * (1 - a) + Math.sin(el * .45) * .42 * a;
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const F = Math.min(W, H) * .66 / span, dist = span * 1.8;
    const img = ctx.getImageData(0, 0, W, H), D = img.data, sz = Math.max(2, Math.min(5, Math.round(Math.sqrt(area * F * F / N) * .8)));
    const scan = Math.min(1.15, el / 1.6);                                  // 위에서 아래로 훑으며 나타남
    for (let i = 0; i < N; i++) {
      if (V[i] > scan) continue;
      let x = P[i * 3] - ctr[0], y = P[i * 3 + 1] - ctr[1], z = (P[i * 3 + 2] - ctr[2]) * a;   // 깊이가 0에서 펼쳐짐
      const x1 = x * cy - z * sy, z1 = x * sy + z * cy, y1 = y * cp - z1 * sp, z2 = y * sp + z1 * cp + dist;
      if (z2 < .05) continue;
      const px = (W / 2 + x1 * F * dist / z2) | 0, py = (H / 2 + y1 * F * dist / z2) | 0;
      if (px < 0 || py < 0 || px >= W - sz || py >= H - sz) continue;
      let R = C[i * 3], G = C[i * 3 + 1], B = C[i * 3 + 2];
      if (lab) { const k = lab[i]; if (k >= 0) { const c = zc[k]; R = R * .35 + c[0] * .65; G = G * .35 + c[1] * .65; B = B * .35 + c[2] * .65; } else { R *= .45; G *= .45; B *= .5; } }
      const fresh = Math.max(0, 1 - (scan - V[i]) * 8);                    // 막 나타난 점은 밝게
      R = Math.min(255, R + fresh * 120); G = Math.min(255, G + fresh * 160); B = Math.min(255, B + fresh * 255);
      for (let dy = 0; dy < sz; dy++) { let o = ((py + dy) * W + px) * 4; for (let dx = 0; dx < sz; dx++, o += 4) { D[o] = R; D[o + 1] = G; D[o + 2] = B; } }
    }
    ctx.putImageData(img, 0, 0);
    if (scan < 1.1) { const yy = H / 2 + (scan - .5) * span * F * 1.15; ctx.fillStyle = 'rgba(76,141,255,.18)'; ctx.fillRect(0, yy - 2 * dpr, W, 4 * dpr); }
    for (const m of marks) {
      let x = m.p[0] - ctr[0], y = m.p[1] - ctr[1], z = (m.p[2] - ctr[2]) * a;
      const x1 = x * cy - z * sy, z1 = x * sy + z * cy, y1 = y * cp - z1 * sp, z2 = y * sp + z1 * cp + dist;
      const px = W / 2 + x1 * F * dist / z2, py = H / 2 + y1 * F * dist / z2;
      ctx.save(); ctx.translate(px, py); ctx.shadowColor = m.color; ctx.shadowBlur = 16 * dpr;
      if (m.kind === 'cam') { ctx.rotate(Math.PI / 4); ctx.fillStyle = m.color; ctx.fillRect(-7 * dpr, -7 * dpr, 14 * dpr, 14 * dpr); ctx.rotate(-Math.PI / 4); }
      else { ctx.strokeStyle = m.color; ctx.lineWidth = 3 * dpr; ctx.beginPath(); ctx.arc(0, 0, 11 * dpr, 0, 7); ctx.stroke(); }
      ctx.shadowBlur = 0; ctx.fillStyle = '#e8edf4'; ctx.font = `600 ${12 * dpr}px sans-serif`; ctx.textAlign = 'center'; ctx.fillText(m.label, 0, -16 * dpr); ctx.restore();
    }
  }
  cv.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY, yaw, pitch]; user = true; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', e => { if (!drag) return; yaw = drag[2] + (e.clientX - drag[0]) * .006; pitch = Math.max(-.6, Math.min(.9, drag[3] + (e.clientY - drag[1]) * .006)); });
  cv.addEventListener('pointerup', () => drag = null);
  return {
    set, zones, markers,
    replay() { t0 = performance.now() - 0; user = false; },
    settle() { t0 = performance.now() - 4000; },
    start() { if (on) return; on = true; frame(); },
    stop() { on = false; cancelAnimationFrame(raf); },
    get elapsed() { return (performance.now() - t0) / 1000; },
    get ready() { return N > 0; },
  };
}
