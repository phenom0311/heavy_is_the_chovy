// Source image coordinates. The hover tolerance is converted from display pixels by the caller.
function distance2(x, y, path) {
  let closest = Infinity, prev = path.at(-1);
  for (const point of path) {
    const [a,b] = prev, dx = point[0]-a, dy = point[1]-b;
    const t = Math.min(1, Math.max(0, ((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy || 1)));
    closest = Math.min(closest, (x-a-dx*t)**2+(y-b-dy*t)**2);
    prev = point;
  }
  return closest;
}

function contains(x,y,path) {
  let inside = false, prev = path.at(-1);
  for (const [u,v] of path) {
    const [a,b] = prev;
    if ((v>y)!==(b>y) && x < u+(a-u)*(y-v)/(b-v)) inside = !inside;
    prev = [u,v];
  }
  return inside;
}

export function targetAt({zones=[], guides=[]}, x,y, radius) {
  let best = radius**2, match = null;
  for (const zone of zones) {
    for (const path of zone.outline || []) {
      if (contains(x,y,path)) return {zone};
      const d = distance2(x,y,path);
      if (d < best) { best=d; match={zone}; }
    }
  }
  if (match) return match;
  for (const path of guides) {
    const d = distance2(x,y,path);
    if (d < best) {
      const xs = path.map(p=>p[0]), ys = path.map(p=>p[1]);
      match = {path, box:{x0:Math.min(...xs), y0:Math.min(...ys), x1:Math.max(...xs)+1, y1:Math.max(...ys)+1}};
      best = d;
    }
  }
  return match;
}
