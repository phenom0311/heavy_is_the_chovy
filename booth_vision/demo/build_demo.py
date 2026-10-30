"""시연 페이지 만들기: 공간 스캔 장면(점지도·구역·구역 사진) + 녹화 영상 + 영상의 시선 타임라인 → HTML 한 장(오프라인 동작)

입력(장면마다): scene 폴더(points.npz, zones.json, zone_N.jpg, layout.json) · 영상(mp4, H.264) · timeline.json(video_gaze.py 결과)
실행 예:
  python build_demo.py --scene 포스터게시판 ../runtime/scene_board vid_board.mp4 timeline_board.json \\
                       --scene 음료선반 ../runtime/scene_bottles vid_bottles.mp4 timeline_bottles.json \\
                       --plotly plotly.min.js --out demo.html
"""
from __future__ import annotations
import argparse, base64, json
from pathlib import Path
import numpy as np


def b64(path, mime):
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def scene_data(title, sdir, video, tl_path, n_pts=14000):
    sdir = Path(sdir)
    d = np.load(sdir / "points.npz"); V = d["v"].astype(np.float32); C = d["rgb"]
    keep = np.abs(V).max(1) < 400
    V, C = V[keep], C[keep]
    if len(V) > n_pts:
        idx = np.random.default_rng(0).choice(len(V), n_pts, replace=False); V, C = V[idx], C[idx]
    lay = {o["name"]: o for o in json.loads((sdir / "layout.json").read_text(encoding="utf-8"))["objects"]}
    zones = []
    for z in json.loads((sdir / "zones.json").read_text(encoding="utf-8"))["zones"]:
        o = lay.get(z["name"])
        if o is None: continue
        zones.append({**{k: round(float(o[k]), 1) for k in ("x", "y", "d", "w", "h")}, "name": z["name"], "color": z["color"],
                      "img": b64(sdir / z["image"], "image/jpeg") if z.get("image") else None})
    tl = json.loads(Path(tl_path).read_text(encoding="utf-8"))
    return {"title": title, "video": b64(video, "video/mp4"),
            "pts": {"x": np.round(V[:, 0], 1).tolist(), "y": np.round(V[:, 2], 1).tolist(), "z": np.round(V[:, 1], 1).tolist(),
                    "c": ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in C]},
            "zones": zones, "tl": tl}


HTML = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>부스 관심 레이더 시연</title>
<style>
:root{--bg:#07090d;--panel:#0d1117;--line:#21262d;--txt:#e6edf3;--mut:#8b949e;--acc:#58a6ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font-family:"Pretendard","Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif}
header{display:flex;align-items:center;gap:18px;padding:14px 22px;border-bottom:1px solid var(--line)}
h1{font-size:20px;margin:0;font-weight:800;letter-spacing:-.3px}h1 span{color:var(--acc)}
.sub{color:var(--mut);font-size:12.5px}.tabs{margin-left:auto;display:flex;gap:6px}
.tab{background:var(--panel);border:1px solid var(--line);color:var(--mut);padding:8px 14px;border-radius:10px;cursor:pointer;font-size:14px}
.tab.on{color:var(--txt);border-color:var(--acc);box-shadow:0 0 0 1px var(--acc) inset}
main{display:grid;grid-template-columns:minmax(220px,300px) 1fr minmax(260px,340px);gap:14px;padding:14px 22px}
.box{background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:hidden;position:relative}
.lbl{position:absolute;top:10px;left:12px;font-size:12px;color:var(--mut);z-index:3;background:#0d1117cc;padding:3px 8px;border-radius:6px}
#vwrap{position:relative;height:72vh;min-height:420px}#vid,#ov{position:absolute;inset:0;width:100%;height:100%}#vid{object-fit:contain;background:#000}
#plot{height:72vh;min-height:420px}
#card{padding:16px;min-height:200px;transition:box-shadow .25s,border-color .25s;border:2px solid var(--line)}
#card .who{color:var(--mut);font-size:13px}#card .zn{font-size:44px;font-weight:900;margin:2px 0 10px;letter-spacing:-1px}
#card img{display:block;max-width:100%;max-height:34vh;margin:auto;border-radius:10px}
#card .none{color:var(--mut);font-size:17px;text-align:center;padding:40px 0}
.side{display:flex;flex-direction:column;gap:14px}
.chips{display:flex;flex-wrap:wrap;gap:6px;padding:12px}.chip{font-size:12px;color:var(--mut);background:#161b22;border:1px solid var(--line);border-radius:999px;padding:4px 10px}
.chip b{color:var(--txt);font-weight:600}
footer{padding:0 22px 18px;display:grid;grid-template-columns:1fr minmax(260px,340px);gap:14px}
#tlw{padding:12px 14px}#tl{position:relative;height:34px;border-radius:8px;overflow:hidden;background:#161b22;cursor:pointer;margin-top:8px}
#tl .seg{position:absolute;top:0;bottom:0}#ph{position:absolute;top:-4px;bottom:-4px;width:2px;background:#fff;box-shadow:0 0 8px #fff}
.ctl{display:flex;align-items:center;gap:10px;font-size:13px;color:var(--mut)}.ctl button{background:#161b22;color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:5px 12px;cursor:pointer}
#bars{padding:12px 14px}.bar{display:grid;grid-template-columns:60px 1fr 46px;align-items:center;gap:8px;margin:7px 0;font-size:13px}
.bar i{display:block;height:12px;border-radius:6px;transition:width .2s}.bar span{color:var(--mut);text-align:right}
.legend{display:flex;gap:12px;font-size:12px;color:var(--mut);margin-top:6px}.legend b{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:4px;vertical-align:-1px}
@media (max-width:1000px){main,footer{grid-template-columns:1fr}#plot{height:56vh}}
</style></head><body>
<header><div><h1>부스 관심 레이더 <span>·</span> 시연</h1>
<div class="sub">사진·영상만으로 계산 — MoGe-2 3D 복원 · SAM 2.1 구역 · L2CS-Net 시선 · 같은 부스 좌표계(cm)에서 판정</div></div>
<div class="tabs" id="tabs"></div></header>
<main>
 <div class="box"><div class="lbl">정면 카메라 영상</div><div id="vwrap"><video id="vid" muted playsinline loop></video><canvas id="ov"></canvas></div></div>
 <div class="box"><div class="lbl">부스 3D (드래그로 회전 · 사진에서 계산)</div><div id="plot"></div></div>
 <div class="side"><div class="box" id="card"></div><div class="box"><div class="chips" id="chips"></div></div></div>
</main>
<footer>
 <div class="box" id="tlw"><div class="ctl"><button id="pp">⏸ 일시정지</button><span id="tm">0.0s</span><span>· 시선이 머문 구역 (클릭해서 이동)</span></div>
  <div id="tl"><div id="ph"></div></div><div class="legend" id="lg"></div></div>
 <div class="box" id="bars"></div>
</footer>
<script>__PLOTLY__</script>
<script>
const DATA=__DATA__;
let S=null,F=[],cum=[],zi={},lastIdx=-1,base=0;
const $=id=>document.getElementById(id),vid=$("vid"),ov=$("ov"),ctx=ov.getContext("2d");
const rgb=(c,a=1)=>`rgba(${c[0]},${c[1]},${c[2]},${a})`;
function rayFrom(y,p){y*=Math.PI/180;p*=Math.PI/180;return [Math.sin(y)*Math.cos(p),Math.sin(p),-Math.cos(y)*Math.cos(p)]}
function rayEnd(h,r,z){if(z){const c=[z.x,z.y,z.d],t=c.reduce((s,v,i)=>s+(v-h[i])*r[i],0);if(t>0)return h.map((v,i)=>v+r[i]*t)}  // 보는 구역 중심에 가장 가까운 점까지
 let t=r[2]<-1e-3?-h[2]/r[2]:300;t=Math.min(Math.max(t,30),400);return h.map((v,i)=>v+r[i]*t)}
function tabs(){DATA.forEach((s,i)=>{const b=document.createElement("button");b.className="tab";b.textContent=s.title;b.onclick=()=>load(i);$("tabs").appendChild(b)})}
function load(i){
 S=DATA[i];[...$("tabs").children].forEach((b,j)=>b.classList.toggle("on",i==j));
 F=S.tl.frames;zi={};S.zones.forEach((z,k)=>zi[z.name]=k);
 cum=[];let acc=Object.fromEntries(S.zones.map(z=>[z.name,0]));
 F.forEach((f,k)=>{if(k>0&&f.look&&F[k-1].box)acc[f.look]+=f.t-F[k-1].t;cum.push({...acc})});
 const tr=[{type:"scatter3d",mode:"markers",x:S.pts.x,y:S.pts.y,z:S.pts.z,marker:{size:1.7,color:S.pts.c,opacity:.6},hoverinfo:"skip"}];
 S.zones.forEach(z=>{const x0=z.x-z.w/2,x1=z.x+z.w/2,y0=z.y-z.h/2,y1=z.y+z.h/2;
  tr.push({type:"mesh3d",x:[x0,x1,x1,x0],y:[z.d,z.d,z.d,z.d],z:[y0,y0,y1,y1],i:[0,0],j:[1,2],k:[2,3],color:rgb(z.color),opacity:.2,hoverinfo:"name",name:z.name,flatshading:true});
  tr.push({type:"scatter3d",mode:"lines",x:[x0,x1,x1,x0,x0],y:[z.d,z.d,z.d,z.d,z.d],z:[y0,y0,y1,y1,y0],line:{color:rgb(z.color),width:3},hoverinfo:"skip"});
  tr.push({type:"scatter3d",mode:"text",x:[z.x],y:[z.d],z:[y1+7],text:["<b>"+z.name+"</b>"],textfont:{size:15,color:rgb(z.color)},hoverinfo:"skip"})});
 tr.push({type:"scatter3d",mode:"markers+text",x:[0],y:[0],z:[0],text:["정면 카메라"],textposition:"bottom center",textfont:{color:"#fff",size:11},marker:{size:6,color:"#fff",symbol:"diamond"},hoverinfo:"skip"});
 base=tr.length;
 tr.push({type:"scatter3d",mode:"lines",x:[0,0],y:[0,0],z:[0,0],line:{color:"#aaa",width:10},hoverinfo:"skip"});            // 시선
 tr.push({type:"scatter3d",mode:"lines",x:[0,0],y:[0,0],z:[0,0],line:{color:"rgba(200,200,200,.45)",width:6},hoverinfo:"skip"}); // 몸
 tr.push({type:"scatter3d",mode:"markers+text",x:[0],y:[0],z:[0],text:["방문객"],textposition:"top center",textfont:{color:"#fff",size:13},marker:{size:11,color:"#aaa",line:{color:"#fff",width:2}},hoverinfo:"skip"});
 tr.push({type:"scatter3d",mode:"markers",x:[0],y:[0],z:[0],marker:{size:10,color:"#aaa",symbol:"circle-open"},hoverinfo:"skip"});
 const ax={color:"#8b949e",gridcolor:"#1c2128",backgroundcolor:"#07090d",zerolinecolor:"#30363d"};
 Plotly.newPlot("plot",tr,{paper_bgcolor:"#0d1117",margin:{l:0,r:0,t:0,b:0},showlegend:false,uirevision:"k",
  scene:{aspectmode:"data",bgcolor:"#07090d",xaxis:{...ax,title:"X 방문객 오른쪽(cm)"},yaxis:{...ax,title:"D 방문객 쪽(cm)",autorange:"reversed"},
  zaxis:{...ax,title:"Y 위(cm)"},camera:{eye:{x:.55,y:-1.7,z:.65},up:{x:0,y:0,z:1}}}},{displayModeBar:false,responsive:true});
 // 타임라인
 const tl=$("tl");tl.querySelectorAll(".seg").forEach(e=>e.remove());const D=S.tl.duration;
 F.forEach((f,k)=>{if(!f.look)return;const t1=k+1<F.length?F[k+1].t:D,e=document.createElement("div");e.className="seg";
  e.style.left=(f.t/D*100)+"%";e.style.width=((t1-f.t)/D*100+.05)+"%";e.style.background=rgb(S.zones[zi[f.look]].color,.9);tl.insertBefore(e,$("ph"))});
 $("lg").innerHTML=S.zones.map(z=>`<span><b style="background:${rgb(z.color)}"></b>${z.name}</span>`).join("")+'<span><b style="background:#30363d"></b>구역 밖</span>';
 const f0=F.find(f=>f.head)||{};const dist=f0.head?Math.round(Math.hypot(...f0.head)):"-";
 $("chips").innerHTML=[`카메라 화각 <b>${S.tl.hfov}°</b> (MoGe-2 추정)`,`구역 <b>${S.zones.length}개</b> (3D 계산)`,`점지도 <b>${S.pts.x.length.toLocaleString()}점</b>`,
  `분석 <b>${S.tl.fps}장/초</b> × ${S.tl.duration}s`,`<span id="live"></span>`].map(s=>`<span class="chip">${s}</span>`).join("");
 vid.src=S.video;vid.play().catch(()=>{});lastIdx=-1;
}
function idxAt(t){let lo=0,hi=F.length-1;while(lo<hi){const m=(lo+hi+1)>>1;if(F[m].t<=t)lo=m;else hi=m-1}return lo}
function update(){
 if(!S||!F.length)return;const t=vid.currentTime,k=idxAt(t);$("tm").textContent=t.toFixed(1)+"s";$("ph").style.left=(t/S.tl.duration*100)+"%";
 drawOverlay(F[k]);if(k===lastIdx)return;lastIdx=k;const f=F[k];
 const z=f.look!=null?S.zones[zi[f.look]]:null,col=z?rgb(z.color):"#9aa0a6";
 // 3D
 const op=S.zones.map(q=>q===z?.8:.18),lw=S.zones.map(q=>q===z?9:3);
 Plotly.restyle("plot",{opacity:op},S.zones.map((_,j)=>1+3*j));Plotly.restyle("plot",{"line.width":lw},S.zones.map((_,j)=>2+3*j));
 if(f.head){const h=f.head,r=rayFrom(f.yaw,f.pitch),e=rayEnd(h,r,z);
  Plotly.restyle("plot",{x:[[h[0],e[0]],[h[0],h[0]],[h[0]],[e[0]]],y:[[h[2],e[2]],[h[2],h[2]],[h[2]],[e[2]]],z:[[h[1],e[1]],[h[1],h[1]-140],[h[1]],[e[1]]]},[base,base+1,base+2,base+3]);
  Plotly.restyle("plot",{"line.color":col},[base]);Plotly.restyle("plot",{"marker.color":col},[base+2]);
  Plotly.restyle("plot",{"marker.color":z?col:"rgba(0,0,0,0)"},[base+3]);
  $("live").innerHTML=`거리 <b>${Math.round(Math.hypot(...h))}cm</b> · 좌우 <b>${f.yaw>0?"+":""}${f.yaw}°</b> · 위아래 <b>${f.pitch>0?"+":""}${f.pitch}°</b>`}
 // 카드
 let run=0;if(z){for(let j=k;j>=0&&F[j].look===f.look;j--)run=f.t-F[j].t+(F[1]?F[1].t-F[0].t:0)}
 const card=$("card");card.style.borderColor=z?col:"#21262d";card.style.boxShadow=z?`0 0 32px ${rgb(z.color,.55)}`:"none";
 card.innerHTML=!f.box?'<div class="none">얼굴이 안 보임</div>':!z?`<div class="none">어느 구역도 보고 있지 않음<br><span style="font-size:13px">가장 가까운 구역까지 ${Math.max(0,f.off).toFixed(0)}° 벗어남</span></div>`:
  `<div class="who">방문객이 지금 보는 곳 · ${run.toFixed(1)}초째</div><div class="zn" style="color:${col}">${z.name}</div>${z.img?`<img src="${z.img}">`:""}`;
 // 누적
 const c=cum[k],mx=Math.max(1,...Object.values(cum[cum.length-1]));
 $("bars").innerHTML='<div style="font-size:13px;color:#8b949e;margin-bottom:4px">구역별 누적 응시 시간</div>'+S.zones.map(q=>`<div class="bar"><b style="color:${rgb(q.color)}">${q.name}</b><i style="width:${c[q.name]/mx*100}%;background:${rgb(q.color)}"></i><span>${c[q.name].toFixed(1)}s</span></div>`).join("");
}
function drawOverlay(f){
 const r=vid.getBoundingClientRect();ov.width=r.width*devicePixelRatio;ov.height=r.height*devicePixelRatio;ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);
 ctx.clearRect(0,0,r.width,r.height);if(!f||!f.box||!vid.videoWidth)return;
 const s=Math.min(r.width/vid.videoWidth,r.height/vid.videoHeight),vw=vid.videoWidth*s,vh=vid.videoHeight*s,ox=(r.width-vw)/2,oy=(r.height-vh)/2;
 const [a,b,c,d]=f.box,x0=ox+a*vw,y0=oy+b*vh,x1=ox+c*vw,y1=oy+d*vh,cx=(x0+x1)/2,cy=(y0+y1)/2,L=(x1-x0)*1.6;
 const z=f.look!=null?S.zones[zi[f.look]]:null,col=z?rgb(z.color):"#c9d1d9";
 ctx.lineWidth=3;ctx.strokeStyle=col;ctx.strokeRect(x0,y0,x1-x0,y1-y0);
 const ex=cx+f.arrow[0]*L,ey=cy+f.arrow[1]*L,ang=Math.atan2(ey-cy,ex-cx);
 ctx.lineWidth=4;ctx.beginPath();ctx.moveTo(cx,cy);ctx.lineTo(ex,ey);ctx.stroke();
 ctx.fillStyle=col;ctx.beginPath();ctx.moveTo(ex,ey);ctx.lineTo(ex-14*Math.cos(ang-.45),ey-14*Math.sin(ang-.45));ctx.lineTo(ex-14*Math.cos(ang+.45),ey-14*Math.sin(ang+.45));ctx.fill();
 const t=z?`→ ${z.name}`:"구역 밖";ctx.font="bold 15px Malgun Gothic,sans-serif";const w=ctx.measureText(t).width+14;
 ctx.fillStyle="rgba(0,0,0,.65)";ctx.fillRect(x0,y0-26,w,22);ctx.fillStyle=col;ctx.fillText(t,x0+7,y0-10);
}
$("tl").onclick=e=>{const r=$("tl").getBoundingClientRect();vid.currentTime=(e.clientX-r.left)/r.width*S.tl.duration};
$("pp").onclick=()=>{if(vid.paused){vid.play();$("pp").textContent="⏸ 일시정지"}else{vid.pause();$("pp").textContent="▶ 재생"}};
(function loop(){update();requestAnimationFrame(loop)})();
tabs();load(0);
</script></body></html>"""


def build(scenes, plotly_js, out):
    data = [scene_data(*s) for s in scenes]
    html = HTML.replace("__PLOTLY__", Path(plotly_js).read_text(encoding="utf-8")).replace("__DATA__", json.dumps(data, ensure_ascii=False))
    Path(out).write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", nargs=4, action="append", metavar=("제목", "장면폴더", "영상", "타임라인"), required=True)
    ap.add_argument("--plotly", required=True, help="plotly.min.js 경로 (오프라인 동작용으로 페이지에 넣음)")
    ap.add_argument("--out", default="demo.html")
    a = ap.parse_args()
    print("만듦:", build(a.scene, a.plotly, a.out))
