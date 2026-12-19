import assert from 'node:assert/strict';
import {test} from 'node:test';
import {photoGrid} from './photo-grid.js';

for(const [width,height] of [[720,1280],[1280,720],[640,480],[192,192]]) {
  test(`사진 전체를 덮고 원본 3D 위치 보존 ${width}×${height}`,()=>{
    const step=Math.ceil(Math.max(width,height)/192), uv=[], points=[];
    for(let y=step*3;y<height-step;y+=step) for(let x=0;x<width-step*4;x+=step) {
      if(x>width*.2 && x<width*.6 && y>height*.3 && y<height*.8) continue;
      uv.push((x+.5)/width,1-(y+.5)/height);
      points.push(x,-y,-300-x*.02);
    }
    const src=new Float32Array(points);
    const result=photoGrid(src,new Float32Array(uv));
    assert.ok(result);
    assert.equal(result.xyz.length,3*Math.ceil(width/step)*Math.ceil(height/step));
    let area=0;
    const {uv:tex,faces}=result;
    for(let i=0;i<faces.length;i+=3) {
      const a=2*faces[i],b=2*faces[i+1],c=2*faces[i+2];
      area+=((tex[b]-tex[a])*(tex[c+1]-tex[a+1])-(tex[c]-tex[a])*(tex[b+1]-tex[a+1]))/2;
    }
    assert.ok(Math.abs(area-1)<1e-6);
    assert.ok(result.xyz.every(Number.isFinite));
    for(let i=0;i<src.length;i+=3){
      const k=3*(src[i]/step-src[i+1]/step*Math.ceil(width/step));
      for(let c=0;c<3;c++) assert.equal(result.xyz[k+c], src[i+c]);
    }
    assert.deepEqual(src,new Float32Array(points));
  });
}
test('격자가 아니면 기존 삼각형 유지',()=>{
  assert.equal(photoGrid(new Float32Array(12),new Float32Array([0,0,0,1,.371,.6,1,0])),null);
});
