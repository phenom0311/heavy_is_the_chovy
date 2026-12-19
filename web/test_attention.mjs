import {test} from 'node:test';
import assert from 'node:assert/strict';
import {locations,durations} from './attention.js';

test('포스터의 실제 좌표를 유지하고 바깥 응시점은 가장자리로 당기지 않는다',()=>{
  const panel={x:4,y:-50,w:80,h:120};
  const hits=[[-36,10],[4,-50],[-36,-110],[44,-110],[-37,-110],[4,-111]].map(p=>({p}));
  assert.deepEqual(locations(panel,hits),[[0,0],[.5,.5],[0,1],[1,1]]);
  assert.equal(locations(panel,Array(480).fill(hits[0])).length,450);
});

test('누적 응시 비율은 화면에 표시한 구역을 기준으로 계산',()=>{
  const areas=[{name:'left'},{name:'right'},{name:'middle'}];
  assert.deepEqual(durations(areas,{left:2,right:6,other:3}),{total:8,values:[2,6,0],shares:[.25,.75,0]});
  assert.deepEqual(durations(areas,{}).shares,[0,0,0]);
});
