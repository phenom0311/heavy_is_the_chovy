import assert from 'node:assert/strict';
import { test } from 'node:test';
import { categoryOf, groupAttention } from './categories.js';
import { targetAt } from './magnet.js';

const scene={zones:[
  {name:'A',kind:'작품'}, {name:'B',kind:'작품'}, {name:'C',kind:'설명'},
  {name:'D'}, {name:'CAM1'}, {name:'카메라'}
]};

test('한 분류 안의 두 영역에 응시한 관람객은 한 번만 집계',()=>{
  const tracks=new Map([[1,{dwell:{A:1,B:3,C:1}}],[2,{dwell:{B:1,C:0,unknown:100}}]]);
  const [art,sign,unknown]=groupAttention(scene,{A:1,B:4,C:1,CAM1:42,outside:56},tracks);
  assert.deepEqual([art.name,art.areas,art.seconds,art.visitors,art.top],['작품',2,5,2,'B']);
  assert.equal(sign.visitors,1);
  assert.equal(unknown.name,'미분류');
  assert.equal(unknown.visitors,0);
  assert.ok(Math.abs(art.share-100*5/6)<1e-8);
  assert.equal(groupAttention(scene).length,3);
  assert.equal(groupAttention(scene)[0].share,0);
});

test('기존 게시판과 임의 분류명, 재분류 처리',()=>{
  assert.equal(categoryOf({name:'1'}, {board:{}}),'안내물');
  assert.equal(categoryOf({art:true}, {}),'전시·장식');
  const edited={zones:[{name:'A',kind:'__proto__'}, {name:'B',kind:'복도'}]};
  assert.equal(groupAttention(edited,{A:3})[0].name,'__proto__');
  edited.zones[1].kind='__proto__';
  assert.equal(groupAttention(edited,{A:3,B:5})[0].seconds,8);
});

test('자석은 윤곽 가까이에서만 켜지고 기존 영역을 우선 선택',()=>{
  const path=[[0,0],[100,0],[100,100],[0,100]];
  const item={outline:[path]};
  assert.equal(targetAt({guides:[path]},50,50,8),null);
  assert.equal(targetAt({guides:[path]},109,20,8),null);
  assert.deepEqual(targetAt({guides:[path]},102,20,8).box,{x0:0,y0:0,x1:101,y1:101});
  assert.equal(targetAt({guides:[path],zones:[item]},1,10,8).zone,item);
  assert.equal(targetAt({zones:[item]},50,50,8).zone,item);
});
