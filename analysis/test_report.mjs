import test from 'node:test';
import assert from 'node:assert/strict';
import '../web_demo/service-report.js';
import {Session,csv} from './session.mjs';
import {report} from './narrative.mjs';

const session=()=>new Session([{name:'A',i:4},{name:'B',i:6}],'모의');
const p=(id,looking_at,dwell)=>({id,looking_at,dwell,preview:'secret'});
function fixture(b=1) {
  const s=session();
  s.observe([p(5,'A',{A:2}),p(7,'B',{B:b})],50);
  s.observe([p(5,'B',{A:2,B:1})],52);
  return s.snapshot({totals:{A:2,B:b+1},unique_counts:{A:1,B:2},fixations:{A:1,B:2},
    total_visitors:2,transitions:[{from:'A',to:'B',n:1}]});
}
test('빈 세션도 저장 가능',()=>{
  const s=session().snapshot({});
  assert.equal(s.seconds,0);
  assert.equal(csv(s.rows).split('\n').length,1);
  assert.match(report(s).warnings.join(" "),/부족/);
});
test('한 명, 한 전시물 집중, 이탈 후 같은 ID와 새 ID',()=>{
  const s=session();
  s.observe([p(123,'A',{A:1})],100);
  s.observe([],101);
  s.observe([p(123,'A',{A:3})],104);
  const one=s.snapshot({totals:{A:3}});
  assert.deepEqual(one.rows,[[s.id,'V1',4,'A',3,0,4,2,100,'A',0,0,'',3]]);
  assert.equal(one.areas[1].rank,null);
  s.observe([p(222,'B',{B:1})],105);
  assert.equal(s.snapshot({}).tracks,2);
});
test('동시 등장, 개인별 비율과 경로, 공동 순위',()=>{
  const s=fixture();
  assert.deepEqual(s.areas.map(x=>x.rank),[1,1]);
  assert.deepEqual(s.rows.map(x=>x[8]),[66.667,33.333,100]);
  assert.equal(s.rows[0][9],'A → B');
  assert.equal(s.multiple,1);
  assert.equal(s.rows[2][1],'V2');
  assert.equal(s.areas[0].share,50);
  assert.ok(!JSON.stringify(s).includes('secret'));
});
test('경로 12개 초과와 미수신 시점',()=>{
  const s=session();
  for(let i=0;i<16;i++) s.observe([p(1,i%2?'A':'B',{A:1,B:1})],i);
  s.observe([p(2,null,{B:1})],17);
  const data=s.snapshot({});
  assert.equal(data.rows[0][9].split(' → ').length,16);
  assert.equal(data.rows.at(-1)[5],null);
});
test('CSV 수식 및 따옴표 처리',()=>{
  assert.ok(csv([[' =1','a"b']]).endsWith(`"' =1","a""b"`));
});
test('규칙만으로 해석과 실험을 제안한다',()=>{
  const r=report({...fixture(3),areas:fixture(3).areas.map(a=>({...a,stableVisitors:1}))});
  assert.equal(r.mode,'규칙 기반');
  assert.match(r.sections.flat().join(' '),/교환/);
});
import {VisitLog} from '../web/visits.js';

function replay(samples) {
  const s=session(), visits=new VisitLog(null,[]);
  let k=0;
  const dwell={};
  for(const name of samples) {
    if(name==='skip') {k+=6;continue;}
    const hit=name==='off'?null:name;
    if(hit) dwell[hit]=((dwell[hit]||0)*10+1)/10;
    const people=name===null?[]:[{...p(5,hit,{...dwell}),gaze_state:'FIXATION',ang_err:0}];
    visits.observe(people,k/10,.1);
    s.observe(people,k/10,visits);
    k++;
  }
  return s.snapshot({totals:dwell});
}
test('일시적인 B 판정을 안정 경로와 재응시에서 제외',()=>{
  const s=replay([...'AAABAAA']);
  assert.equal(s.profiles[0].stablePath,'A');
  assert.equal(s.rows[0][10],2);
  assert.equal(s.rows[0][11],0);
  assert.equal(s.rows[1][10],0);
  assert.deepEqual(s.stableFlows,[]);
});
test('안정 응시 A→B→A만 재응시로 계산',()=>{
  const s=replay([...'AAABBBAAA']);
  assert.equal(s.profiles[0].stablePath,'A → B → A');
  assert.equal(s.areas[0].returning,1);
  assert.equal(s.rows[0][11],1);
  assert.equal(s.stableFlows.length,2);
  assert.deepEqual(s.profiles[0].episodes.map(x=>[x.first,x.last]),[[0,.2],[.3,.5],[.6,.8]]);
});
test('화면 이탈과 프레임 공백 모두 이동 연결을 끊음',()=>{
  for (const gap of [null,'skip']) {
    const s=replay([...'AAA',gap,...'BBB']);
    assert.equal(s.profiles[0].stablePath,'A / B');
    assert.equal(s.stableFlows.length,0);
    assert.equal(s.gaps,Number(gap==='skip'));
    assert.equal(s.profiles[0].total,.6);
  }
});
test('영역 미응시 ID도 내보내며 구버전 CSV 호환',()=>{
  const s=replay(['off','off']);
  assert.equal(s.profiles[0].items.length,0);
  assert.equal(s.rows[0][1],'V1');
  assert.equal(s.rows[0].length,14);
  assert.equal(csv([],1).split(',').length,10);
  assert.equal(csv(s.rows).split('\r\n')[0].split(',').length,14);
});
test('중복 및 역순 프레임은 재집계하지 않음',()=>{
  const s=session();
  s.observe([p(1,'A',{A:1})],20);
  for(const t of [20,19]) s.observe([p(1,'B',{B:9})],t);
  assert.equal(s.snapshot({}).profiles[0].total,1);
});
test('고정되지 않았거나 경계 밖인 시선은 안정 판정에서 제외',()=>{
  for(const [gaze_state,ang_err] of [['SACCADE',0],['FIXATION',2]]) {
    const s=session(),log=new VisitLog(null,[]);
    for(let i=0;i<6;i++) {
      const people=[{...p(2,'A',{A:.5}),gaze_state,ang_err}];
      log.observe(people,i/10,.1);
      s.observe(people,i/10,log);
    }
    assert.equal(s.snapshot({}).profiles[0].episodes.length,0);
  }
});
test('여러 ID가 반복한 방향의 이동과 배치 제안',()=>{
  const s=session(), log=new VisitLog(null,[]);
  for(let i=0;i<10;i++){
    const people=[1,2].map(id=>({...p(id,i<6?'A':'B',i<6?{A:.6}:{A:.6,B:.4}),gaze_state:'FIXATION',ang_err:0}));
    log.observe(people,i/10,.1);
    s.observe(people,i/10,log);
  }
  const data=s.snapshot({totals:{A:1.2,B:.8}});
  assert.deepEqual(data.stableFlows,[{from:'A',to:'B',n:2,visitors:2}]);
  assert.equal(data.areas[0].mean,.6);
  assert.match(report(data).sections.flat().join(' '),/연계 안내 실험/);
});
test('개인 합계와 엔진 합계가 다르면 차이를 공개하고 비교 보류',()=>{
  const s=session();
  s.observe([p(1,'A',{A:1}),p(2,'B',{B:1})],0);
  const r=report(s.snapshot({totals:{A:4,B:1}}));
  assert.match(r.warnings.join(' '),/\+3초/);
  assert.match(r.sections.flat().join(' '),/비교 보류/);
});
test('입력 시점 누락 시 가짜 시점을 채우지 않는다',()=>{
  const s=session();
  s.observe([p(1,null,{B:2})],2);
  const data=s.snapshot({totals:{B:2}});
  assert.equal(data.rows[0][5],null);
  assert.match(report(data).warnings.join(' '),/누적 시간만/);
});
test('중복 영역명은 별도 전시물로 추정하지 않음',()=>{
  const s=new Session([{name:'A'},{name:'A'}],'모의');
  assert.match(report(s.snapshot({})).warnings.join(' '),/중복/);
});
