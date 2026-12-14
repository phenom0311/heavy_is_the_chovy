import assert from 'node:assert/strict';
import { test } from 'node:test';
import { VisitLog } from './visits.js';

const board={d:0,w:160,h:70,x:0,y:0};
const left={name:'L',x:-50,y:0,w:40,h:50,d:0};
const right={...left,name:'R',x:50};
const make=()=>new VisitLog(board,[left,right]);
const face=(name=null,extra={})=>({
  id:1,visible:true,looking_at:name,ang_err:name?0:5,gaze_state:'FIXATION',
  pos_cm:[0,0,100],ray:[.8,0,-1],...extra
});
function add(log,start,count,people){
  for(let i=start;i<start+count;i++) log.observe(people,i/30,1/30);
}

test('coverage needs stable, separate, visible observations per ID and respects playback time',()=>{
  const log=make();
  add(log,0,8,[face('R')]);
  add(log,8,10,[face('L'),face('R',{id:2})]);
  add(log,18,10,[face('R'),face('L',{id:2,visible:false})]);
  assert.deepEqual(log.sequence(1,15/30),[]);
  assert.deepEqual(log.sequence(1,17/30),['L']);
  assert.deepEqual(log.sequence(1),['L','R']);
  assert.deepEqual(log.sequence(2),['R']);
});

test('edge continuation requires reacquisition and preserves measured results',()=>{
  const log=make();
  add(log,0,10,[face('R')]);
  const out=Object.freeze(face());
  add(log,10,83,[out]);
  add(log,93,8,[face('R')]);
  assert.deepEqual(log.export()[0].estimates,[]);
  add(log,101,1,[face('R')]);
  const gap=log.export()[0].estimates[0];
  assert.ok(Math.abs(gap.to-gap.from-83/30)<1e-6);
  assert.deepEqual(log.sequence(1),['R']);
  assert.equal(out.looking_at,null);
});

test('never fill lost tracks, large jumps, internal edges, competing targets or long gaps',()=>{
  for(const anomaly of [[],[face('L')],[face(null,{id:2})],[face(null,{ang_err:12})],
    [face(null,{visible:false})],[face(null,{ray:[.1,0,-1]})],[face(null,{ray:[.8,.3,-1]})],
    [face(null,{gaze_state:'SACCADE'})],[face(null,{pos_cm:[40,0,100]})],null]){
    const log=make();
    add(log,0,10,[face('R')]);
    add(log,10,10,[face()]);
    if(anomaly) add(log,20,6,anomaly);
    add(log,26,10,[face()]);
    add(log,36,10,[face('R')]);
    add(log,46,93,[face()]);
    add(log,139,10,[face('R')]);
    assert.deepEqual(log.export()[0].estimates,[]);
  }
});

test('sampled uploads keep adjacent 7.5 Hz frames but not a single distant match',()=>{
  const log=make();
  log.observe([face('L')],0,1/7.5);
  log.observe([face('L')],1,1/7.5);
  assert.deepEqual(log.sequence(1),[]);
  log.observe([face('L')],1+1/7.5,1/7.5);
  log.observe([face('L')],1+2/7.5,1/7.5);
  assert.deepEqual(log.sequence(1),['L']);
});

test('live time is based on unique packets, tolerance cannot create coverage',()=>{
  const log=make();
  add(log,0,30,[face('R',{ang_err:.5})]);
  for(let i=0;i<30;i++) log.observe([face('L')],1);
  assert.deepEqual(log.sequence(1),[]);
  for(let i=1;i<=10;i++) log.observe([face('L')],1+i/30);
  assert.deepEqual(log.sequence(1),['L']);
});


test('continuous edge fixation spans include both runs, separate direct and inferred time',()=>{
  const log=make();
  add(log,0,10,[face('R')]);
  add(log,10,20,[face('L')]);
  add(log,30,14,[face('R')]);
  add(log,44,83,[face()]);
  assert.equal(log.continuation(1).pending,true);
  assert.equal(log.continuation(1,2),undefined);
  assert.equal(log.export()[0].spans.length,0);
  add(log,127,10,[face('R')]);
  const span=log.continuation(1,2);
  assert.equal(span.start,1);
  assert.ok(Math.abs(span.end-span.start-107/30)<1e-6);
  assert.ok(Math.abs(span.end-span.start-span.estimated-24/30)<1e-6);
  assert.equal(log.continuation(1,.2),undefined);
  assert.equal(log.continuation(1,span.end),undefined);
  add(log,137,15,[face()]);
  add(log,152,11,[face('R')]);
  const [track]=log.export();
  assert.equal(track.spans.length,1);
  assert.equal(track.estimates.length,2);
  assert.ok(Math.abs(track.spans[0].estimated-98/30)<1e-6);
  add(log,163,1,[]);
  assert.equal(log.continuation(1),undefined);
});


test('moving back across the board ends the hold without awarding the neighbouring target',()=>{
  const mid={...left,name:'middle',x:0};
  const log=new VisitLog(board,[left,mid,right]);
  add(log,0,12,[face('R')]);
  add(log,12,18,[face(null,{ray:[.95,0,-1]})]);
  add(log,30,10,[face(null,{ray:[.77,0,-1]})]);
  add(log,40,14,[face('R',{ray:[.58,0,-1]})]);
  const track=log.export()[0];
  assert.equal(track.shifts.length,1);
  assert.equal(track.shifts[0].toward,'middle');
  assert.ok(track.spans[0].end<=1.1);
  assert.equal(log.movement(1,1.25).toward,'middle');
  assert.equal(log.continuation(1,1.25),undefined);
  assert.deepEqual(log.sequence(1),['R']);
});

test('a single projected spike cannot create a shift',()=>{
  const log=make();
  add(log,0,10,[face('L')]);
  add(log,10,15,[face(null,{ray:[-.8,0,-1]})]);
  add(log,25,1,[face(null,{ray:[-1.5,0,-1]})]);
  add(log,26,6,[face(null,{ray:[-.8,0,-1]})]);
  add(log,32,12,[face('L',{ray:[-.6,0,-1]})]);
  assert.deepEqual(log.export()[0].shifts,[]);
  assert.equal(log.export()[0].spans.length,1);
});
