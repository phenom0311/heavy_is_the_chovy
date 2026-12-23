// Every displayed claim comes from this session. Recommendations describe future tests.
const names = list => list.map(a=>a.name).join(', ');
const lines = list => list.join('\n');

function checks(s) {
  const warnings=[];
  if (s.ambiguous) warnings.push('영역명이 중복되어 같은 이름의 기록을 분리할 수 없습니다. 고유한 이름으로 다시 측정하세요.');
  if (s.tracks!==s.visitors) warnings.push('수신한 ID 수와 전체 추적 수가 다릅니다. 개인별 기록이 일부 누락됐을 수 있습니다.');
  if (s.gaps) warnings.push('0.25초를 넘는 수신 공백 '+s.gaps+'곳에서 경로를 분리했습니다.');
  const missing=s.areas.filter(a=>a.missingTimes);
  if (missing.length) warnings.push(names(missing)+'에 누적 시간만 수신한 기록이 있습니다. 첫 시점과 마지막 시점을 추정하지 않았습니다.');
  const mismatch=s.areas.filter(a=>a.difference!==0);
  if (mismatch.length) warnings.push('엔진 합계에서 개인 합계를 뺀 차이\n'+
    lines(mismatch.map(a=>a.name+'  '+(a.difference>0?'+':'')+a.difference+'초'))+
    '\n0.1초 단위 반올림과 프레임 누락을 확인하세요.');
  if (!s.profiles.some(p=>p.episodes.length)) warnings.push('확인된 안정 응시가 없어 이동과 재응시를 해석할 수 없습니다.');
  if (s.engaged<2 || s.seconds<1) warnings.push('관측량이 부족합니다. 다른 시간대에도 같은 조건으로 측정하세요.');
  return warnings;
}

function guidance(s,leaders) {
  if (s.ambiguous || !s.seconds || s.tracks!==s.visitors ||
      s.areas.some(a=>a.missingTimes || Math.abs(a.difference)>.05*(a.observed+1)+.001)) {
    return ['영역별 비교 보류','영역 이름, 카메라 연결과 경계를 점검하고 알려진 순서로 전시물을 바라보며 기록과 대조하세요.'];
  }
  if (s.engaged<2 || s.seconds<1) return ['표본 추가 수집','진열과 문구를 유지하고 같은 길이의 관측을 반복하세요.'];
  if (!s.areas.some(a=>a.stableVisitors)) return ['안정 응시 재측정',
    '짧은 판정과 카메라 흔들림을 구분하기 위해 각 영역 중앙을 일정 시간 바라보며 다시 측정하세요.'];
  const positive=s.areas.filter(a=>a.seconds>0);
  const unobserved=s.areas.filter(a=>!a.seconds);
  if (unobserved.length) return ['미관측 영역 점검',
    names(unobserved)+'의 누적 시간은 0초입니다. 가림이나 영역 설정 오류를 먼저 확인하고 같은 관찰 시간으로 비교하세요.'];
  if (positive.length===1) return ['비교 대상 추가','전시물이 하나여서 순위를 비교할 수 없습니다. 같은 시간 동안 다른 진열안도 측정하세요.'];
  if (leaders.length>1) return ['공동 1위 재확인',
    names(leaders)+'의 응시 시간이 같습니다. 배치를 유지한 채 시간대를 바꿔 공동 순위가 반복되는지 확인하세요.'];
  const pair=s.stableFlows[0];
  if (pair && pair.visitors>=2 && pair.n!==s.stableFlows[1]?.n) {
    return ['연계 안내 실험',pair.from+' → '+pair.to+' 이동이 '+pair.visitors+'개 ID에서 확인됐습니다. '+
      '두 영역의 위치를 유지하고 안내 표지만 번갈아 노출하세요. 첫 영역을 안정적으로 본 ID 중 해당 방향으로 이동한 ID 비율을 비교하세요.'];
  }
  const base=globalThis.BoothReport.buildReport({products:s.areas,stay:null});
  return ['위치 교환 실험',base.recommendations[0].text+
    ' 문구와 조명을 고정하고 비슷한 시간대에 두 배치를 번갈아 운영하세요. 제품별 응시 점유율과 관심 ID 비율을 비교하세요.'];
}

export function visitorText(p) {
  const rows=[p.id+'  ·  총 '+p.total+'초  ·  '+p.items.length+'개 영역',
    '첫 등장 '+p.firstSeen+'초 / 마지막 등장 '+p.lastSeen+'초  ·  영역 응시 프레임 '+p.hitSamples+' / '+p.visibleSamples];
  if (!p.items.length) rows.push('영역을 응시한 기록이 없습니다.');
  for (const x of p.items) {
    rows.push(x.name+'  '+x.seconds+'초 ('+x.share+'%)  ·  '+
      (x.first==null?'시점 미수신':'첫 '+x.first+'초 / 마지막 '+x.last+'초')+
      '  ·  관측 '+x.bouts+'구간 / 안정 '+x.stable+'구간 / 재응시 '+x.returns+'회');
  }
  rows.push('안정 경로  '+(p.stablePath||'확인되지 않음'));
  return lines(rows);
}

export function report(s) {
  const leaders=s.areas.filter(a=>a.rank===1);
  const heading=leaders.length ?
    (leaders.length>1?'공동 1위  ':'최장 응시  ')+names(leaders)+(leaders.length>1?' · 각 ':' · ')+leaders[0].seconds+'초' :
    '누적 응시 시간이 기록되지 않았습니다.';
  const ranked=s.areas.map(a=>lines([
    (a.rank?a.rank+'위':'순위 없음')+'  '+a.name+'  ·  '+a.seconds+'초 ('+a.share+'%)',
    '관심 ID '+a.visitors+'개 · 고정 '+a.fixations+'회 · 응시 ID당 평균 '+
      (a.mean==null?'산출 불가':a.mean+'초')+' · 안정 응시 '+a.stableVisitors+'개 ID · 재응시 '+a.returning+'개 ID'
  ]));
  const stable=s.profiles.filter(p=>p.episodes.length).length;
  const flows=s.stableFlows.map(x=>x.from+' → '+x.to+'  '+x.n+'회 · '+x.visitors+'개 ID');
  const raw=s.transitions.map(x=>x.from+' → '+x.to+'  '+x.n+'회');
  const warnings=checks(s);
  const [topic,advice]=guidance(s,leaders);
  const observed=s.areas.filter(a=>a.stableVisitors>0);
  const maxStable=Math.max(0,...observed.map(a=>a.stableVisitors));
  const reach=maxStable?'안정 응시 ID 수 1위  '+names(observed.filter(a=>a.stableVisitors===maxStable))+
    ' · '+maxStable+'개 ID':'안정 응시 기준을 충족한 ID가 없습니다.';
  return {mode:'규칙 기반',warnings,sections:[
    ['전체 요약','추적 ID '+s.visitors+'개 · 총 응시 '+s.seconds+'초\n'+heading],
    ['방문객 행동','수신 ID '+s.tracks+'개 중 영역 응시 '+s.engaged+'개 · 여러 영역 응시 '+s.multiple+
      '개 · 영역 미응시 '+(s.tracks-s.engaged)+'개 · 안정 응시 '+stable+'개\n'+reach],
    ['전시물별 주목도',lines(ranked)||'등록된 영역이 없습니다.'],
    ['안정 응시 사이의 이동',lines(flows)||'연속해서 확인된 영역 간 이동이 없습니다.'],
    ['엔진이 집계한 이동 · 상위 12개',lines(raw)||'기록된 이동이 없습니다.'],
    ['기록 점검 · '+s.frames+'프레임',lines(warnings)||'ID 수와 영역별 누적 시간이 개인 기록의 합계와 일치합니다.'],
    ['다음 측정 제안 · '+topic,advice],
    ['집계 기준과 한계',lines([
      '관심 ID는 영역별 누적 0.4초 이상입니다. 평균은 개인별 누적 시간이 양수인 ID만 포함합니다.',
      '안정 응시는 영역 안에서 최소 3개 표본과 0.3초 기준을 충족한 구간입니다. 경로의 / 표시는 관측 단절입니다.',
      '재응시는 같은 경로에서 다른 영역을 안정적으로 본 뒤 돌아온 횟수입니다. 엔진 이동과 집계 기준이 다릅니다.',
      'ID 수와 실인원은 다를 수 있습니다. 응시만으로 구매 의도나 배치 효과를 알 수 없습니다.'
    ])]
  ]};
}
