// Read-only reporting. No model calls or changes to gaze classification/accounting.
(function(root){
  'use strict';
  function buildReport(snapshot){
    const products=snapshot.products.map(p=>({...p,seconds:Number(p.seconds)}))
      .filter(p=>Number.isFinite(p.seconds)&&p.seconds>0).sort((a,b)=>b.seconds-a.seconds);
    const total=products.reduce((sum,p)=>sum+p.seconds,0);
    const result={...snapshot,products:products.map(p=>({...p,share:p.seconds/total*100})),total,summary:[],recommendations:[]};
    if(!products.length) return result;
    const top=products[0],bottom=products[products.length-1];
    const leaders=products.filter(p=>p.seconds.toFixed(1)===top.seconds.toFixed(1));
    const leading=leaders.length===1
      ? `${top.name}의 누적 응시는 ${top.seconds.toFixed(1)}초로, 전체 제품 응시 시간의 ${(top.seconds/total*100).toFixed(1)}%입니다.`
      : `${leaders.map(p=>p.name).join(', ')}의 응시 시간이 표시 기준으로 공동 최다(${top.seconds.toFixed(1)}초)입니다.`;
    const stay=snapshot.stay===null?'현재 방문 체류 기록은 아직 없습니다.':`현재 방문의 마지막 체류 기록은 ${Number(snapshot.stay).toFixed(0)}초입니다.`;
    result.summary=[
      `고객 ID 1의 1인 시연에서 응시가 기록된 영역은 ${products.length}개이며, 제품별 누적 응시의 합계는 ${total.toFixed(1)}초입니다. ${leading}`,
      `${stay} 제품 응시는 현재 분석의 누적값이고, 체류는 현재 또는 마지막 추적 방문 기준입니다. 이 기록은 시선 관측 결과이며 제품 선호나 구매 의도를 확정하지 않습니다.`
    ];
    if(products.length>=2 && top.seconds.toFixed(1)!==bottom.seconds.toFixed(1)){
      result.recommendations.push({text:`${top.name}과 ${bottom.name}의 위치를 교환한 뒤 같은 시간 동안 다시 관찰해 보세요. 위치에 따른 차이가 있는지 비교할 수 있습니다.`,basis:`기록된 영역 중 최다 ${top.seconds.toFixed(1)}초, 최소 ${bottom.seconds.toFixed(1)}초. 위치 변경 효과는 아직 측정하지 않았습니다.`});
      result.recommendations.push({text:`${bottom.name}의 설명 문구나 표시 크기 중 하나만 바꿔 비교해 보세요.`,basis:`${bottom.name}의 기록된 응시 비중은 ${(bottom.seconds/total*100).toFixed(1)}%입니다. 낮은 응시의 원인은 이 데이터만으로 알 수 없습니다.`});
    } else {
      result.recommendations.push({text:products.length===1?'다른 제품도 같은 시간과 조건으로 제시해 비교 기록을 모아보세요.':'제품 위치를 서로 바꾸고 동일한 조건에서 다시 관찰해 보세요.',basis:products.length===1?'현재 응시 기록이 있는 영역이 하나여서 제품 간 비교가 어렵습니다.':'최다·최소 응시 시간이 표시 기준으로 같아 뚜렷한 차이를 설명하기 어렵습니다.'});
    }
    result.recommendations.push({text:'다른 참가자에게도 같은 구성과 관찰 시간을 적용해 결과가 반복되는지 확인해 보세요.',basis:'현재 보고서는 고객 ID 1로 표시하는 1인 시연 기록입니다.'});
    return result;
  }
  function csvCell(value){
    let text=String(value??'');
    // Keep user-editable product names as literal text in spreadsheet applications.
    if(/^[\s\uFEFF]*[=+@-]/u.test(text)||/^[\t\r\n]/u.test(text)) text="'"+text;
    return '"'+text.replace(/"/g,'""')+'"';
  }
  function toCsv(report,exportedAt=new Date().toISOString()){
    if(!report.products.length) throw new Error('다운로드할 응시 기록이 없습니다.');
    const headers=['내보낸시각_UTC','관측갱신시각_UTC','고객ID','구분','항목','영역ID','제품명','값','단위','응시비중_퍼센트','내용','근거_집계범위'];
    const rows=[headers];
    const row=(kind,item,id,name,value,unit,share,text,basis)=>rows.push([exportedAt,report.observedAt,1,kind,item,id,name,value,unit,share,text,basis]);
    row('분석 정보','입력 소스','','','','','',report.source?.type==='file'?'첨부 영상':'웹캠',report.source?.name||'');
    row('관측값','현재 방문 체류','','',report.stay===null?'':Number(report.stay).toFixed(0),'초','','','실시간 관찰의 현재 또는 마지막 추적 방문 기준; 전체 방문 합계가 아님');
    row('관측값','누적 응시 합계','','',report.total.toFixed(1),'초','','','현재 분석의 제품별 누적 응시 합계');
    report.products.forEach(p=>row('관측값','제품별 누적 응시',p.id,p.name,p.seconds.toFixed(1),'초',p.share.toFixed(1),'','현재 분석 누적; 비중 분모는 제품별 누적 응시 합계'));
    report.summary.forEach((text,i)=>row('관측 요약',`요약 ${i+1}`,'','','','','',text,'관측 수치를 규칙 기반으로 문장화'));
    report.recommendations.forEach((r,i)=>row('개선 실험 제안',`제안 ${i+1}`,'','','','','',r.text,r.basis));
    return '\uFEFF'+rows.map(cells=>cells.map(csvCell).join(',')).join('\r\n')+'\r\n';
  }
  root.BoothReport={buildReport,toCsv};
})(globalThis);
