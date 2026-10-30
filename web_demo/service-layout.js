// Presentation only: retain existing controls and render read-only observation data.
document.addEventListener('DOMContentLoaded', () => {
  const $ = s => document.querySelector(s);
  const main = $('main'), original = main.querySelector('section');
  const originalChildren = [...original.children];
  const card = id => $(id).closest('.card');
  const cards = {areas:card('#aoiList'),people:card('#people'),alerts:card('#alerts'),crm:card('#crm'),validation:card('#valTbl'),totals:card('#totals')};
  const header = $('header');
  const brand = document.createElement('div'); brand.className='service-brand';
  brand.innerHTML='<span>BOOTH ANALYTICS</span>';
  brand.append(header.querySelector('h1')); header.prepend(brand);
  const nav=document.createElement('nav'); nav.className='service-nav';nav.setAttribute('aria-label','화면 메뉴');
  nav.innerHTML='<button type="button" data-page="info" aria-pressed="true">프로젝트 소개</button><button type="button" data-page="live" aria-pressed="false">실시간 관찰</button><button type="button" data-page="customers" aria-pressed="false">고객 기록</button><button type="button" data-page="settings" aria-pressed="false">설정·검증</button>';
  header.insertBefore(nav,header.querySelector('.badge'));
  const heading=document.createElement('div');heading.className='service-heading';
  heading.innerHTML='<div><p class="service-eyebrow">LIVE OBSERVATION</p><h2 id="service-title">실시간 관찰</h2><p id="service-description">정면 웹캠으로 방문객의 시선과 영역별 응시 시간을 확인하세요.</p></div><div class="service-actions"></div>';
  heading.querySelector('.service-actions').append($('#startBtn'));
  const exportButton=document.createElement('button');exportButton.type='button';exportButton.id='exportCsvBtn';exportButton.textContent='분석 결과 CSV';exportButton.disabled=true;exportButton.title='응시 기록이 생기면 다운로드할 수 있습니다.';
  heading.querySelector('.service-actions').prepend(exportButton);
  main.before(heading);
  const camera=document.createElement('section');camera.className='service-camera card';
  camera.innerHTML='<div class="service-card-heading"><h3>시선 추적 화면</h3><span id="sourceBadge">정면 웹캠</span></div>';
  camera.append($('.stage'));
  const cameraSettings=document.createElement('div');cameraSettings.className='service-camera-settings';
  cameraSettings.append($('#srcSel').closest('label'),$('#modeSel').closest('label'));
  camera.append(cameraSettings,$('#filePanel'));
  const caption=document.createElement('p');caption.className='service-caption';caption.textContent='카메라를 켜고 제품 구역을 바라보세요. 기본 시선 방향으로 바로 집계하며, 잘 맞지 않을 때만 시선 보정을 사용하세요.';camera.append(caption);
  camera.querySelector('#srcSel').addEventListener('change',()=>{
    const file=$('#srcSel').value==='file';$('#sourceBadge').textContent=file?'첨부 영상':'정면 웹캠';
    caption.textContent=file?'영상을 첨부한 뒤 상단의 영상 분석 시작을 누르세요. 1배속으로 한 번 분석하며, 끝난 뒤 결과를 CSV로 저장할 수 있습니다.':'카메라를 켜고 제품 구역을 바라보세요. 기본 시선 방향으로 바로 집계하며, 잘 맞지 않을 때만 시선 보정을 사용하세요.';
  });
  const live=document.createElement('section');live.id='service-live';live.className='service-page service-live';
  live.append(cards.totals,cards.people,cards.alerts);
  const customers=document.createElement('section');customers.id='service-customers';customers.className='service-page';customers.hidden=true;
  const profile=document.createElement('div');profile.className='card service-profile';
  profile.innerHTML=`<div class="service-profile-heading"><div class="service-avatar">01</div><div><p class="service-eyebrow">LIVE CUSTOMER RECORD</p><h3>고객 ID 1</h3><p class="service-caption">1인 시연 · 실시간 관찰 연동</p></div><span class="service-record-status" id="customerStatus">관찰 대기</span></div>
    <div class="service-customer-metrics"><div><span>현재 체류</span><strong id="customerStay">0초</strong></div><div><span>누적 응시</span><strong id="customerDwell">0.0초</strong></div></div>
    <div class="service-current-product"><span>지금 바라보는 제품</span><strong id="customerCurrent">관찰 대기</strong></div>
    <p class="service-caption">체류는 실시간 관찰의 현재 방문 기준, 응시는 제품별 누적값입니다. 카메라를 끄면 마지막 기록을 유지합니다.</p>`;
  const interests=document.createElement('div');interests.className='card service-interests';
  interests.innerHTML='<div class="service-card-heading"><h3>제품별 응시 기록</h3><span>자동 갱신</span></div><p class="service-caption">제품으로 판별된 전체 응시 시간 중 각 제품의 비중</p><div id="customerProducts"></div><p class="service-record-note" id="customerSummary">제품을 바라보면 관찰 기록이 여기에 쌓입니다.</p>';
  // Preserve the original scan controls and handlers, but omit manual CRM entry in the one-person demo.
  const insights=document.createElement('div');insights.className='card service-insights';
  insights.innerHTML='<div class="service-card-heading"><h3>관측 인사이트</h3><span>규칙 기반 요약</span></div><div id="insightSummary"><p>응시 기록이 쌓이면 관측 요약을 표시합니다.</p></div><h4>추천 변경사항 · 비교 실험</h4><ol id="insightRecommendations"></ol><p class="service-caption">관측 사실과 개선 제안을 구분합니다. 변경 후 효과는 다시 측정해 확인하세요.</p>';
  cards.crm.hidden=true;customers.append(profile,interests,insights,cards.crm);
  let lastStay=null,lastObservedAt='',latestReport=null;
  const exportStatus=document.createElement('span');exportStatus.className='service-export-status';exportStatus.setAttribute('role','status');heading.querySelector('.service-actions').append(exportStatus);
  exportButton.addEventListener('click',()=>{
    if(!latestReport?.products.length) return;
    const exportedAt=new Date().toISOString(),csv=BoothReport.toCsv(latestReport,exportedAt);
    const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8;'}));
    const link=document.createElement('a');link.href=url;link.download='booth-analysis-'+exportedAt.replace(/[:.]/g,'-')+'.csv';document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),60000);
    exportStatus.textContent='화면의 최신 관측값으로 CSV를 생성했습니다.';
  });
  const renderCustomer=detail=>{
    const person=[...detail.people].sort((a,b)=>Number(b.stay)-Number(a.stay))[0];
    const status=$('#customerStatus');status.textContent=detail.running?(person?'관찰 중':'얼굴 대기'):(detail.source?.type==='file'?'영상 분석 종료':'카메라 꺼짐');status.classList.toggle('is-live',detail.running&&!!person);
    if(person) $('#customerStay').textContent=person.stay+'초';
    if(person) lastStay=person.stay;
    $('#customerCurrent').textContent=detail.running?(person?person.current:'얼굴 대기'):'관찰 종료';
    const products=[...detail.products].sort((a,b)=>b.seconds-a.seconds),total=products.reduce((sum,p)=>sum+p.seconds,0);
    $('#customerDwell').textContent=total.toFixed(1)+'초';
    const rows=products.length?products:['GPUBASE','AgentBase','ModelBase','NADIA-ANE'].map(name=>({name,seconds:0,color:'#c6d3e5'}));
    $('#customerProducts').replaceChildren(...rows.map(p=>{
      const row=document.createElement('div');row.className='service-product-row';
      const heading=document.createElement('div'),name=document.createElement('strong'),value=document.createElement('span');
      const share=total?p.seconds/total*100:0;name.textContent=p.name;value.textContent=p.seconds.toFixed(1)+'초 · '+share.toFixed(1)+'%';heading.append(name,value);
      const track=document.createElement('div');track.className='service-product-track';const fill=document.createElement('div');fill.style.width=share+'%';fill.style.background=p.color;track.append(fill);row.append(heading,track);return row;
    }));
    $('#customerSummary').textContent=total?`가장 오래 본 제품은 ${products[0].name} · ${products[0].seconds.toFixed(1)}초입니다.`:'제품을 바라보면 관찰 기록이 여기에 쌓입니다.';
    latestReport=BoothReport.buildReport({products,stay:lastStay,observedAt:lastObservedAt,source:detail.source});
    exportButton.disabled=!latestReport.products.length;
    exportButton.title=exportButton.disabled?'응시 기록이 생기면 다운로드할 수 있습니다.':'관측 수치·자연어 요약·개선 제안을 CSV로 저장합니다.';
    $('#insightSummary').replaceChildren(...(latestReport.summary.length?latestReport.summary:['응시 기록이 쌓이면 관측 요약을 표시합니다.']).map(text=>{const p=document.createElement('p');p.textContent=text;return p;}));
    $('#insightRecommendations').replaceChildren(...latestReport.recommendations.map(r=>{const li=document.createElement('li');const text=document.createElement('p'),basis=document.createElement('small');text.textContent=r.text;basis.textContent='근거: '+r.basis;li.append(text,basis);return li;}));
  };
  document.addEventListener('booth-observation',event=>{lastObservedAt=new Date().toISOString();renderCustomer(event.detail);});
  document.addEventListener('booth-session-reset',()=>{
    lastStay=null;lastObservedAt='';exportStatus.textContent='';$('#customerStay').textContent='0초';
    renderCustomer({running:false,people:[],products:[]});
  });
  const settings=document.createElement('section');settings.id='service-settings';settings.className='service-page service-settings';settings.hidden=true;
  const group=(title,nodes,open=false)=>{const d=document.createElement('details');d.className='service-group';d.open=open;const summary=document.createElement('summary');summary.textContent=title;d.append(summary,...nodes);return d;};
  const calibrationRow=$('#quadCalBtn').closest('.row');
  const cameraCalibration=document.createElement('div');cameraCalibration.className='row service-camera-calibration';
  cameraCalibration.append($('#quadCalBtn'),$('#mirrorPreview').closest('label'),$('#quadInfo'));caption.before(cameraCalibration);
  const viewRow=$('#blurChk').closest('.row');
  const eyeRow=$('#eyeW').closest('.row');
  const modelRow=$('#modelFile').closest('.row');
  settings.append(group('관심 영역 설정',[cards.areas],true),group('4분할 보정',[calibrationRow],true),group('화면 표시·추적 옵션',[viewRow,eyeRow]),group('정확도 검증',[cards.validation]));
  const spatial=$('#b3dCard');spatial.querySelector('h3').textContent='기존 공간 모드 설정';
  // Keep the canvas and its context alive for the original renderer, but omit the map from the UI.
  $('#map3d').hidden=true;
  settings.append(group('기존 공간 모드 설정',[spatial]));
  const help=originalChildren.filter(n=>n.tagName==='P');
  settings.append(group('모델 로딩·도움말',[modelRow,$('#loadLog'),...help]));
  const info=document.createElement('section');info.id='service-info';info.className='service-page service-info';info.setAttribute('aria-label','프로젝트 소개');
  info.innerHTML=`
    <section class="info-hero" aria-labelledby="info-title">
      <div class="info-hero-copy">
        <p class="info-eyebrow">GLOBAL CONVERGENCE · AI+X HACKATHON</p>
        <h2 id="info-title">무엇을 봤는지,<br><span>얼마나 봤는지.</span></h2>
        <p class="info-lead">부스 시선 레이더는 웹캠으로 시선 방향을 추정하고,<br class="info-wide-break"> 제품별 응시 시간을 기록하는 서비스 데모입니다.</p>
        <div class="info-actions"><button type="button" class="primary" data-open-page="live">데모 체험하기 <span aria-hidden="true">↗</span></button><a href="#service-team">만든 사람들 <span aria-hidden="true">↓</span></a></div>
        <div class="info-hero-tags"><span>정면 웹캠</span><span>실시간 분석</span><span>제품별 응시 기록</span></div>
      </div>
      <div class="info-process" aria-label="서비스 작동 과정">
        <p class="info-eyebrow">FROM GAZE TO RECORD</p>
        <div><span class="info-step">01</span><div><h3>시선을 관찰하고</h3><p>얼굴과 눈의 정보를 바탕으로<br>바라보는 방향을 추정합니다.</p></div></div>
        <div><span class="info-step">02</span><div><h3>제품과 연결하고</h3><p>화면의 네 구역 중 시선이 향한 곳을<br>해당 제품으로 연결합니다.</p></div></div>
        <div><span class="info-step">03</span><div><h3>시간으로 기록합니다</h3><p>제품별 응시 시간과 비중을<br>실시간 관찰과 고객 기록에서 확인합니다.</p></div></div>
      </div>
    </section>
    <section class="info-features" aria-labelledby="info-features-title">
      <div class="info-section-heading"><div><p class="info-eyebrow">THE DEMO</p><h2 id="info-features-title">한 번의 시연으로 확인하세요.</h2></div><p>지금 구현된 기능을 직접 체험할 수 있습니다.</p></div>
      <div class="info-feature-grid">
        <article><span class="info-feature-number">01 / OBSERVE</span><h3>바라보면, 바로 반응</h3><p>네 제품 구역을 바라보며 시선 판별과 응시 시간 누적을 확인하세요. 기본 판별로 바로 시작하고, 보정은 필요할 때 선택합니다.</p></article>
        <article><span class="info-feature-number">02 / FOLLOW</span><h3>시선의 흐름을 한눈에</h3><p>웹캠 화면 하단의 타임라인에서 최근 시선 흐름을 확인하고, 오른쪽 관찰 화면에서 제품별 누적 시간을 비교하세요.</p></article>
        <article><span class="info-feature-number">03 / RECORD</span><h3>관찰에서 고객 기록까지</h3><p>1인 시연의 체류 시간과 제품별 응시 비중이 고객 ID 1의 기록에 자동으로 연결됩니다.</p></article>
      </div>
    </section>
    <section class="info-direction" aria-labelledby="info-direction-title"><p class="info-eyebrow">WHY WE BUILD</p><h2 id="info-direction-title">전시의 반응을 읽고,<br>매장의 진열을 돌아보기 위해.</h2><p>어떤 제품이 시선을 끌고, 어디에 오래 머무는지.<br>이 기록을 전시 콘텐츠와 상품 진열을 검토하는 근거로 활용하고자 합니다. 현재는 정면 웹캠과 화면 속 네 제품 영역으로 그 가능성을 시연합니다.</p></section>
    <section class="info-team" id="service-team" aria-labelledby="info-team-title">
      <div class="info-section-heading"><div><p class="info-eyebrow">MEET THE TEAM</p><h2 id="info-team-title">함께 만든 사람들.</h2></div><p>아이디어 기획부터 AI 튜닝, 웹 개발과 발표까지.</p></div>
      <div class="info-team-grid"></div>
    </section>
    <footer class="info-footer"><span>부스 시선 레이더 <span aria-hidden="true">/</span> 글로벌융합학부 AI+X 해커톤</span><button type="button" data-open-page="live">실시간 데모로 이동 <span aria-hidden="true">↗</span></button></footer>`;
  const team=[
    {name:'정재서',roles:['팀장','아이디어 기획','PPT 제작','발표','무관']},
    {name:'김혜중',roles:['AI 튜닝','오케스트레이터']},
    {name:'주현상',roles:['AI 튜닝','웹사이트 개발','개발 환경 셋팅']},
    {name:'박정민',roles:['아이디어 기획','오브젝트 인식·패널 자동화']}
  ];
  team.forEach(member=>{
    const article=document.createElement('article');article.className='info-team-member';
    // Empty photo slots are intentional. Add each person's image here when provided.
    const photo=document.createElement('div');photo.className='info-team-photo';photo.setAttribute('role','img');photo.setAttribute('aria-label',member.name+' 사진 자리 · 사진 미등록');photo.dataset.member=member.name;
    const bio=document.createElement('div');bio.className='info-team-bio';
    const name=document.createElement('h3');name.textContent=member.name;bio.append(name);
    const roles=document.createElement('div');roles.className='info-team-roles';
    member.roles.forEach(role=>{const tag=document.createElement('span');tag.textContent=role;roles.append(tag);});bio.append(roles);
    if(member.aside){const aside=document.createElement('p');aside.className='info-team-aside';aside.textContent=member.aside;bio.append(aside);}
    article.append(photo,bio);info.querySelector('.info-team-grid').append(article);
  });
  main.replaceChildren(info,camera,live,customers,settings);main.className='service-main';
  renderCustomer({running:false,people:[],products:[]});
  $('#customerStatus').textContent='관찰 대기';$('#customerCurrent').textContent='관찰 대기';
  const titles={live:['실시간 관찰','정면 웹캠으로 방문객의 시선과 영역별 응시 시간을 확인하세요.'],customers:['고객 기록','고객 ID 1의 체류 시간과 제품별 응시 기록을 실시간으로 확인하세요.'],settings:['설정·검증','관심 영역과 보정 설정을 조정하고 기존 검증 기능을 실행하세요.']};
  const showPage=page=>{
    [info,live,customers,settings].forEach(p=>p.hidden=p.id!=='service-'+page);
    const isInfo=page==='info';camera.hidden=isInfo;heading.hidden=isInfo;main.classList.toggle('is-info',isInfo);
    exportButton.hidden=page==='settings';exportStatus.hidden=page==='settings';
    nav.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.page===page)));
    if(!isInfo){$('#service-title').textContent=titles[page][0];$('#service-description').textContent=titles[page][1];}
  };
  nav.querySelectorAll('button').forEach(button=>button.addEventListener('click',()=>showPage(button.dataset.page)));
  info.querySelectorAll('[data-open-page]').forEach(button=>button.addEventListener('click',()=>showPage(button.dataset.openPage)));
  info.querySelector('a[href="#service-team"]').addEventListener('click',event=>{
    event.preventDefault();
    const target=info.querySelector('#service-team');
    if(window.matchMedia('(min-width:761px)').matches) info.scrollTo({top:target.offsetTop});
    else target.scrollIntoView({block:'start'});
  });
  document.body.classList.add('service-layout');
  showPage('info');
});
