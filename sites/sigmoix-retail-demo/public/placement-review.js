(() => {
  'use strict';
  const video=document.querySelector('#review-video'),panel=document.querySelector('#placement-review');
  const assessment=document.querySelector('#placement-assessment'),list=document.querySelector('#placement-events'),sound=document.querySelector('#placement-sound');
  const notice=document.querySelector('#placement-notice'),form=document.querySelector('#placement-review-form'),saved=document.querySelector('#placement-saved-reviews');
  const dialog=document.querySelector('#placement-clip-dialog'),clip=document.querySelector('#placement-clip'),saveStatus=document.querySelector('#placement-save-status');
  const labels={observed_bag_placement:'Bag placement visible',observed_pocket_placement:'Pocket placement visible',basket_placement:'Basket placement',shelf_return:'Shelf return',empty_hand:'Empty hand / clothing movement',occlusion:'Occluded / cannot see',uncertain:'Uncertain'};
  let generation=0,job=null,events=[],reviews=[],selectedEvent=null,editingId=null,audio=null,lastTime=0;
  const sounded=new Set();
  const node=(tag,text,className='')=>{const e=document.createElement(tag);e.textContent=text;e.className=className;return e;};
  const clock=seconds=>`${Math.floor(seconds/60)}:${(seconds%60).toFixed(1).padStart(4,'0')}`;
  async function api(path,options={}){const r=await fetch(path,{credentials:'same-origin',signal:AbortSignal.timeout(30000),...options});const d=await r.json();if(!r.ok)throw Error(d.error||'The review request failed.');return d;}
  function closeClip(){clip.pause();clip.removeAttribute('src');clip.load();if(dialog.open)dialog.close();}
  function reset(){generation++;job=null;events=[];reviews=[];selectedEvent=null;editingId=null;sounded.clear();panel.hidden=true;list.replaceChildren();saved.replaceChildren();form.hidden=true;notice.hidden=true;sound.checked=false;sound.disabled=true;closeClip();if(audio)audio.suspend().catch(()=>{});}
  function tone(){
    if(!audio||audio.state!=='running')return;
    const oscillator=audio.createOscillator(),gain=audio.createGain();oscillator.connect(gain);gain.connect(audio.destination);oscillator.frequency.value=740;
    gain.gain.setValueAtTime(.0001,audio.currentTime);gain.gain.exponentialRampToValueAtTime(.12,audio.currentTime+.02);gain.gain.exponentialRampToValueAtTime(.0001,audio.currentTime+.23);oscillator.start();oscillator.stop(audio.currentTime+.25);
  }
  async function enableAudio(){const Audio=window.AudioContext||window.webkitAudioContext;if(!Audio)throw Error('This browser does not support review sounds.');audio||=new Audio();await audio.resume();}
  sound.addEventListener('change',async()=>{if(!sound.checked)return;try{await enableAudio();}catch(error){sound.checked=false;assessment.textContent=error.message;}});
  document.querySelector('#placement-test-sound').addEventListener('click',async()=>{try{await enableAudio();tone();notice.textContent='Test sound only. No video event or alert was generated.';notice.hidden=false;}catch(error){assessment.textContent=error.message;}});
  function openForm(event=null,review=null){
    if(!job)return;selectedEvent=event;editingId=review?.id||null;form.hidden=false;saveStatus.textContent='';
    const duration=job.result.video.duration_seconds||job.result.video.frames/24;
    document.querySelector('#placement-form-title').textContent=event?'Review the proposed interaction':'Mark a moment from the recording';
    document.querySelector('#placement-start').value=(review?.start_seconds??Math.max(0,event?event.start_frame/24:video.currentTime-1)).toFixed(2);
    document.querySelector('#placement-end').value=(review?.end_seconds??Math.min(duration,event?event.end_frame/24+.5:video.currentTime+2)).toFixed(2);
    document.querySelector('#placement-verdict').value=review?.verdict||'uncertain';document.querySelector('#placement-notes').value=review?.notes||'';
    if(review)document.querySelector('#placement-reviewer').value=review.reviewer_name;
    form.scrollIntoView({block:'nearest'});document.querySelector('#placement-verdict').focus();
  }
  function renderReviews(){
    saved.replaceChildren();document.querySelector('#placement-export').disabled=!reviews.length;
    if(!reviews.length)return;
    saved.append(node('h4','Saved review notes'));
    for(const review of reviews){const row=node('div','', 'placement-saved-row');row.append(node('p',`${clock(review.start_seconds)}–${clock(review.end_seconds)} · ${labels[review.verdict]||'Uncertain'} · ${review.reviewer_name}`));const edit=node('button','Edit','camera-stop');edit.type='button';edit.addEventListener('click',()=>openForm(events.find(event=>event.id===review.event_id)||null,review));row.append(edit);saved.append(row);}
    saved.append(node('p','Human-entered notes are not independently verified ground truth.','placement-footnote'));
  }
  function renderEvents(){
    list.replaceChildren();const bagCount=events.filter(event=>event.kind==='possible_bag_placement').length;
    assessment.textContent=events.length?`${bagCount} bag review candidate${bagCount===1?'':'s'} · ${events.length-bagCount} uncertain pocket-region interaction${events.length-bagCount===1?'':'s'}`:'No sequence met the review rules. Missed detections and hidden movements are still possible. You can mark a moment for review.';
    sound.disabled=!bagCount;
    for(const event of events){
      const card=node('article','','placement-event');card.dataset.eventId=event.id;
      card.append(node('span',event.kind==='possible_bag_placement'?'NEEDS REVIEW':'UNCERTAIN · POCKET NOT LOCALIZED','small-mono'));
      card.append(node('h4',event.kind==='possible_bag_placement'?'Possible bag placement':'Pocket-region interaction'));
      card.append(node('p',`${clock(event.time_seconds)} · Person track #${event.person_track_id} · ${event.hand} wrist`));
      const detail=document.createElement('details');detail.append(node('summary','Why this moment was proposed'));const evidence=document.createElement('ul');for(const text of event.evidence||[])evidence.append(node('li',text));detail.append(evidence,node('p',event.limitation||'Outcome requires visual review.'));card.append(detail);
      const tools=node('div','','placement-tools');const jump=node('button','Jump to moment','camera-stop');jump.type='button';jump.addEventListener('click',()=>{video.currentTime=Math.max(0,event.contact_frame/24-1);video.scrollIntoView({block:'center'});video.play().catch(()=>{});});tools.append(jump);
      const path=job.files[event.clip_file];if(path){const replay=node('button','Review evidence clip','camera-stop');replay.type='button';replay.addEventListener('click',()=>{video.pause();clip.src=path;document.querySelector('#placement-clip-title').textContent=`Review ${clock(event.time_seconds)} · Person #${event.person_track_id}`;document.querySelector('#placement-download-clip').href=path+'?download=1';dialog.showModal();clip.play().catch(()=>{});});tools.append(replay);}
      const review=node('button','Add review note','camera-stop');review.type='button';review.addEventListener('click',()=>openForm(event,reviews.find(row=>row.event_id===event.id)));tools.append(review);card.append(tools);list.append(card);
    }
  }
  async function load(detail){
    const token=++generation;job=detail.job;const selected=job;events=[];reviews=[];sounded.clear();lastTime=video.currentTime;panel.hidden=false;assessment.textContent='Loading this recording’s interaction review…';sound.checked=false;sound.disabled=true;form.hidden=true;
    try{
      if(selected.files['events.json']){
        const data=await api(selected.files['events.json']);if(token!==generation)return;
        if(data.source_sha256!==selected.result.source_sha256||data.model_signature!==selected.result.model_signature||!Array.isArray(data.events)||data.events.length>20)throw Error('Event data does not match this recording.');
        const duration=selected.result.video.duration_seconds;
        if(data.events.some(e=>!/^event-\d{4}$/.test(e.id)||!['possible_bag_placement','uncertain_pocket_interaction'].includes(e.kind)||!Number.isFinite(e.time_seconds)||e.time_seconds<0||e.time_seconds>duration||!Number.isInteger(e.start_frame)||!Number.isInteger(e.end_frame)||e.start_frame<0||e.end_frame<e.start_frame))throw Error('The event data is invalid.');
        events=data.events;renderEvents();
      }else{assessment.textContent='This older result has no interaction analysis. Run a new analysis to generate review proposals. You can still mark moments manually.';list.replaceChildren();}
      const data=await api(`/api/analysis/jobs/${selected.id}/reviews`);if(token!==generation)return;reviews=data.reviews;renderReviews();
    }catch(error){if(token===generation)assessment.textContent=error.message;}
  }
  video.addEventListener('sigmoix:recorded-sourcechange',reset);
  video.addEventListener('sigmoix:analysis-ready',event=>load(event.detail));
  video.addEventListener('seeking',()=>{lastTime=video.currentTime;});
  video.addEventListener('seeked',()=>{lastTime=video.currentTime;});
  video.addEventListener('timeupdate',()=>{
    const now=video.currentTime,before=lastTime;lastTime=now;
    if(!job||video.dataset.source!=='analysis'||video.paused||video.seeking||now<before||now-before>1.2)return;
    for(const event of events){if(event.kind!=='possible_bag_placement'||event.status!=='needs_review'||event.audible_eligible!==true||sounded.has(event.id)||event.time_seconds<=before||event.time_seconds>now)continue;
      sounded.add(event.id);notice.textContent=`Possible bag placement — review needed · Person #${event.person_track_id} · ${clock(event.time_seconds)}`;notice.hidden=false;if(sound.checked)tone();
    }
  });
  document.querySelector('#placement-mark').addEventListener('click',()=>openForm());
  document.querySelector('#placement-close-form').addEventListener('click',()=>{form.hidden=true;});
  document.querySelector('#placement-close-clip').addEventListener('click',closeClip);dialog.addEventListener('cancel',closeClip);dialog.addEventListener('close',()=>{clip.pause();clip.removeAttribute('src');clip.load();});
  form.addEventListener('submit',async event=>{
    event.preventDefault();if(!job||!form.reportValidity())return;const selected=job,token=generation;const button=document.querySelector('#placement-save');button.disabled=true;saveStatus.textContent='Saving review…';
    const review={id:editingId||crypto.randomUUID(),event_id:selectedEvent?.id||null,start_seconds:Number(document.querySelector('#placement-start').value),end_seconds:Number(document.querySelector('#placement-end').value),verdict:document.querySelector('#placement-verdict').value,reviewer_name:document.querySelector('#placement-reviewer').value,notes:document.querySelector('#placement-notes').value};
    try{await api(`/api/analysis/jobs/${selected.id}/reviews`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(review)});if(token!==generation)return;const result=await api(`/api/analysis/jobs/${selected.id}/reviews`);if(token!==generation)return;reviews=result.reviews;editingId=review.id;renderReviews();saveStatus.textContent='Review saved. Predictions are unchanged.';}
    catch(error){if(token===generation)saveStatus.textContent=error.message;}finally{button.disabled=false;}
  });
  document.querySelector('#placement-export').addEventListener('click',()=>{
    if(!job||!reviews.length)return;const data={schema_version:1,job_id:job.id,source_sha256:job.result.source_sha256,model_signature:job.result.model_signature,video:job.result.video,annotation_origin:'human_entered',independently_verified:false,complete_recording_reviewed:false,reviews};
    const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='sigmoix-event-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  video.addEventListener('play',()=>{if(sound.checked&&audio)audio.resume().catch(()=>{});});
  document.addEventListener('visibilitychange',()=>{if(document.hidden){if(job)video.pause();clip.pause();if(audio)audio.suspend().catch(()=>{});}});
  window.addEventListener('pagehide',()=>{closeClip();audio?.close().catch(()=>{});});
})();
