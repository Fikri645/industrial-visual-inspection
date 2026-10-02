const $ = id => document.getElementById(id);
let selected = null, uploaded = null, uploadUrl = null, pendingOnly = true, busy = false, currentInspection = null;
const titles = {inspection:'Inspection station', review:'Review queue', benchmark:'Model benchmark'};
function message(text) { $('notice').textContent=text; $('notice').hidden=!text; }
async function api(url, options) {
  const response=await fetch(url, options);
  if(!response.ok) { let error; try { error=await response.json(); } catch { error={detail:response.statusText}; } throw new Error(typeof error.detail==='string'?error.detail:'Check the input and try again.'); }
  return response.json();
}
function node(tag, text, cls) { const n=document.createElement(tag); if(text!==undefined)n.textContent=text; if(cls)n.className=cls; return n; }
function resetResult() {
  currentInspection=null;
  if(selected)$('original').src='/api/example-image/'+selected;
  else if(uploaded&&uploadUrl)$('original').src=uploadUrl;
  $('overlay').hidden=true; $('overlay-empty').hidden=false; $('decision').textContent='Ready to inspect'; $('decision').className='decision awaiting'; $('decision-copy').textContent='Run the selected model to inspect this image.';
  for(const id of ['score','latency','area'])$(id).textContent='—';
  $('review-current').hidden=true; $('thresholds').textContent='Thresholds are estimated from normal validation images.';
}
function preview(src, source) { $('original').src=src; $('original').hidden=false; $('original-empty').hidden=true; $('image-source').textContent=source; resetResult(); }
async function loadExamples() {
  const category=$('category').value; selected=null; uploaded=null; $('file').value=''; $('file-name').hidden=true;
  const rows=await api('/api/examples?category='+category); if($('category').value!==category)return; $('examples').replaceChildren();
  for(const row of rows) {
    const b=node('button',undefined,'sample'); b.type='button'; b.setAttribute('aria-label',`${row.label}, ${row.illumination}`);
    const img=node('img'); img.src='/api/example-image/'+row.id; img.alt=`${row.category} ${row.label.toLowerCase()} sample`; img.loading='lazy'; b.append(img,node('span',row.label),node('small',row.illumination));
    b.addEventListener('click',()=>{if(busy)return; selected=row.id; uploaded=null; $('file').value=''; $('file-name').hidden=true; document.querySelectorAll('.sample').forEach(e=>e.classList.remove('selected')); b.classList.add('selected'); preview(img.src,`${row.label} · ${row.illumination}`); message('');});
    $('examples').append(b);
  }
  if(rows.length)$('examples').firstChild.click();
}
async function showTab(tab) {
  document.querySelectorAll('.view').forEach(v=>v.hidden=v.id!==tab); document.querySelectorAll('.nav').forEach(b=>{b.classList.toggle('active',b.dataset.tab===tab);b.setAttribute('aria-selected',String(b.dataset.tab===tab));}); $('page-label').textContent=titles[tab]; message('');
  try { if(tab==='review')await loadReviews(); if(tab==='benchmark')await loadBenchmark(); }catch(e){message(e.message);}
}
document.querySelectorAll('.nav').forEach(b=>b.addEventListener('click',()=>showTab(b.dataset.tab)));
$('category').addEventListener('change',()=>loadExamples().catch(e=>message(e.message)));
$('method').addEventListener('change',resetResult);
$('brightness').addEventListener('input',()=>{$('brightness-value').textContent=Number($('brightness').value).toFixed(2)+'×';resetResult();});
$('file').addEventListener('change',()=>{
  const file=$('file').files[0]; if(!file)return;
  if(file.size>15*1024*1024){message('Use an image smaller than 15 MB.');return;}
  uploaded=file; selected=null; document.querySelectorAll('.sample').forEach(e=>e.classList.remove('selected'));
  if(uploadUrl)URL.revokeObjectURL(uploadUrl); uploadUrl=URL.createObjectURL(file); preview(uploadUrl,file.name); $('file-name').textContent=file.name; $('file-name').hidden=false; message('');
});
$('inspect-button').addEventListener('click',async()=>{
  if(!selected&&!uploaded){message('Select a sample or upload an image first.');return;}
  busy=true; $('inspect-button').disabled=true; $('category').disabled=true; $('method').disabled=true; $('brightness').disabled=true; $('file').disabled=true; $('inspect-button').textContent='Inspecting…'; message('');
  try {
    let result;
    if(uploaded){const form=new FormData();form.append('file',uploaded);form.append('category',$('category').value);form.append('method',$('method').value);form.append('brightness',$('brightness').value);result=await api('/api/inspect',{method:'POST',body:form});}
    else result=await api('/api/inspect-example',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({example_id:selected,category:$('category').value,method:$('method').value,brightness:Number($('brightness').value)})});
    $('original').src=result.original; $('overlay').src=result.overlay; $('overlay').hidden=false; $('overlay-empty').hidden=true;
    $('decision').className='decision '+result.decision; $('decision').textContent={pass:'Pass',review:'Needs review',reject:'Reject candidate'}[result.decision];
    $('decision-copy').textContent={pass:'Within the normal validation range. Inspection recorded.',review:'Borderline score. An operator review is queued.',reject:'Above the rejection threshold. Verify the evidence in the review queue.'}[result.decision];
    $('score').textContent=result.score.toFixed(4); $('latency').textContent=result.latency_ms.toFixed(1)+' ms'; $('area').textContent=(result.flagged_area*100).toFixed(1)+'%';
    $('thresholds').textContent=`Pass ≤ ${result.calibration.pass_threshold.toFixed(4)} · reject > ${result.calibration.reject_threshold.toFixed(4)} · ${result.calibration.validation_count} normal validation images`;
    currentInspection={id:result.id,decision:result.decision}; $('review-current').hidden=false; $('review-current').textContent=result.decision==='pass'?'Request operator review →':'Open in review queue →'; await updateQueueCount();
  }catch(e){message(e.message);}finally{busy=false;for(const id of ['inspect-button','category','method','brightness','file'])$(id).disabled=false;$('inspect-button').replaceChildren(document.createTextNode('Run inspection '),node('span','↗'));}
});
$('review-current').addEventListener('click',async()=>{try{if(currentInspection?.decision==='pass')await api('/api/reviews/'+currentInspection.id+'/request',{method:'POST'});await updateQueueCount();await showTab('review');}catch(e){message(e.message);}});
async function updateQueueCount(){const pending=await api('/api/reviews');$('queue-count').textContent=pending.length;}
$('pending-toggle').addEventListener('click',()=>{pendingOnly=true;loadReviews().catch(e=>message(e.message));});
$('history-toggle').addEventListener('click',()=>{pendingOnly=false;loadReviews().catch(e=>message(e.message));});
async function loadReviews(){
  $('pending-toggle').classList.toggle('active',pendingOnly);$('history-toggle').classList.toggle('active',!pendingOnly);
  const rows=await api('/api/reviews?pending='+pendingOnly);$('reviews').replaceChildren();
  if(!rows.length){$('reviews').append(node('div',pendingOnly?'All clear. No inspections awaiting review.':'No inspections recorded yet.','empty'));return;}
  for(const row of rows){
    const card=node('article',undefined,'review-card'), imgs=node('div',undefined,'review-images');
    for(const overlay of [false,true]){const img=node('img');img.src=`/api/review-image/${row.id}?overlay=${overlay}`;img.alt=overlay?'Anomaly overlay':'Original capture';img.loading='lazy';imgs.append(img);}card.append(imgs);
    const h=node('h3',row.category+' / '+row.method);h.append(node('span',row.status,'badge '+row.status));card.append(h,node('p',`Model: ${row.decision} · score ${row.score.toFixed(4)} · brightness ${Number(row.payload.brightness).toFixed(2)}×`),node('p',row.image_name),node('p',new Date(row.created_at).toLocaleString()));
    if(row.status==='pending'){
      const note=node('textarea');note.placeholder='What did you observe? Record your review note.';note.setAttribute('aria-label','Review note');note.maxLength=1000;card.append(note);
      const actions=node('div',undefined,'review-actions');for(const [action,label,cls] of [['accepted','Accept product','accept'],['rejected','Reject product','reject']]){
        const b=node('button',label,'secondary '+cls);b.addEventListener('click',async()=>{if(note.value.trim().length<3){message('Add a review note with at least 3 characters.');note.focus();return;}b.disabled=true;try{await api('/api/reviews/'+row.id,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,note:note.value})});message('');await loadReviews();await updateQueueCount();}catch(e){message(e.message);b.disabled=false;}});actions.append(b);
      }card.append(actions);
    }else if(row.operator_note){card.append(node('p','Operator note: '+row.operator_note));}else if(row.status==='automatic_pass'){const b=node('button','Request operator review','secondary');b.addEventListener('click',async()=>{try{await api('/api/reviews/'+row.id+'/request',{method:'POST'});pendingOnly=true;await loadReviews();await updateQueueCount();}catch(e){message(e.message);}});card.append(b);}$('reviews').append(card);
  }
}
async function loadBenchmark(){
  const rows=await api('/api/benchmark');$('benchmark-rows').replaceChildren();$('benchmark-empty').hidden=rows.length>0;
  for(const row of rows){const tr=node('tr');const vals=[row.category,row.method,row.image_auroc.toFixed(3),row.pixel_ap.toFixed(row.pixel_ap < 0.001 ? 6 : 3),(row.defect_recall*100).toFixed(1)+'%',(row.normal_flag_rate*100).toFixed(1)+'%',row.latency_p50_ms.toFixed(1)+' ms'];for(const value of vals)tr.append(node('td',value));$('benchmark-rows').append(tr);}
}
async function start(){try{const h=await api('/api/health');$('system-status').textContent=h.models.length===9?'All models ready':h.models.length+' models ready';await loadExamples();await updateQueueCount();}catch(e){$('system-status').textContent='Station unavailable';message(e.message);}}
start();
