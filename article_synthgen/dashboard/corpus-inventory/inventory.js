'use strict';

const el = id => document.getElementById(id);
const whole = new Intl.NumberFormat('en-US', {maximumFractionDigits: 0});
const exact = new Intl.NumberFormat('en-US', {maximumFractionDigits: 2});
const names = {acx_guest:'ACX guest essays', ai_futures:'AI Futures', ai_impacts:'AI Impacts', alignment_forum:'Alignment Forum', anthropic:'Anthropic', apollo_research:'Apollo Research', arc:'ARC', deepmind:'DeepMind', epoch_ai:'Epoch AI', hpmor:'HPMOR', lesswrong:'LessWrong', metr:'METR', miri:'MIRI', openai:'OpenAI', scott_acx:'Scott Alexander · ACX', scott_lesswrong:'Scott Alexander · LessWrong', scott_squid314:'Scott Alexander · Squid314', scott_ssc:'Scott Alexander · SSC', zvi_ai:'Zvi on AI'};
const sourceName = key => names[key] || key.split('_').map(x=>x[0].toUpperCase()+x.slice(1)).join(' ');
const div = (tag, text, cls) => {const node=document.createElement(tag); if(text!==undefined)node.textContent=text; if(cls)node.className=cls; return node;};
const sources = new Map();
let buckets=[], previousPick, modelMenu;
let activeMetric='records', activeRequest, sequence=0, run, liveTimer;
const metrics = [
  ['records','Number of records','Records per source'],
  ['total','Total tokens','Estimated tokens per source'],
  ['average','Average record length','Estimated tokens per record']
];

function tokens(s) {return (s.article_chars + (el('comments-toggle').checked ? s.comment_chars : 0))/4;}
function metric(s,key) {return key==='records' ? s.records : key==='total' ? tokens(s) : tokens(s)/s.records;}
function renderCharts() {
  const data=[...sources.values()];
  el('sources-count').textContent=whole.format(data.length);
  el('records-count').textContent=whole.format(data.reduce((sum,s)=>sum+s.records,0));
  el('tokens-count').textContent=whole.format(data.reduce((sum,s)=>sum+tokens(s),0));
  el('method').textContent='Token estimates use one token per four characters of '+(el('comments-toggle').checked?'title, body and comment text.':'title and body text.');
  const charts=metrics.map(([key,label,unit])=>{
    const figure=div('figure');figure.dataset.metric=key;figure.classList.toggle('active',key===activeMetric);
    figure.append(div('figcaption',label),div('p',unit,'unit'));
    const list=div('ol',undefined,'chart-list');
    const sorted=[...data].sort((a,b)=>metric(b,key)-metric(a,key) || a.source.localeCompare(b.source));
    const max=metric(sorted[0],key);
    for(const s of sorted){
      const value=metric(s,key), name=sourceName(s.source);
      const item=div('li'), line=div('div',undefined,'bar-line');
      line.append(div('span',name),div('strong',whole.format(value)));
      item.title=name+' · '+exact.format(value)+' '+unit.toLowerCase();
      const track=div('div',undefined,'track'), bar=div('div',undefined,'fill');
      bar.style.width=(max ? 100*value/max : 0)+'%';
      track.setAttribute('aria-hidden','true');track.append(bar);item.append(line,track);list.append(item);
    }
    figure.append(list);return figure;
  });
  el('plots').replaceChildren(...charts);
}
const viewIds=['progress','charts','generated','samples'];
function showView(){
  const hash=location.hash.slice(1);
  const id=viewIds.includes(hash)?hash:'progress';
  viewIds.forEach(k=>el(k).hidden=k!==id);
  document.querySelectorAll('[data-view]').forEach(a=>{
    if(a.dataset.view===id)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
  });
}
function cell(tr,value,header=false){tr.append(div(header?'th':'td',String(value)));}
function outputStats(group,k){
  const {count,chars}=group[k], tokens=chars/4;
  return {count,tokens,average:count?tokens/count:0};
}
function filteredBuckets(){
  const source=el('source').value, kind=el('kind').value;
  return buckets.filter(b=>(!source||b.source===source)&&b.kind===kind);
}
function updatePool(){
  const possible=filteredBuckets(), byModel=new Map();
  for(const b of possible)byModel.set(b.model,(byModel.get(b.model)||0)+b.count);
  const choices=[...byModel.entries()].sort(([a],[b])=>a.localeCompare(b));
  const signature=JSON.stringify(choices);
  if(signature!==modelMenu){
    const select=el('model'), selected=select.value;
    select.replaceChildren(new Option('All models',''), ...choices.map(([model,count])=>new Option(model+' ('+whole.format(count)+')',model)));
    if(byModel.has(selected))select.value=selected;
    modelMenu=signature;
  }
  const n=possible.reduce((sum,b)=>sum+(!el('model').value||b.model===el('model').value?b.count:0),0);
  el('pool').textContent=whole.format(n)+' completed '+(n===1?'output':'outputs');
  el('draw').disabled=!n||Boolean(activeRequest);
}
function renderRun(){
  let target=0,done=0,articleTokens=0,dialogueTokens=0,articleCount=0;
  const progress=[],stats=[];
  const kinds = run.kinds || ['article','dialogue'];
  for(const [key,group] of Object.entries(run.sources).sort((a,b)=>sourceName(a[0]).localeCompare(sourceName(b[0])))){
    const a=outputStats(group,'article'),d=outputStats(group,'dialogue');
    const goals = group.targets || Object.fromEntries(kinds.map(k=>[k,group.target]));
    target+=Object.values(goals).reduce((a,b)=>a+b,0);done+=a.count+d.count;articleCount+=a.count;articleTokens+=a.tokens;dialogueTokens+=d.tokens;
    const pr=div('tr'),sr=div('tr');cell(pr,sourceName(key),true);cell(sr,sourceName(key),true);
    [a,d].forEach((s,i)=>{const kind=i===0?'article':'dialogue';cell(pr,kind in goals?s.count+' / '+goals[kind]:'—');[s.count,s.tokens,s.average].forEach(v=>cell(sr,whole.format(v)));});
    progress.push(pr);stats.push(sr);
  }
  el('progress-rows').replaceChildren(...progress);el('output-rows').replaceChildren(...stats);
  el('run-state').textContent=run.stateLabel || run.state;el('progress-text').textContent=whole.format(done)+' of '+whole.format(target)+' outputs';
  el('overall-bar').max=target||1;el('overall-bar').value=done;
  el('run-percent').textContent=(target?100*done/target:0).toFixed(1)+'%';
  el('run-detail').textContent=articleCount+' articles · '+(done-articleCount)+' SFT dialogues · '+run.model+' · Updated '+new Date(run.updated*1000).toLocaleString()+(run.failed?' · '+whole.format(run.failed)+' failed requests':'');
  el('output-count').textContent=whole.format(done);el('article-tokens').textContent=whole.format(articleTokens);el('dialogue-tokens').textContent=whole.format(dialogueTokens);updatePool();
}
function loadCatalog(catalog){
  const groups={}, models=new Map(), progress=catalog.progress;
  const groupFor=source=>groups[source]??={article:{count:0,chars:0},dialogue:{count:0,chars:0},targets:{}};
  for(const [source,target] of Object.entries(progress.targets))groupFor(source).targets.article=target;
  buckets=Object.entries(catalog.buckets).map(([key,b])=>({...b,key}));
  for(const b of buckets){
    const g=groupFor(b.source);
    g[b.kind].count+=b.count;g[b.kind].chars+=b.chars;
    const k=JSON.stringify([b.model,b.reasoning]);
    if(!models.has(k))models.set(k,{model:b.model,reasoning:b.reasoning,article:0,dialogue:0});
    models.get(k)[b.kind]+=b.count;
  }
  for(const g of Object.values(groups))g.targets.dialogue=g.dialogue.count;
  const rows=[...models.values()].sort((a,b)=>a.model.localeCompare(b.model)||a.reasoning.localeCompare(b.reasoning)).map(m=>{
    const tr=div('tr');cell(tr,m.model,true);cell(tr,m.reasoning);
    cell(tr,whole.format(m.article));cell(tr,whole.format(m.dialogue));return tr;
  });
  el('model-rows').replaceChildren(...rows);
  run={sources:groups,state:progress.state,model:progress.model,failed:progress.failed,
       updated:catalog.updated,pageSize:catalog.page_size};
}
async function refresh(){
  clearTimeout(liveTimer);
  try{
    const resp=await fetch('generated/viewer/catalog.json',{cache:'no-store'});
    if(!resp.ok)throw Error();
    loadCatalog(await resp.json());renderRun();el('init-error').hidden=true;
  }catch{
    el('init-error').textContent='Generation data is currently unavailable.';el('init-error').hidden=false;
  }
  if(!document.hidden)liveTimer=setTimeout(refresh,12000);
}
function resetSample(){
  sequence++;activeRequest?.abort();activeRequest=null;el('reader').hidden=true;el('sample-status').textContent='';updatePool();
}
function chooseSample(pool, previous, random=Math.random){
  const total=pool.reduce((sum,b)=>sum+b.count,0);
  if(!total)return null;
  let skip=-1, offset=0;
  for(const b of pool){
    if(total>1 && previous?.key===b.key && previous.index<b.count)skip=offset+previous.index;
    offset+=b.count;
  }
  let selected=Math.floor(random()*(total-(skip>=0?1:0)));
  if(skip>=0 && selected>=skip)selected++;
  for(const bucket of pool){
    if(selected<bucket.count)return {bucket,index:selected};
    selected-=bucket.count;
  }
}
function renderSample(r, mode){
  const input=JSON.parse(r.user_input);
  el('article-title').textContent=r.title;el('sample-source').textContent=sourceName(r.source)+' · '+(r.kind==='article'?'Article':'SFT dialogue')+' · Sample '+r.rank;
  el('article-info').textContent=r.model+' · Reasoning '+mode+' · Record '+r.record_id+' · Generation '+r.generation_idx+(r.body_span?.[1]<r.raw_body_chars?' · Excerpt of '+whole.format(r.raw_body_chars)+' characters':'');
  el('system-text').textContent=r.system_prompt;el('input-title').textContent=input.title;el('input-body').textContent=input.body;
  const comments=el('input-comments');comments.replaceChildren();
  (input.comments||[]).forEach((v,i)=>comments.append(div('h4','Comment '+(i+1)),div('div',typeof v==='string'?v:v.text,'comment-text')));
  el('exact-input').textContent=r.user_input;el('exact-output').textContent=r.model_output;
  const article=r.kind==='article';
  el('result-text').textContent=article?r.text:'';el('result-text').hidden=!article;
  el('turn-list').replaceChildren(...(r.messages||[]).map(m=>div('li',m.content)));
  el('turn-list').hidden=article;
  el('reader').querySelectorAll('details').forEach(d=>d.open=false);el('reader').hidden=false;
}
async function drawSample(){
  const model=el('model').value, choice=chooseSample(filteredBuckets().filter(b=>!model||b.model===model),previousPick);
  if(!choice)return;
  const {bucket:b,index}=choice, id=++sequence;
  activeRequest?.abort();activeRequest=new AbortController();updatePool();el('sample-status').textContent='Loading sample…';
  try{
    const options={signal:activeRequest.signal}, page=Math.floor(index/run.pageSize);
    const visible=Math.min(run.pageSize,b.count-page*run.pageSize);
    const ranks=await fetch('generated/viewer/pages/'+b.key+'-'+page+'.json?n='+visible,options);
    if(!ranks.ok)throw Error();
    const rank=(await ranks.json())[index%run.pageSize];
    if(!Number.isInteger(rank))throw Error();
    const resp=await fetch('generated/samples/'+encodeURIComponent(b.source)+'/'+b.kind+'/'+rank+'.json',options);
    if(!resp.ok)throw Error();const r=await resp.json();if(id!==sequence)return;
    if(r.rank!==rank||r.source!==b.source||r.kind!==b.kind||r.model!==b.model)throw Error();
    renderSample(r,b.reasoning);previousPick={key:b.key,index};el('sample-status').textContent='';
  }catch{if(id===sequence)el('sample-status').textContent='Sample unavailable. Please draw again.';}
  finally{if(id===sequence){activeRequest=null;updatePool();}}
}
el('source').onchange=resetSample;el('kind').onchange=resetSample;el('model').onchange=resetSample;el('draw').onclick=drawSample;
el('comments-toggle').onchange=()=>{if(sources.size)renderCharts();};
document.querySelectorAll('.mobile-choices button').forEach(btn=>btn.onclick=()=>{
  activeMetric=btn.dataset.metric;
  document.querySelectorAll('.mobile-choices button').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
  document.querySelectorAll('figure').forEach(f=>f.classList.toggle('active',f.dataset.metric===activeMetric));
});
window.addEventListener('hashchange',showView);showView();
document.addEventListener('visibilitychange',()=>{if(document.hidden)clearTimeout(liveTimer);else refresh();});
(async()=>{
  try{
    const response=await fetch('inventory.json');if(!response.ok)throw Error();
    for(const s of await response.json())sources.set(s.source,s);
    for(const s of [...sources.values()].sort((a,b)=>sourceName(a.source).localeCompare(sourceName(b.source))))el('source').add(new Option(sourceName(s.source),s.source));
    el('source').value='';renderCharts();await refresh();
  }catch{el('init-error').hidden=false;el('init-error').textContent='Could not load the corpus inventory. Reload to retry.';}
})();
