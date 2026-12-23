"""Portable trial viewer. No web server required."""
import json

from prompt_diversity import DEST, all_jobs, ORIGINAL

LABELS = {'baseline':'Production', 'novelty':'Ask for novelty', 'structure':'Puzzle structure',
          'menu':'Free choice of genre','objection':'Critique','model':'Toy model',
          'transfer':'Analogy','test':'Empirical test','detail':'Secondary detail',
          'roles':'Rotate genres','questions':'Assign questions','combined':'Questions + genres',
          'planned':'Plan three together','avoid':'Plan with prior titles'}

def read(file):
    return json.loads((DEST/file).read_bytes())

def render():
    sources = {x['key']:x for x in read('inputs.json')}
    pairs = {}
    for j in all_jobs():
        key = j['key']+'_'+j['policy']
        result = read('articles/'+j['id']+'.json')
        pairs.setdefault(key, {})[j['id']] = dict(assignment=j['brief'], text=result.get('text',result['outcome']),
                                                   repeat=j['repeat'], outcome=result['outcome'])
    for key, essays in pairs.items():
        if not (DEST/('review/'+key+'.json')).is_file():
            continue
        r = read('review/'+key+'.json')
        for l,i in r['ids'].items():
            essays[i].update(r['audit'][l])
    planner = read('briefs/rules_planned.json')['request']['messages'][0]['content']
    data = json.dumps(dict(sources=sources, scores=read('summary.json'), pairs=pairs,labels=LABELS,
                           writer=ORIGINAL,planner=planner),
                      ensure_ascii=False).replace('<',r'\u003c')
    (DEST/'compare.html').write_text(TEMPLATE.replace('/*DATA*/',data))

TEMPLATE = """<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen article trials</title>
<style>
body{max-width:1420px;margin:24px auto;padding:0 20px;color:#233230;background:#fafaf6;font:16px/1.45 system-ui}
h1,h2{font-family:Georgia,serif;line-height:1.2}h1{font-size:34px;margin:0}
aside,p{max-width:85ch} aside{color:#485e5a;margin:12px 0}
button,select{padding:8px;font:inherit;max-width:100%;background:white;border:1px solid #a8babb;border-radius:6px}
table{border-collapse:collapse;width:100%;min-width:680px;font-variant-numeric:tabular-nums}
td,th{padding:5px 10px;text-align:right;border-bottom:1px solid #dbe4e0}td:first-child,th:first-child{text-align:left}
tr:hover,tr.on{background:#e0f2ed}tbody tr,summary{cursor:pointer}summary{color:#05705f}
#cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(350px,100%),1fr));gap:15px;margin:14px 0}
article{padding:18px;background:white;border:1px solid #dbe4e0;border-radius:8px;overflow-wrap:anywhere}
.text{white-space:pre-wrap;font:17px/1.55 Georgia,serif}article b{font-size:14px;color:#05705f}
details{margin:12px 0}label{display:inline-block;margin:4px 0}small{color:#546b68}
</style>
<h1>What changes the argument?</h1>
<aside>Qwen4 35B A3B · Three drafts per input and strategy · December 2026</aside>
<p><strong>Planning three assignments together led on this pilot.</strong> Qwen counted 29 useful, distinct arguments in 36 drafts, versus 17 with the production prompt. This is a comparison across six source records. Spot checks found errors the model missed, including mixed study counts and an unsupported author attribution.</p>
<label>Compare <select id="group"><option value="all">All inputs</option><option value="thread">LessWrong with comments</option>
<option value="post">LessWrong post alone</option><option value="research">AI safety research</option></select></label>
<div style="overflow:auto"><table><thead><tr><th>Strategy</th><th>Kept</th><th>Distinct</th><th>Useful &amp; distinct</th><th>Uses comments</th><th>Within trio</th><th>Closest prior</th></tr></thead><tbody id="rows"></tbody></table></div>
<aside>Kept means the draft passed the production validator. Qwen graded shuffled drafts without the prompts. Useful arguments must be substantive and faithful. Each unique argument counts once per trio. These are model estimates. The last two columns measure average vocabulary overlap by TF-IDF cosine, including the closest prior article from the same record. Lower means less shared wording.</aside>
<h2>Read a trio</h2>
<label>Source <select id="source"></select></label> <label>Strategy <select id="strategy"></select></label>
<details><summary>Original input</summary><div class="text" id="original"></div></details>
<details><summary>Writing prompt and planner</summary><p>Each assignment appears just before the final title instruction in the writing prompt.</p><div class="text" id="writer"></div><h3>Plan three together</h3><div class="text" id="planner"></div></details>
<div id="cols"></div>
<script>
const D=/*DATA*/;
const el=id=>document.getElementById(id);
el('writer').textContent=D.writer;el('planner').textContent=D.planner;
const group=el('group'),source=el('source'),strategy=el('strategy');
Object.entries(D.labels).forEach(([id,name])=>strategy.add(new Option(name,id)));
function selectSources(){
 source.replaceChildren();
 Object.entries(D.sources).forEach(([key,r])=>{
  if(group.value=='all'||group.value==r.group)source.add(new Option(r.title+(r.group=='thread'?' · chain '+key.slice(-1):''),key));
 });
 draw();
}
function draw(){
 const stats=D.scores[group.value];
 el('rows').replaceChildren();
 for(const [k,r] of Object.entries(stats).sort((a,b)=>b[1].useful-a[1].useful)){
  let tr=el('rows').insertRow();
  if(strategy.value==k)tr.className='on';
  for(let s of [D.labels[k],r.valid,r.distinct,r.useful,r.thread_n?r.uses_comment+'/'+r.thread_n:'—',(r.cosine/r.pairs).toFixed(3),(r.old_nearest/r.old_n).toFixed(3)])tr.insertCell().textContent=s;
  tr.onclick=()=>{strategy.value=k;draw()};
 }
 const input=JSON.parse(D.sources[source.value].user_input);
 el('original').textContent=[input.title,input.body,...(input.comments||[]).map((c,i)=>'Comment '+(i+1)+'\\n'+c)].join('\\n\\n');
 el('cols').replaceChildren();
 Object.values(D.pairs[source.value+'_'+strategy.value]).sort((a,b)=>a.repeat-b.repeat).forEach(d=>{
  let card=document.createElement('article');
  card.innerHTML='<b></b><p></p><details><summary>Model assessment</summary><aside></aside></details><div class="text"></div>';
  card.querySelector('b').textContent='Draft '+d.repeat+' · '+d.outcome;
  card.querySelector('p').textContent=d.assignment||'Production prompt';
  card.querySelector('aside').textContent=d.claim?d.claim+' '+d.audit:'Unavailable';
  card.querySelector('.text').textContent=d.text;
  el('cols').appendChild(card);
 });
}
group.onchange=selectSources;source.onchange=strategy.onchange=draw;selectSources();
</script>"""

if __name__=='__main__':
    render()
