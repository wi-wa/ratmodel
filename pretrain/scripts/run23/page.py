#!/usr/bin/env python3
"""page.py <run id> <out folder>: the page of one long run (23 Dec 2026, the December run; the user: "make new
artifact"): training loss (8-step means), held-out loss per source, the samples of every evaluation point side by side,
learning rate, tokens per second and MFU, progress and time left, GPU-hours used against the budget, and markers where
main, cooldown and SFT begin. Reads results/<id>.jsonl (track.py copies it from Olivia), results/<id>.phases.json
(written at launch: the phases, their steps and speed estimates) and results/<id>.gpuh.json (track.py: sacct).
One self-contained index.html (data inline, Chart.js from a CDN)."""
import html, json, os, statistics, sys, time

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results")
rid, out = sys.argv[1], sys.argv[2]
meta = json.load(open(os.path.join(RES, f"{rid}.phases.json")))
try:
    gpuh = json.load(open(os.path.join(RES, f"{rid}.gpuh.json")))
except (OSError, ValueError):
    gpuh = {}
steps, evals, samples, prompts = {}, [], {}, []
try:
    fh = open(os.path.join(RES, f"{rid}.jsonl"))
except OSError:
    fh = []
for line in fh:
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if "loss" in r and "step" in r:
        steps[r["step"]] = r                     # a resumed job repeats steps after its checkpoint: the last copy wins
    elif "eval" in r:
        evals = [e for e in evals if e["step"] != r["eval"]["step"]] + [r["eval"]]
    elif "sample" in r:
        samples[r["sample"]["step"]] = r["sample"]["out"]
    elif "sample_prompts" in r:
        prompts = r["sample_prompts"]["prompts"]
S = sorted(steps)
B = 8                                            # the page's point: the mean of 8 steps
pts = []
for i in range(0, len(S), B):
    g = [steps[s] for s in S[i:i + B]]
    mean = lambda k: (sum(x[k] for x in g if x.get(k) is not None) / max(1, sum(1 for x in g if x.get(k) is not None))) if any(x.get(k) is not None for x in g) else None
    pts.append(dict(s=g[-1]["step"], loss=mean("loss"), mtp=mean("mtp_loss"), lr=g[-1].get("lr"), tps=mean("tok_s"),
                    mfu=mean("mfu"), load=mean("load_max"), idle=max(x.get("idle", 0) for x in g)))
for p in pts:
    for k in ("loss", "mtp", "tps", "mfu", "load"):
        if p[k] is not None:
            p[k] = round(p[k], 5 if k in ("loss", "mtp") else 4)
evals.sort(key=lambda e: e["step"])
ev = [dict(s=e["step"], bpb=e.get("val_bpb"), loss=e.get("val_loss"), sets=e.get("sets", {}), sets_loss=e.get("sets_loss", {})) for e in evals]

# progress and time left
phases = meta["phases"]
total = phases[-1]["end"]
now = S[-1] + 1 if S else phases[0]["start"]
cur = next((p for p in phases if p["start"] <= now < p["end"]), phases[-1])
recent = [steps[s]["sec"] for s in S[-200:] if s >= cur["start"]]
left_s = 0.0
for p in phases:
    if p["end"] <= now:
        continue
    n = p["end"] - max(now, p["start"])
    sec = statistics.median(recent) if (p is cur and len(recent) >= 20) else p["sec_per_step"]
    left_s += n * sec * (1 + p.get("overhead", 0.06))
info = dict(id=rid, title=meta.get("title", rid), now=now, total=total, phase=cur["name"], left_h=left_s / 3600,
            eta=time.strftime("%a %d %b %H:%M", time.localtime(time.time() + left_s)), updated=time.strftime("%d %b %H:%M:%S"),
            gpuh=gpuh, budget=meta.get("budget", {}), phases=[dict(name=p["name"], start=p["start"], end=p["end"]) for p in phases]
            + [dict(name=p["name"], start=p["start"], end=p["end"], planned=True) for p in meta.get("planned", [])],
            last=dict((k, steps[S[-1]].get(k)) for k in ("loss", "mtp_loss", "lr", "tok_s", "mfu", "load_max", "idle", "mem")) if S else {},
            notes=meta.get("notes", []), commit=meta.get("commit"))
data = dict(info=info, pts=pts, ev=ev, prompts=prompts, samples={str(k): v for k, v in sorted(samples.items())})

PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root{--bg:#111418;--card:#1a1f26;--ink:#e8eaed;--mut:#9aa3ad;--grid:#2a313a;--acc:#5aa9e6}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:12px}
h1{font-size:19px;margin:6px 0 2px}h2{font-size:16px;margin:0 0 8px}
.sub{color:var(--mut);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin:12px 0}
.tile{background:var(--card);border-radius:8px;padding:10px}.tile b{display:block;font-size:20px;font-weight:600}
.tile span{color:var(--mut);font-size:12px}
.card{background:var(--card);border-radius:8px;padding:12px;margin:10px 0}
.bar{height:10px;background:var(--grid);border-radius:5px;overflow:hidden;position:relative;margin:6px 0}
.bar i{display:block;height:100%;background:var(--acc)}
.chart{position:relative;height:260px}
select{background:var(--bg);color:var(--ink);border:1px solid var(--grid);border-radius:6px;padding:4px 6px;font:inherit}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-top:1px solid var(--grid);padding:6px;vertical-align:top;text-align:left}
th{color:var(--mut);font-weight:500}
.smp td{white-space:pre-wrap;word-break:break-word;max-width:0}
.prompt{color:var(--mut)}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
.note{color:var(--mut);font-size:13px;margin:2px 0}
</style></head><body><main>
<h1 id="title"></h1><div class="sub" id="sub"></div>
<div class="grid" id="tiles"></div>
<div class="card"><h2>Progress</h2><div id="prog"></div></div>
<div class="card"><h2>Training loss (mean of 8 steps)</h2><div class="row"><label class="sub">from step <select id="from"></select></label></div><div class="chart"><canvas id="c_loss"></canvas></div></div>
<div class="card"><h2>Held-out loss per source (bits per byte)</h2><div class="chart" style="height:300px"><canvas id="c_ev"></canvas></div><div id="evtab"></div></div>
<div class="card"><h2>Samples at the evaluation points</h2><div class="row"><select id="sa"></select><select id="sb"></select><label class="sub"><input type="checkbox" id="greedy"> greedy</label></div><div id="smp"></div></div>
<div class="card"><h2>Learning rate</h2><div class="chart" style="height:200px"><canvas id="c_lr"></canvas></div></div>
<div class="card"><h2>Tokens per second (4 GPUs) and MFU</h2><div class="chart" style="height:220px"><canvas id="c_tps"></canvas></div><div class="chart" style="height:200px"><canvas id="c_mfu"></canvas></div></div>
<div class="card"><h2>Routing: largest expert load / mean</h2><div class="chart" style="height:200px"><canvas id="c_load"></canvas></div></div>
<div class="card"><h2>Notes</h2><div id="notes"></div></div>
</main><script>
const D=__DATA__;const I=D.info;
const C=['#5aa9e6','#f4a259','#8cc084','#e07a9b','#b39ddb','#e5d352','#6cd4c4','#c9a66b','#9aa3ad','#ff8a65','#90a4ae'];
const fmt=(x,d=3)=>x==null?'–':Number(x).toFixed(d);
document.getElementById('title').textContent=I.title;
document.getElementById('sub').textContent=`run ${I.id} · updated ${I.updated}`+(I.commit?` · commit ${I.commit.slice(0,10)}`:'');
const used=I.gpuh.total||0, budget=(I.budget.total||288);
const tiles=[['step',`${I.now.toLocaleString()} / ${I.total.toLocaleString()}`],['phase',I.phase],['time left',`${I.left_h.toFixed(1)} h`],['ends about',I.eta],
 ['train loss',fmt(I.last.loss)],['tokens/s',I.last.tok_s?Math.round(I.last.tok_s).toLocaleString():'–'],['MFU',I.last.mfu?(100*I.last.mfu).toFixed(1)+'%':'–'],
 ['GPU-hours',`${used.toFixed(1)} / ${budget}`]];
document.getElementById('tiles').innerHTML=tiles.map(t=>`<div class="tile"><span>${t[0]}</span><b>${t[1]}</b></div>`).join('');
let pg=`<div class="sub">steps</div><div class="bar"><i style="width:${(100*I.now/I.total).toFixed(2)}%"></i></div>`;
pg+=`<div class="sub">GPU-hours used ${used.toFixed(1)} of ${budget}</div><div class="bar"><i style="width:${Math.min(100,100*used/budget).toFixed(2)}%;background:#f4a259"></i></div>`;
pg+='<table><tr><th>phase</th><th>steps</th><th>GPU-hours used</th><th>budget</th></tr>'+I.phases.map(p=>`<tr><td>${p.name}${p.planned?' (planned)':''}</td><td>${p.start.toLocaleString()}–${p.end.toLocaleString()}</td><td>${fmt((I.gpuh.by_phase||{})[p.name],1)}</td><td>${(I.budget[p.name]??'–')}</td></tr>`).join('')
 +`<tr><td>tests before the run</td><td></td><td>${fmt(I.gpuh.tests,1)}</td><td>${I.budget.tests??'–'}</td></tr></table>`;
document.getElementById('prog').innerHTML=pg;
document.getElementById('notes').innerHTML=(I.notes||[]).map(n=>`<p class="note">${n}</p>`).join('')||'<p class="note">–</p>';
Chart.defaults.color='#9aa3ad';Chart.defaults.borderColor='#2a313a';Chart.defaults.font.size=12;Chart.defaults.animation=false;
const marks={id:'marks',afterDraw(ch){const x=ch.scales.x;if(!x)return;const c=ch.ctx;c.save();for(const p of I.phases){if(p.start<=0)continue;const px=x.getPixelForValue(p.start);if(px<x.left||px>x.right)continue;c.strokeStyle=p.planned?'#555':'#aaa';c.setLineDash([4,4]);c.beginPath();c.moveTo(px,ch.chartArea.top);c.lineTo(px,ch.chartArea.bottom);c.stroke();c.fillStyle='#ccc';c.fillText(p.name,px+3,ch.chartArea.top+10);}c.restore();}};
const opts=(ylab,extra={})=>({responsive:true,maintainAspectRatio:false,parsing:false,interaction:{mode:'nearest',axis:'x',intersect:false},
 plugins:{legend:{labels:{boxWidth:12}},tooltip:{callbacks:{title:it=>'step '+it[0].parsed.x}}},
 scales:{x:{type:'linear',title:{display:true,text:'step'},max:I.total},y:{title:{display:true,text:ylab},...extra}}});
const line=(id,ds,ylab,extra)=>new Chart(document.getElementById(id),{type:'line',data:{datasets:ds.map((d,i)=>({borderWidth:2,pointRadius:0,borderColor:d.color||C[i],backgroundColor:d.color||C[i],...d}))},options:opts(ylab,extra),plugins:[marks]});
const P=D.pts, xy=k=>P.filter(p=>p[k]!=null).map(p=>({x:p.s,y:p[k]}));
let lossChart;
function drawLoss(from){if(lossChart)lossChart.destroy();const f=k=>xy(k).filter(q=>q.x>=from);
 lossChart=line('c_loss',[{label:'main loss',data:f('loss')},{label:'MTP loss',data:f('mtp')}],'nats per token');lossChart.options.scales.x.min=from;lossChart.update();}
const fsel=document.getElementById('from');[0,100,500,1000,5000,10000,20000,30000].filter(v=>v<I.total).forEach(v=>fsel.add(new Option(v,v)));
fsel.value=P.length&&P[P.length-1].s>2000?500:0;fsel.onchange=()=>drawLoss(+fsel.value);drawLoss(+fsel.value);
const names=[...new Set(D.ev.flatMap(e=>Object.keys(e.sets||{})))];
line('c_ev',[{label:'headline (mix)',data:D.ev.map(e=>({x:e.s,y:e.bpb})),color:'#ffffff',pointRadius:3}].concat(names.map((n,i)=>({label:n,data:D.ev.filter(e=>e.sets[n]!=null).map(e=>({x:e.s,y:e.sets[n]})),color:C[i%C.length],pointRadius:3}))),'bits per byte');
if(D.ev.length){const e=D.ev[D.ev.length-1],e0=D.ev[0];document.getElementById('evtab').innerHTML='<table><tr><th>set</th><th>first ('+e0.s+')</th><th>latest ('+e.s+')</th></tr>'+['headline'].concat(names).map(n=>`<tr><td>${n}</td><td>${fmt(n=='headline'?e0.bpb:e0.sets[n],4)}</td><td>${fmt(n=='headline'?e.bpb:e.sets[n],4)}</td></tr>`).join('')+'</table>';}
line('c_lr',[{label:'lr',data:xy('lr')}],'learning rate');
line('c_tps',[{label:'tokens/s',data:xy('tps')}],'tokens per second');
line('c_mfu',[{label:'MFU',data:P.filter(p=>p.mfu!=null).map(p=>({x:p.s,y:100*p.mfu}))}],'% of bf16 peak');
line('c_load',[{label:'max load / mean',data:xy('load')}],'ratio');
const ks=Object.keys(D.samples).map(Number).sort((a,b)=>a-b);
const sa=document.getElementById('sa'),sb=document.getElementById('sb'),gr=document.getElementById('greedy');
ks.forEach(k=>{sa.add(new Option('step '+k,k));sb.add(new Option('step '+k,k));});
if(ks.length){sa.value=ks[0];sb.value=ks[ks.length-1];}
const esc=s=>(s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function drawS(){if(!ks.length){document.getElementById('smp').innerHTML='<p class="note">no samples yet</p>';return;}
 const a=D.samples[sa.value]||[],b=D.samples[sb.value]||[],k=gr.checked?'greedy':'sampled';
 document.getElementById('smp').innerHTML='<table class="smp"><tr><th style="width:20%">prompt</th><th>step '+sa.value+'</th><th>step '+sb.value+'</th></tr>'+D.prompts.map((p,i)=>`<tr><td class="prompt">${esc(p)}</td><td>${esc((a[i]||{})[k])}</td><td>${esc((b[i]||{})[k])}</td></tr>`).join('')+'</table>';}
sa.onchange=sb.onchange=gr.onchange=drawS;drawS();
</script></body></html>"""
os.makedirs(out, exist_ok=True)
page = PAGE.replace("__TITLE__", html.escape(info["title"])).replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
tmp = os.path.join(out, "index.html.tmp")
open(tmp, "w").write(page)
os.replace(tmp, os.path.join(out, "index.html"))
print(f"{rid}: step {now} of {total}, {len(pts)} points, {len(ev)} evaluations, {len(samples)} sample points")
