"""log.jsonl of scripts/rl_train.py -> one self-contained HTML page. Selectors at the top: environment (all = a line per
environment, mean = over all of them, or one), effort (the same for the thinking efforts) and a moving average over
steps; they apply to every chart. A chart's lines come from the step's "cells" ({env: {effort: numbers}}, "mean" for
all of a dimension); logs written before the cells fall back on what they have (top level, <key>_<effort>, "envs"), and
a number a log does not have by effort or environment is drawn as the mean of that dimension. Then the diagnostics
(collapsed) and sample rollouts from the rollouts_step<k>.jsonl beside the log.
python3 scripts/rl_page.py log.jsonl out.html "title" """
import glob, html as H, json, os, re, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
ST, EV = [r for r in rows if r["kind"] == "step"], [r for r in rows if r["kind"] == "eval"]
names = list((ST[0] if ST else EV[0] if EV else {}).get("envs", {}))
LABEL = dict(calc="MATH (calculator)", math="MATH", shell="MATH (shell)", tasks="Shell tasks", lwbench="LessWrongBench", chat="Instruction following")
TEST = dict(calc="MATH-500", math="MATH-500", shell="MATH-500")


BY_EFFORT = {"reward", "accuracy", "formatted", "accuracy_formatted", "length", "generated", "cut", "tool_rollouts", "penalty"}   # old logs: <key>_<effort>


def get(r, E, F, k):
    """The number k of step r for environment E and effort F ("mean": all of them)."""
    if "cells" in r:
        v = r["cells"].get(E, {}).get(F, {}).get(k)
        return r.get(k) if v is None and E == F == "mean" else v     # (numbers of the whole step: lr, gradient norm, ...)
    d = r if E == "mean" else r.get("envs", {}).get(E, {})
    return d.get(k) if F == "mean" else d.get(k + "_" + F) if k in BY_EFFORT else None


effs = [e for e in ("low", "medium", "high", "max") if any(("reward_" + e in r) or e in r.get("cells", {}).get("mean", {}) for r in ST)]
X = [r["step"] for r in ST]


def cell(title, *keys):
    """A chart of keys [(label, key)] or a key, by environment x effort where the log has them."""
    keys = [(k, k) if isinstance(k, str) else k for k in keys]
    d = {}
    for _, k in keys:
        for E in ["mean"] + names:
            for F in ["mean"] + effs:
                y = [get(r, E, F, k) for r in ST]
                if any(v is not None for v in y):
                    d.setdefault(k, {}).setdefault(E, {})[F] = y
    keys = [kk for kk in keys if kk[1] in d]
    return dict(t=title, k=keys, d=d) if keys else None


def plain(title, series, env=None):
    """A chart of fixed lines [(label, x, y)] (not by environment x effort); env: shown only while that one is not deselected."""
    series = [s for s in series if any(v is not None for v in s[2])]
    return dict(t=title, plain=series, env=env) if series else None


def charts():
    multi = len(names) > 1
    lab = lambda n: (LABEL.get(n, n) + ": ") if multi else ""
    envrow = lambda n: [r.get("envs", {}).get(n, {}) if names else r for r in ST]
    xe = [r["step"] for r in EV]
    head = [cell("Reward" + (" (before the thinking penalty)" if effs else ""), "reward"), cell("Accuracy among formatted answers (correct | formatted)", "accuracy_formatted"),
            cell("Share of rollouts with a formatted answer (ended turn, closed reasoning, \\boxed)", "formatted"),
            cell("Tokens generated per rollout (reasoning, tool calls, answer)", "generated") or cell("Rollout length (tokens)", "length"),
            cell("Share of rollouts cut (token limit, or out of turns)", "cut"),
            cell("Reasoning tokens per turn", "think_tokens"), cell("Answer length (tokens after </think> in the last turn)", "answer_tokens")]
    diag = [cell("Share of rollouts that never close their reasoning", "no_think_end"),
            cell("Share of rollouts whose reasoning was closed for them (budget used up)", "think_forced"), cell("Share of rollouts that ran out of turns", "turn_out"),
            cell("Tool use: share of rollouts that call the tool", "tool_rollouts"), cell("Tool use: share of rollouts with a call that worked", "used"),
            cell("Tool calls of the step", ("worked", "tool_ok"), ("failed", "tool_error"), ("malformed", "tool_bad_json"), ("timed out", "tool_timeout"))]
    for n in names or [None]:
        st = envrow(n)
        if any("levels" in r for r in st):
            fams = list(next(r["levels"] for r in st if "levels" in r))
            head.append(plain(lab(n) + "level by family (1-5)", [(f, X, [r.get("levels", {}).get(f) for r in st]) for f in fams], n))
            diag.append(plain(lab(n) + "reward by family (at the levels of the step)", [(f, X, [r.get("family_reward", {}).get(f) for r in st]) for f in fams], n))
        if any("chat_level" in r for r in st):                    # instruction-following conversations (rl/chat.py)
            keys = lambda f: sorted({k for r in st for k in r.get(f, {})})
            head.append(plain(lab(n) + "level (1-5) and user turns per conversation: answered right, in all",
                              [("level", X, [r.get("chat_level") for r in st]), ("turns right", X, [r.get("turns_right") for r in st]), ("turns", X, [r.get("turns_total") for r in st])], n))
            diag.append(plain(lab(n) + "share of checked turns that were wrong, by reason (content, tool = shell used unasked, req = a requirement)",
                              [(k, X, [r.get("wrong", {}).get(k, 0.0) if "wrong" in r else None for r in st]) for k in keys("wrong") if not k.startswith("req:")]
                              + [("any requirement", X, [sum(v for k, v in r["wrong"].items() if k.startswith("req:")) if "wrong" in r else None for r in st])], n))
            diag.append(plain(lab(n) + "share of turns right, by kind of turn", [(k, X, [r.get("family_right", {}).get(k) for r in st]) for k in keys("family_right")], n))
            diag.append(plain(lab(n) + "share of turns that met a requirement, by requirement", [(k, X, [r.get("req_right", {}).get(k) for r in st]) for k in keys("req_right")], n))
        if any("kind_reward" in r for r in st):
            kinds = sorted({k for r in st for k in r.get("kind_reward", {})})
            diag.append(plain(lab(n) + "reward by kind of question (knowledge: recall; passage: an excerpt is given)", [(k, X, [r.get("kind_reward", {}).get(k) for r in st]) for k in kinds], n))
        if any("called_must" in r for r in st):                    # (old runs with a must-use half)
            for t, a_, b_ in (("share of rollouts that call the tool", "called_must", "called_may"), ("share with a call that worked", "used_must", "used_may"), ("accuracy by half", "accuracy_must", "accuracy_may")):
                diag.append(plain(lab(n) + t, [("must-use half", X, [r.get(a_) for r in st]), ("may-use half", X, [r.get(b_) for r in st])], n))
    if EV:
        head.append(plain("Test accuracy" + (" (mean over the environments)" if multi else ""), [("near-greedy", xe, [r["greedy"] for r in EV]), ("sampled", xe, [r["sampled"] for r in EV])]))
        for n in names if multi else []:
            head.append(plain(lab(n) + "test accuracy", [(k, xe, [r.get("envs", {}).get(n, {}).get(k) for r in EV]) for k in ("greedy", "sampled")], n))
    diag += [cell("Groups (the rollouts of one problem; all right / all wrong are not trained on)", ("all wrong", "groups_all_wrong"), ("all right", "groups_all_right"), ("mixed", "groups_mixed")),
             cell("Entropy per generated token (nats)", ("all", "entropy"), ("reasoning", "entropy_think"), ("answer", "entropy_answer")),
             cell("Rollout length with tool results (tokens)", ("mean", "length"), ("median", "length_median")),
             cell("Sampler vs trainer log-prob gap (mean |gap|, nats per token)", "lp_gap"),
             cell("Steps not trained on (gap above the limit)", "skipped_update"),
             cell("Expert replay: share of (token, expert pass) where the trainer alone would have chosen other experts", "route_differ"),
             cell("Later passes: share of trained tokens clipped (no gradient)", *[(f"pass {k}", f"clipped_{k}") for k in range(2, 9)]),
             cell("Later passes: KL from the sampled policy before the pass's step (nats per token)", *[(f"pass {k}", f"kl_{k}") for k in range(2, 9)]),
             cell("Gradient norm before clipping", "grad_norm"),
             cell("MFU (share of the GPU's peak compute in use)", ("whole step", "mfu"), ("sampling", "mfu_sample"), ("training pass", "mfu_train")),
             cell("Sampling speed (tokens per second)", "sample_tok_s"), cell("Learning rate", "lr"),
             cell("Adapter norms", ("|b|", "norm_b"), ("|a|", "norm_a")), cell("Seconds per step", ("sampling", "sample_s"), ("training", "train_s"))]
    last = ST[-1] if ST else {}
    f3 = lambda v: "–" if v is None else f"{v:.3f}"
    line = "no steps yet"
    if ST:
        line = f"Step {last['step']}: reward {f3(last.get('reward'))}"
        if effs:
            line += " (" + ", ".join(f"{e} {f3(get(last, 'mean', e, 'reward'))}" for e in effs) + "); tokens generated: " + ", ".join(f"{e} {get(last, 'mean', e, 'generated') or 0:.0f}" for e in effs)
        line += f"; cut {100 * last.get('cut', 0):.0f}%; {last.get('groups_mixed', 0)} of {last.get('groups', 0)} groups trained on"
    return line, [c for c in head if c], [c for c in diag if c]


def samples_for(env):
    out = ""
    files = sorted(glob.glob(os.path.join(os.path.dirname(sys.argv[1]), "rollouts_step*.jsonl")), key=lambda f: int(re.findall(r"step(\d+)", f)[-1]))
    for f in files:
        k = int(re.findall(r"step(\d+)", f)[-1])
        R = [json.loads(l) for l in open(f)]
        R = [r for r in R if env is None or r.get("env") == env]
        groups = []
        for r in R:                                                # the rollouts of a problem follow each other
            if groups and groups[-1][0]["problem"] == r["problem"] and groups[-1][0].get("env") == r.get("env"):
                groups[-1].append(r)
            else:
                groups.append([r])
        if not groups:
            continue
        out += f"<details><summary><b>Step {k}</b>: mean reward of these {len(groups)} problems {sum(r['reward'] for r in R) / len(R):.2f}</summary>"
        for G in groups:
            g = G[0]
            tag = " · ".join(x for x in (LABEL.get(g.get("env"), g.get("env")) if env is None else None,
                                         f"{g['family']} level {g['level']}" if "family" in g else None,
                                         {True: "must use the tool", False: "may use the tool"}.get(g.get("must")),
                                         f"effort {g['effort']}" if g.get("effort") else None) if x)
            out += (f"<div class=p><b>Problem</b>{' [' + H.escape(tag) + ']' if tag else ''} (mean reward {sum(r['reward'] for r in G) / len(G):.2f}, {sum(r['reward'] == 1 for r in G)} of {len(G)} right, "
                    f"{sum(not r['ended'] for r in G)} cut; answer <code>{H.escape(str(g['gold']))}</code>)<pre>{H.escape(g['problem'])}</pre>")
            picks = [("right", next((r for r in G if r["reward"] == 1), None)), ("wrong", next((r for r in G if r["reward"] < 1 and r["ended"]), None)),
                     ("cut at the limit", next((r for r in G if not r["ended"]), None))]
            for name, r in picks:
                if r is not None:
                    t = r["text"]
                    if len(t) > 6000:
                        t = t[:3000] + "\n\n[... %d characters left out ...]\n\n" % (len(t) - 6000) + t[-3000:]
                    more = f", {r['generated']} tokens generated" if "generated" in r else ""
                    out += f"<details><summary>{name} ({len(r['text'])} characters{more})</summary><pre>{H.escape(t)}</pre></details>"
            out += "</div>"
        out += "</details>"
    return out


line, head, diag = charts()
T = dict(envs=names, effs=effs, x=X, label={n: LABEL.get(n, n) for n in names}, line=line, head=head, diag=diag,
         samples={n: samples_for(n) for n in names} if len(names) > 1 else {"": samples_for(None)})
# The run's settings (config.json beside the log: written by rl_train.py at launch), shown behind the [config] link.
_c = os.path.join(os.path.dirname(sys.argv[1]), "config.json")
if os.path.exists(_c):
    _d = json.load(open(_c))
    CFG = "\n".join(f"{k}: {json.dumps(v)}" if not k.startswith("_") else str(v) for k, v in _d.items())
else:
    CFG = "No config was saved for this run."
CFG = CFG.replace("&", "&amp;").replace("<", "&lt;").replace("%", "&#37;")
html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>%s</title>
<style>body{font:15px system-ui;margin:0 auto;padding:14px;max-width:1500px;background:#111;color:#ddd}h1{font-size:19px;margin:4px 0}h2{font-size:16px;margin:22px 0 6px;color:#bbb;font-weight:600}
pre{white-space:pre-wrap;word-break:break-word;background:#1b1b1b;padding:8px;border-radius:6px;font-size:13px}details{margin:6px 0}.p{margin:8px 0 14px 10px;border-left:2px solid #444;padding-left:10px}summary{cursor:pointer}code{color:#fa5}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%%,440px),1fr));gap:12px}.c{background:#181818;border-radius:8px;padding:8px}#line{color:#aaa;margin:6px 0 12px}
#sel{position:sticky;top:0;background:#111;padding:6px 0;z-index:2}#sel div{display:flex;gap:5px;flex-wrap:wrap;align-items:center;margin:3px 0}#sel span{color:#888;font-size:13px;width:52px}
#sel button{font:14px system-ui;padding:5px 10px;border-radius:6px;border:1px solid #444;background:#1b1b1b;color:#ccc;cursor:pointer}#sel button.on{background:#6cf;color:#000;border-color:#6cf}
details.d>summary{font-size:16px;font-weight:600;color:#bbb;margin:22px 0 8px}</style>
<h1>%s <a href="#" id=cfgl style="font-size:13px;font-weight:normal;color:#8ab4f8;text-decoration:none" onclick="const c=document.getElementById('cfg');c.style.display=c.style.display=='none'?'block':'none';return false">[config]</a></h1>
<pre id=cfg style="display:none;background:#1b1b1b;border:1px solid #444;border-radius:6px;padding:10px;font-size:12px;line-height:1.45;white-space:pre-wrap;word-break:break-word;color:#ddd">%s</pre><div id=sel></div><div id=line></div><div id=head class=g></div><details class=d id=dd><summary>Diagnostics</summary><div id=diag class=g></div></details>
<details class=d><summary>Sample rollouts (training problems)</summary><div id=s></div></details><script src="https://cdn.jsdelivr.net/npm/chart.js"></script><script>
const T=%s,col=['#6cf','#fa5','#8d8','#f7a','#c9f','#fd6','#7dd','#f86','#9c6','#aaf','#ccc','#d9a'],dash=[[],[7,3],[2,2],[9,3,2,3]];
const OPT={env:['all','mean'].concat(T.envs),eff:['all','mean'].concat(T.effs),ma:[1,3,5,10]},NAME={env:'env',eff:'effort',ma:'ma'};
if(T.envs.length<2)OPT.env=['mean'];if(!T.effs.length)OPT.eff=['mean'];
let S={env:OPT.env[0],eff:'mean',ma:1},live=[],dg=false;
(location.hash.slice(1).split(',')).forEach((v,i)=>{const k=['env','eff','ma'][i];if(k=='ma')v=parseInt(v);if(OPT[k]&&OPT[k].includes(v))S[k]=v});
function ma(y,w){if(w<2)return y;const o=[],q=[];let s=0;for(const v of y){if(v==null){o.push(null);continue}q.push(v);s+=v;if(q.length>w)s-=q.shift();o.push(s/q.length)}return o}
function series(c){if(c.plain&&c.env&&T.envs.includes(S.env)&&S.env!=c.env)return[];if(c.plain)return c.plain.map(([n,x,y],i)=>({n,x,y,c:col[i%%col.length],d:[]}));
const Es=S.env=='all'?T.envs:[S.env],Fs=S.eff=='all'?T.effs:[S.eff],out=[],seen={};
c.k.forEach(([lab,key])=>{const D=c.d[key],hasE=Object.keys(D).some(k=>k!='mean');Es.forEach(E=>Fs.forEach(F=>{let e=E,f=F;
if(!D[e]){if(hasE)return;e='mean'}if(!D[e][f])f='mean';
if(!(D[e]&&D[e][f])||seen[key+'|'+e+'|'+f])return;seen[key+'|'+e+'|'+f]=1;
out.push({key,lab,e,f,y:D[e][f],x:T.x})}))});
const grid=c.k.length==1&&new Set(out.map(o=>o.e)).size>1&&new Set(out.map(o=>o.f)).size>1;
out.forEach((o,i)=>{const p=[];if(c.k.length>1)p.push(o.lab);if(o.e!='mean')p.push(T.label[o.e]||o.e);if(o.f!='mean')p.push(o.f);o.n=p.join(' · ')||(c.k.length>1?o.lab:'mean');
if(grid){o.c=col[T.envs.indexOf(o.e)%%col.length];o.d=dash[T.effs.indexOf(o.f)%%dash.length]}else{o.c=col[i%%col.length];o.d=[]}});return out}
function draw(el,C){C.forEach(c=>{const L=series(c);if(!L.length)return;const d=document.createElement('div');d.className='c';const cv=document.createElement('canvas');d.appendChild(cv);el.appendChild(d);
live.push(new Chart(cv,{type:'line',data:{datasets:L.map(o=>{const y=ma(o.y,S.ma);return{label:o.n,data:o.x.map((v,j)=>({x:v,y:y[j]})),borderColor:o.c,backgroundColor:o.c,borderDash:o.d,pointRadius:L.length>4||o.x.length>40?0:2,borderWidth:1.6,spanGaps:true}})},
options:{animation:false,aspectRatio:L.length>6?1.25:1.7,plugins:{title:{display:true,text:c.t,color:'#ddd',font:{size:13}},legend:{display:L.length>1,labels:{color:'#ccc',boxWidth:18,font:{size:11}}}},scales:{x:{type:'linear',title:{display:true,text:'RL step',color:'#888'},ticks:{color:'#aaa'},grid:{color:'#2a2a2a'}},y:{ticks:{color:'#aaa'},grid:{color:'#2a2a2a'}}}}}))})}
function diag(){const el=document.getElementById('diag');if(dg||!document.getElementById('dd').open)return;dg=true;draw(el,T.diag)}
function show(){dg=false;live.forEach(c=>c.destroy());live=[];['head','diag'].forEach(k=>document.getElementById(k).innerHTML='');document.getElementById('line').textContent=T.line;
const ks=Object.keys(T.samples);document.getElementById('s').innerHTML=T.samples[S.env]!==undefined?T.samples[S.env]:ks.map(k=>(k?'<h2>'+(T.label[k]||k)+'</h2>':'')+T.samples[k]).join('');
document.querySelectorAll('#sel button').forEach(b=>b.classList.toggle('on',String(S[b.dataset.k])==b.dataset.v));history.replaceState(null,'','#'+[S.env,S.eff,S.ma].join(','));draw(document.getElementById('head'),T.head);diag()}
document.getElementById('dd').addEventListener('toggle',diag);
const sb=document.getElementById('sel');['env','eff','ma'].forEach(k=>{if(OPT[k].length<2)return;const r=document.createElement('div'),s=document.createElement('span');s.textContent=NAME[k];r.appendChild(s);
OPT[k].forEach(v=>{const b=document.createElement('button');b.textContent=k=='env'?(T.label[v]||v):k=='ma'?(v==1?'off':v):v;b.dataset.k=k;b.dataset.v=v;b.onclick=()=>{S[k]=v;show()};r.appendChild(b)});sb.appendChild(r)});
show();
</script>""" % (sys.argv[3], sys.argv[3], CFG, json.dumps(T).replace("</", "<\\/"))
open(sys.argv[2], "w").write(html)
