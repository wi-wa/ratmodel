"""Run: python3 tests/test_env.py [data/lwbench.jsonl]   (prints failures; exit 1 if any)

1. the free-answer grader on 121 hand-written cases; 2. the environment (prompt, reward rules);
3. with the data file: every question's own key, boxed, scores 1, and prompts render."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lwbench_env as m

T = [
 ({'answer':'20000000000','aliases':['20 billion'],'tolerance':0},[('2 \\times 10^{10}',1),('2×10^10',1),('2*10^10',1),('2 x 10^10',1),('2e10',1),('20 billion copies',1),('10^{10}',0),('2',0),('20',0)]),
 ({'answer':'11.2 percentage points','aliases':['11.2 pp'],'tolerance':0},[('11.2',1),('+11.2 pp',1),('11.2\\%',1),('11',0),('89.4',0)]),
 ({'answer':'9:4','aliases':['9 to 4'],'tolerance':None},[('9/4',1),('2.25',1),('\\frac{9}{4}',1),('4:9',0),('9',0)]),
 ({'answer':'Luke and Eliezer','aliases':[],'tolerance':None},[('Eliezer and Luke',1),('Luke Muehlhauser and Eliezer Yudkowsky',1),('Luke',0),('Luke and Nate',0),('Luke, Eliezer and Nate',0)]),
 ({'answer':'Hardening Defenses Phase','aliases':[],'tolerance':None},[('Hardening Defenses',1),('hardening phase',0),('defenses',0)]),
 ({'answer':'0.2%','aliases':['0.2 percent'],'tolerance':0.05},[('0.2%',1),('0.002',1),('1/500',1),('2',0),('20%',0)]),
 ({'answer':'0.25','aliases':[],'tolerance':0},[('25%',1),('1/4',1),('0.5',0)]),
 ({'answer':'1845','aliases':['mid-1840s'],'tolerance':5},[('1845',1),('the mid-1840s',1),('around 1843',1),('1830',0)]),
 ({'answer':'Three','aliases':['3'],'tolerance':0},[('3',1),('three',1),('Three kinds',1),('4',0),('thirty',0)]),
 ({'answer':'3','aliases':[],'tolerance':0},[('three',1),('3 sails',1),('two',0)]),
 ({'answer':'lock-in','aliases':[],'tolerance':None},[('lock in',1),('lock',0),('value lock-in',1)]),
 ({'answer':'lock','aliases':[],'tolerance':None},[('lock-in',0),('a lock',1)]),
 ({'answer':'reflective stability','aliases':[],'tolerance':None},[('reflective stability',1),('stability',0),('reflective stability or corrigibility',0)]),
 ({'answer':'10,000 timesteps','aliases':['10k timesteps'],'tolerance':0},[('10000',1),('10k',1),('1e4',1),('10,000',1),('1000',0)]),
 ({'answer':'96.1','aliases':['96.1%'],'tolerance':0.1},[('\\approx 96.1\\%',1),('0.961',1),('96',1),('95',0)]),
 ({'answer':'Stagnation of AI Frontier Threats Index','aliases':['SAIFTI'],'tolerance':None},[('Stagnation of AI Frontier Threats',1),('SAIFTI',1),('AI Frontier',0)]),
 ({'answer':'orthogonality thesis','aliases':[],'tolerance':None},[('orthogonality',1),('the orthogonality thesis',1)]),
 ({'answer':'Lucy','aliases':[],'tolerance':None},[('Lucy',1),('Lucy and Joham',0)]),
 ({'answer':'Regulatory capture','aliases':['capture'],'tolerance':None},[('regulatory capture',1),('capture and corruption',0)]),
 ({'answer':'25%','aliases':['0.25','one quarter','25 percent'],'tolerance':1},[('75%',0),('0.25',1),('one quarter',1),('25.5%',1),('0.3',0),('1/4',1)]),
 ({'answer':'54%','aliases':['0.54'],'tolerance':2},[('35%',0),('0.53',1),('53%',1)]),
 ({'answer':'the empty set','aliases':['{}','∅'],'tolerance':None},[('∅',1),('{}',1),('empty set',1),('0',0)]),
 ({'answer':'the car','aliases':['car'],'tolerance':None},[('The broken-down car (being fixed and updated)',1),('the car (or the boat)',1),('the boat (or the car)',0)]),
 ({'answer':'two thirds','aliases':[],'tolerance':0.01},[('2/3',1),('0.667',1),('two-thirds',1),('0.5',0)]),
 ({'answer':'imperative verbs','aliases':['imperative form'],'tolerance':None},[('Forms used to issue commands (imperative verbs)',1)]),
 ({'answer':'$18.9 billion','aliases':['18.9 billion'],'tolerance':0.05},[('18.9',1),('$18.9bn',1),('18.9 million',0),('19.5',0)]),
 ({'answer':'1.41','aliases':['sqrt(2)'],'tolerance':0.02},[('√2 (about 1.41)',0),('1.41 (√2)',1),('1.5',0)]),
 ({'answer':'5 years','aliases':['five years','5'],'tolerance':0.5},[('About 0.4 years (roughly 5 months)',0),('5',1)]),
 ({'answer':'0.01','aliases':['1%','0.010'],'tolerance':0.005},[('0.93',0),('1%',1),('0.01',1)]),
 ({'answer':'500','aliases':['five hundred'],'tolerance':0},[('5',0),('five hundred',1),('500 people',1)]),
 ({'answer':'99 percentage points','aliases':['99%','about 99'],'tolerance':1},[('1 percentage point',0),('99',1),('98.5 points',1)]),
 ({'answer':'5.44','aliases':['2e','5.4'],'tolerance':0.1},[('5.4',1),('5.44',1)]),
 ({'answer':'about 2,700','aliases':['2,667'],'tolerance':20},[('2667',1),('2,650',1),('2,600',0)]),
 ({'answer':'10^9','aliases':[],'tolerance':0},[('10^99999',0),('2 x 10^99999',0),('9e99999',0),('10^9',1)]),
]
bad = 0
for it, cs in T:
    for a, e in cs:
        r = m.grade_free(a, it)
        if bool(r) != bool(e):
            bad += 1; print('FAIL grade_free', it['answer'], '|', a, '->', r)
print('grader:', sum(len(c) for _, c in T), 'cases')

# environment
env = m.LWBenchEnv()
mc = dict(id='t/0/1', kind='knowledge', format='mc_small', question='Q?', excerpt=None, options=['x', 'y', 'z'], correct=1,
          answer='y', aliases=[], tolerance=None, title='T', source_name='S')
fr = dict(mc, format='free', options=None, correct=None, answer='fish oil', aliases=['omega-3 fish oil'])
ps = dict(fr, kind='passage', excerpt='Some text.')
E = [(mc, '</think>\n \\boxed{B}', True, 1), (mc, '</think>\n \\boxed{(b)}', True, 1), (mc, '</think> \\boxed{A}', True, 0),
     (mc, '</think>\n Answer: B', True, 0), (mc, 'reasoning \\boxed{B} with no end of thinking', True, 0),
     (mc, '</think>\n \\boxed{B}', False, 0), (mc, '</think> \\boxed{A} then \\boxed{B}', True, 1),
     (fr, '</think>\n \\boxed{Fish oil}', True, 1), (fr, '</think>\n \\boxed{\\text{fish oil}}', True, 1),
     (fr, '</think>\n fish oil', True, 0), (fr, '</think>\n \\boxed{fish oil or krill oil}', True, 0),
     (fr, '</think>\n \\boxed{10^{99999}}', True, 0)]
for q, text, ended, want in E:
    if env.reward(q, text, ended) != want:
        bad += 1; print('FAIL reward', q['format'], repr(text), ended, '->', env.reward(q, text, ended))
p = env.prompt(mc)
if not (p.startswith('<user>Q?\n\nA. x\nB. y\nC. z\n\nGive the letter') and p.endswith('<end_of_turn>\n think <assistant><think>')):
    bad += 1; print('FAIL prompt mc', repr(p))
if not env.prompt(ps).startswith('<user>Here is an excerpt from "T" (S):\n\nSome text.\n\nQ?\n\nGive the final answer as \\boxed'):
    bad += 1; print('FAIL prompt passage', repr(env.prompt(ps)))
print('environment:', len(E) + 2, 'cases')

# data
if len(sys.argv) > 1:
    from collections import Counter
    Q = m.load(sys.argv[1])
    n_bad = 0
    for q in Q:
        key = m.LETTERS[q['correct']] if q['options'] else q['answer']
        env.prompt(q)
        if env.reward(q, '</think>\n \\boxed{%s}' % key, True) != 1.0:
            n_bad += 1; print('FAIL own key', q['id'], repr(key))
    bad += n_bad
    print('data:', len(Q), 'questions,', n_bad, 'whose own key fails;', dict(Counter((q['kind'], q['format']) for q in Q)))
    pos = Counter((len(q['options']), q['correct']) for q in Q if q['options'])
    print('key position by option count:', {n: [pos[(n, i)] for i in range(n)] for n in sorted({k[0] for k in pos})})
print('failures', bad); sys.exit(1 if bad else 0)
