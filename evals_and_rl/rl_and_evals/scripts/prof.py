import json, sys, time, torch
from torch.profiler import profile, ProfilerActivity
from src.sample import Tokenizer
from rl.sampler2 import Sampler2, load_weights
ckpt, tokp, probp = sys.argv[1], sys.argv[2], sys.argv[3]
master, bias, cfg, _ = load_weights(ckpt)
tok = Tokenizer(json.load(open(tokp)))
prompts = [tok.encode(f"<user>{json.loads(l)['question']}<end_of_turn>\n think <assistant><think>") for l in open(probp)]
s = Sampler2(master, bias, cfg, graph=False)
for n in [int(x) for x in sys.argv[4].split(",")]:
    s.start(prompts[:int(sys.argv[5])], n, 400)
    s.tok.copy_(s.snap["logits"].argmax(-1).repeat_interleave(n))
    for _ in range(200):
        s.advance()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(8):
            s.advance()
        torch.cuda.synchronize()
    ev = [(e.key, e.self_device_time_total / 8e3, e.count // 8) for e in p.key_averages() if e.self_device_time_total > 0]
    ev.sort(key=lambda x: -x[1])
    print(f"rows {s.B}: {sum(e[1] for e in ev):.1f} ms of kernels per step, {sum(e[2] for e in ev)} launches")
    for k, ms, c in ev[:14]:
        print(f"   {ms:7.2f} ms  {c:4d}x  {k[:90]}")
