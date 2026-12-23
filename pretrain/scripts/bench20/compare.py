"""Summarise completed same-job cases, including per-step loss differences from the reference."""
import json
import math
from pathlib import Path
import sys

def compare(folder):
    files = sorted(Path(folder).glob('*.json'))
    assert files
    cases = {p.stem: json.loads(p.read_text()) for p in files}
    print(folder, 'ms    ktok/s   MFU%   peak GB   loss delta    MTP delta    GPU h/32B')
    for name, r in cases.items():
        c = r['config']
        base = 'c32base' if c['ctx'] == 32768 else 'base'
        if name.startswith('l16'):
            base = 'l16old'
        unit = (c['n_layer'], c['ctx'], c['batch_seqs'])
        ref = next((x for x in (cases.get(base), cases.get(base + str(c['batch_seqs']))) if x and
                    tuple(x['config'][k] for k in ('n_layer','ctx','batch_seqs')) == unit), None)
        def delta(k):
            if not ref:
                return '   -    '
            assert len(r['log']) == len(ref['log'])
            largest = max(abs(a[k] - b[k]) for a,b in zip(r['log'], ref['log']))
            assert largest <= 1e-4, (name, k, largest)
            return '%8.2g' % largest
        for log in r['log']:
            assert all(math.isfinite(log[k]) for k in ('loss', 'mtp_loss', 'sec', 'qk', 'load_max'))
        assert not r['final']['gpu_resyncs']
        print(f"{name:12} {r['steady_ms']:6.1f} {r['tok_s']/1e3:7.2f} {100*r['mfu']['active']:6.3f} "
              f"{r['peak_mem_gb']:6.2f} {delta('loss')} {delta('mtp_loss')} {32e9/r['tok_s']/3600*r['gpus']:8.1f}")

for folder in sys.argv[1:]:
    compare(folder)
