# One line per reasoning trace (833): idx, conversation id, turn index, token ids, token text pieces.
# Pieces are 1:1 with token_ids and concatenate exactly to the reasoning text (what the page displays).
# Tokenized on its own with the K2-Horizon-3.7B tokenizer, no special tokens.
import json, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
idx = 0
with open(sys.argv[3], 'w') as f:
    for line in open(sys.argv[2]):
        d = json.loads(line)
        for j, m in enumerate(d['conversations']):
            r = m.get('reasoning_content')
            if not (isinstance(r, str) and r.strip()): continue
            e = tok.encode(r, add_special_tokens=False)
            pieces, prev = [], 0
            for _, end in e.offsets:
                pieces.append(r[prev:end] if end > prev else ''); prev = max(prev, end)
            pieces[-1] += r[prev:]
            assert ''.join(pieces) == r and len(pieces) == len(e.ids)
            f.write(json.dumps({'idx': idx, 'id': d['id'], 'turn': j, 'token_ids': e.ids, 'tokens': pieces}, ensure_ascii=False) + '\n')
            idx += 1
print('traces', idx)
