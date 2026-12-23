from download import *
from datetime import datetime, timezone
out=Path("release/data/pretrain_code_and_math")
data={k:j.loads((Path('logs')/(k+'-export.json')).read_bytes()) for k in ('fine','proof','stack')}
def link(k):
 r=files(k)[0]
 return f"[{r['repo']}](https://huggingface.co/datasets/{r['repo']}/tree/{r['revision']})"
def summary(k):
 d=data[k]
 return f"| `{d['shards'][0]['path'].split('/')[2]}/` | {d['rows']:,} | {len(d['shards'])} | {d['tokens']:,} |"
def subsets(k,label):
 d=data[k]
 return f'| {label} | Documents | Tokens | Share |\n|---|---:|---:|---:|\n'+'\n'.join(f"| {name} | {d['rows_by_subset'][name]:,} | {nn:,} | {nn/d['tokens']:.2%} |" for name,nn in sorted(d['tokens_by_subset'].items(),key=lambda item:-item[1]))
doc=f"""# Ratmodel code and mathematics pretraining data

These 54 UTF-8 JSONL files contain 2,850,598 whole documents. Read the `text` field for training. The files retain source metadata and contain no token ID arrays. Each source has a separate schema. Shuffle across shards before training because the source order can group related documents and languages.

| Directory | Documents | Files | Text tokens |
|---|---:|---:|---:|
{summary('fine')}
{summary('proof')}
{summary('stack')}
| **Total** | **2,850,598** | **54** | **4,000,000,000** |

## Counts and selection

The `token_count` field is the length of the original document text under Ratmodel's Mix v3 32K tokenizer using `encode_ordinary`. It excludes boundary markers, metadata, padding and JSON escaping. The tokenizer specification has SHA-256 `1077325f6221991895e703418dbc0787a7fb5488a6623807830e588ee4aa10cc`. Counts with other tokenizers can differ.

The selection uses the training splits. Documents contain 112 to 32,768 tokens each. We rejected malformed text, documents that matched a credential pattern scan, and repeats identified by a 128-bit fingerprint of whitespace-normalized text across the three selections. Deduplication is at the whole-document level. These checks can miss near duplicates or sensitive content. Scores rank candidates within each dataset. A fixed seed (20261223) breaks ties. We chose whole documents near the cutoff to match the budgets exactly.

All rows include `source`, `id`, `source_file`, `source_row` (zero-based), `text` and `token_count`. Use the pair of source and ID as the record key. The source links below point to the input revisions.

## FineMath-4+

Source: {link('fine')}, subset `finemath-4plus`, from the Hugging Face Smol Models team. The dataset is available under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Each record retains the source page URL, crawl, language confidence, educational `score` and `int_score`. IDs are fingerprints of the URL and text.

We selected English pages with language confidence of at least 0.65, 450 to 65,000 characters and limited line repetition. The highest-ranked pages have a continuous score of at least **4.3125**. Of these tokens, {data['fine']['tokens_by_int_score']['5']:,} have an integer score of 5 and the rest have 4.

## Proof Pile

Source: {link('proof')}, the original Proof Pile from the Hoskinson Center. We excluded the MATH subset and the validation and test data. IDs are text fingerprints. `metadata` retains the original fields, including question IDs or source files where provided.

Only the Stack Exchange records have a native `score`. For other records it is null. The fields `quality_signals` and `selection_rank` describe the local selection. The numbers for different subsets are priority bands, not calibrated probabilities.

- Stack Exchange questions needed at least five votes and one reply scoring at least two votes. Ranking used both scores.
- Wiki pages needed a theorem or related statement and a proof with opening and closing markers.
- Curated formal mathematics files needed at least eight proof or definition markers, a minimum marker density, and at least 20 line breaks.
- For the remaining budget, we ranked complete arXiv LaTeX documents with at least two matched proof environments, two theorem-like statements and explanatory prose. We favored more proofs, higher proof density, explanatory language and an abstract. These are structural indicators, not verification of mathematical correctness.

{subsets('proof','Subset')}

## Stack-Edu

The official {link('stack_ids')} release provides IDs, scores and repository metadata. Code text came from the [content mirror]({'https://huggingface.co/datasets/'+files('stack')[0]['repo']+'/tree/'+files('stack')[0]['revision']}). Here `source_file` and `source_row` identify the mirror record. `id` is the Software Heritage content SHA-1. We verified every selected file's text against the ID and matched the ID, scores and length metadata to the official index.

We used the 14 programming language subsets and excluded Markdown. Candidates needed a `permissive` license classification, a detected license and a successful content download. We screened for generated, vendored, highly repetitive and minified files. The ranking uses the continuous educational score across languages with no language quotas. The selected minimum is **3.5625**. Every file has `int_score` 4 or 5. Each record retains `repo_name`, `path`, `language`, `license_type` and `detected_licenses` for attribution and review. These are upstream classifications. See the source repositories for individual license notices.

{subsets('stack','Language')}

The source datasets and the underlying documents and code retain their respective terms. This selection does not assign a new license to them.
"""
doc=doc.replace('Source: ', 'This selection comes from ').replace('priority bands, not calibrated probabilities','priority bands').replace('These are structural indicators, not verification of mathematical correctness.', 'These indicators describe document structure. Mathematical correctness has not been checked.')
(out/'README.md').write_text(doc)
print('description',len(doc),'bytes')

