"""Content-addressed CPU embeddings of title and lead. Only for discovery, never a merge rule."""

from common import *
import sqlite3, multiprocessing as mp

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def lead(r):
    return (r["title"][:240] + "\n" + r["body"][:1200]).strip()


def init():
    global tok, sess, np
    import numpy as np, onnxruntime as ort
    from tokenizers import Tokenizer

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(C / "encoder/model_quint8_avx2.onnx"), opt, providers=["CPUExecutionProvider"]
    )
    tok = Tokenizer.from_file(str(C / "encoder/tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.enable_padding()


def vectors(texts):
    enc = tok.encode_batch(texts)
    ids = np.array([x.ids for x in enc], dtype=np.int64)
    mask = np.array([x.attention_mask for x in enc], dtype=np.int64)
    a = sess.run(None, dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids)))[0]
    features = (a * mask[:, :, None]).sum(1)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-9)
    return [(dig(t), v.astype("float16").tobytes()) for t, v in zip(texts, features)]


def build():
    db = sqlite3.connect(C / "embeddings.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS vectors(hash TEXT PRIMARY KEY,v BLOB) WITHOUT ROWID")
    seen = {x for (x,) in db.execute("SELECT hash FROM vectors")}

    def stream():
        batch = []
        for f in sorted((D / "raw_data").glob("*.jsonl")) + sorted(N.glob("*.jsonl")):
            for r in lines(f):
                t = lead(r)
                h = dig(t)
                if h in seen:
                    continue
                seen.add(h)
                batch.append(t)
                if len(batch) == 32:
                    yield batch
                    batch = []
        if batch:
            yield batch

    with mp.get_context("fork").Pool(10, initializer=init) as pool:
        for i, items in enumerate(pool.imap(vectors, stream())):
            db.executemany("INSERT INTO vectors VALUES(?,?)", items)
            if i % 200 == 0:
                db.commit()
                print(i * 32)
    db.commit()
    print("vectors", db.execute("SELECT count(*) from vectors").fetchone())


if __name__ == "__main__":
    build()
