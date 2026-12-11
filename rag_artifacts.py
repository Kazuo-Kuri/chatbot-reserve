"""Build and verify a matching corpus, vector file and FAISS index."""
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np

MODEL = "text-embedding-3-small"


def corpus_digest(corpus):
    return hashlib.sha256(json.dumps(corpus, ensure_ascii=False).encode()).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_artifacts(corpus, vector_path, index_path):
    manifest = json.loads(Path(index_path + ".manifest.json").read_text(encoding="utf-8"))
    vector_bytes = Path(vector_path).read_bytes()
    index_bytes = Path(index_path).read_bytes()
    if manifest != {"model": MODEL, "corpus": corpus_digest(corpus),
                    "vectors": hashlib.sha256(vector_bytes).hexdigest(),
                    "index": hashlib.sha256(index_bytes).hexdigest()}:
        raise ValueError(f"RAG artifacts do not match the published corpus: {index_path}")
    vectors = np.load(io.BytesIO(vector_bytes), allow_pickle=False)
    index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype=np.uint8))
    if (vectors.dtype != np.float32 or vectors.shape != (len(corpus), 1536)
            or not np.isfinite(vectors).all() or index.ntotal != len(corpus)
            or index.d != 1536 or index.metric_type != faiss.METRIC_L2
            or not np.array_equal(index.reconstruct_n(0, index.ntotal), vectors)):
        raise ValueError(f"Invalid RAG artifacts: {index_path}")
    return vectors, index


def build(client, corpus, vector_path, index_path):
    embeddings = []
    for start in range(0, len(corpus), 64):
        batch = corpus[start:start + 64]
        response = client.embeddings.create(model=MODEL, input=batch)
        rows = sorted(response.data, key=lambda row: row.index)
        if [row.index for row in rows] != list(range(len(batch))):
            raise ValueError("Incomplete corpus embeddings")
        embeddings.extend(row.embedding for row in rows)
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.shape != (len(corpus), 1536) or not np.isfinite(vectors).all():
        raise ValueError("Invalid corpus embeddings")
    index = faiss.IndexFlatL2(1536)
    index.add(vectors)
    with TemporaryDirectory(dir=Path(index_path).parent) as directory:
        v, f = (str(Path(directory) / Path(p).name) for p in (vector_path, index_path))
        np.save(v, vectors)
        faiss.write_index(index, f)
        manifest = {"model": MODEL, "corpus": corpus_digest(corpus), "vectors": digest(v), "index": digest(f)}
        Path(f + ".manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
        load_artifacts(corpus, v, f)
        for src, dst in ((v, vector_path), (f, index_path), (f + ".manifest.json", index_path + ".manifest.json")):
            os.replace(src, dst)


def main():
    from dotenv import load_dotenv
    from openai import OpenAI
    from rag_corpus import load_corpora

    load_dotenv()
    if sys.argv[1:] not in ([], ["reserve"]):
        raise SystemExit("Usage: python rag_artifacts.py [reserve]")
    corpora = load_corpora()
    reserve = sys.argv[1:] == ["reserve"]
    prefix = "reserve_" if reserve else ""
    build(OpenAI(), corpora[9 if reserve else 4],
          f"data/{prefix}vector_data.npy", f"data/{prefix}index.faiss")


if __name__ == "__main__":
    main()
