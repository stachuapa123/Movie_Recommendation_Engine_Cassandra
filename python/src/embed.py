"""Embed the movies from data/movie_list.csv (title, genre, director and plot).

Text pattern (EMBED_MODE=combined):
  The title of the movie is '<title>', The movie's genre is '<genre>', The movie is directed by '<director>',
  Here is the movie's plot: '<plot>'

Texts longer than the model limit (MAX_TOKENS, default 2048 = nomic-embed-text-v1.5 native context;
the document prefix is counted too) are handled by LONG_TEXT_POLICY:
  truncate  (default) the model cuts the text at MAX_TOKENS
  chunk     split the plot into <=MAX_TOKENS pieces (same sentence pattern), embed each, average them
  skip      ignore the movie (listed in data/output/skipped_too_long.csv)

Output (in /data/output):
  movies_embedded.csv       one row per movie, metadata + embedding column(s);
                            vectors are written as CQL list literals: [0.0123, -0.0456, ...]
  embedding_info.json       model, vector dimension, mode, query prefix hint
  match_report.csv          how each title of the list was matched
"""
import json
import os
import re
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

RAW_CSV = Path(os.getenv("RAW_DIR", "/data/raw")) / "wiki_movie_plots_deduped.csv"
OUT_DIR = Path(os.getenv("OUT_DIR", "/data/output"))

MODEL_NAME = os.getenv("MODEL_NAME", "nomic-ai/nomic-embed-text-v1.5")
EMBED_MODE = os.getenv("EMBED_MODE", "combined").strip().lower()
LONG_TEXT_POLICY = os.getenv("LONG_TEXT_POLICY", "truncate").strip().lower()
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2048"))
USE_MOVIE_LIST = os.getenv("USE_MOVIE_LIST", "true").lower() in {"1", "true", "yes"}
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
LIMIT = int(os.getenv("LIMIT", "0") or 0)
DEVICE = os.getenv("DEVICE") or None
# nomic-embed models ship their own model code on Hugging Face, so they always need it
TRUST_REMOTE_CODE = (os.getenv("TRUST_REMOTE_CODE", "false").lower() in {"1", "true", "yes"}
                     or "nomic-embed" in MODEL_NAME.lower())

SEPARATE_FIELDS = ["title", "genre", "plot"]
COLUMN_MAP = {
    "Release Year": "release_year",
    "Title": "title",
    "Origin/Ethnicity": "origin",
    "Director": "director",
    "Cast": "cast",
    "Genre": "genre",
    "Wiki Page": "wiki_page",
    "Plot": "plot",
}
MISSING = {"", "unknown", "nan", "none", "n/a", "-"}


# ---------------------------------------------------------------- prefixes
def prefixes_for(model_name: str) -> tuple[str, str]:
    """(document_prefix, query_prefix) recommended by the model authors."""
    name = model_name.lower()
    if "e5" in name:
        return "passage: ", "query: "
    if "nomic-embed" in name:
        return "search_document: ", "search_query: "
    if "bge" in name and "-en" in name:
        return "", "Represent this sentence for searching relevant passages: "
    return "", ""


# ---------------------------------------------------------------- cleaning
def _clean(value) -> str:
    if pd.isna(value):
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    return "" if text.lower() in MISSING else text


def _clean_title(value) -> str:
    """Fix Wikipedia-list artifacts in titles.

    'Wolf of Wall Street, TheThe Wolf of Wall Street' -> 'The Wolf of Wall Street'
    'Color Purple, The' -> 'The Color Purple'
    'Room (2015 film)' -> 'Room'
    'Star Wars Episode IV: A New Hope (aka Star Wars)' -> 'Star Wars Episode IV: A New Hope'
    """
    t = _clean(value)
    m = re.match(r"^(?P<x>.+), (?P<art>The|A|An)(?P=art) (?P=x)$", t)
    if m:
        t = f"{m['art']} {m['x']}"
    m = re.match(r"^(?P<x>.+), (?P<art>The|A|An)$", t)
    if m:
        t = f"{m['art']} {m['x']}"
    t = re.sub(r"\s*\((\d{4} )?film\)$", "", t)
    t = re.sub(r"\s*\(aka [^)]*\)$", "", t)
    return t.strip()


def _clean_plot(value) -> str:
    if pd.isna(value):
        return ""
    text = re.sub(r"\[\d+\]", "", str(value))  # Wikipedia citation marks [1]
    return re.sub(r"\s+", " ", text).strip()


def load_movies() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV).rename(columns=COLUMN_MAP)
    for col in ["origin", "director", "cast", "genre", "wiki_page"]:
        df[col] = df[col].map(_clean)
    df["title"] = df["title"].map(_clean_title)
    df["plot"] = df["plot"].map(_clean_plot)
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").astype("Int64")

    # Stable id for Cassandra later (same movie -> same uuid on every run)
    key = df["wiki_page"].where(df["wiki_page"] != "", df["title"] + "|" + df["release_year"].astype(str))
    df["movie_id"] = key.map(lambda k: str(uuid.uuid5(uuid.NAMESPACE_URL, k)))
    df = df[(df["title"] != "") & (df["plot"] != "")]
    df = df.drop_duplicates(subset="movie_id").reset_index(drop=True)
    cols = ["movie_id", "title", "release_year", "director", "cast", "genre", "origin", "wiki_page", "plot"]
    return df[cols]


# ---------------------------------------------------------------- texts
def text_parts(title: str, genre: str, director: str) -> tuple[str, str]:
    """The sentence pattern = header + plot + footer."""
    header = (f"The title of the movie is '{title}', The movie's genre is '{genre or 'unknown'}', "
              f"The movie is directed by '{director or 'unknown'}', "
              f"Here is the movie's plot: '")
    return header, "'"


class TokenCounter:
    def __init__(self, tokenizer, prefix: str = ""):
        self.tok = tokenizer
        self.prefix = prefix  # document prefix (e.g. 'search_document: ') is part of the model input

    def full(self, text: str) -> int:  # with prefix and [CLS]/[SEP], as the model sees it
        return len(self.tok(self.prefix + text, add_special_tokens=True, truncation=False)["input_ids"])

    def bare(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False, truncation=False)["input_ids"])


def split_plot(plot: str, header: str, footer: str, tc: TokenCounter, max_tokens: int) -> list[str]:
    """Split the plot on sentence boundaries so that header + piece + footer <= max_tokens."""
    budget = max_tokens - tc.full(header + footer) - 4  # small safety margin
    sentences = re.split(r"(?<=[.!?])\s+", plot)
    chunks, cur, cur_n = [], [], 0

    def flush():
        nonlocal cur, cur_n
        if cur:
            chunks.append(" ".join(cur))
        cur, cur_n = [], 0

    for s in sentences:
        n = tc.bare(s)
        if n > budget:  # one very long sentence: split it by words
            flush()
            for w in s.split():
                wn = tc.bare(w)
                if cur_n + wn > budget:
                    flush()
                cur.append(w)
                cur_n += wn
            flush()
        elif cur_n + n > budget:
            flush()
            cur, cur_n = [s], n
        else:
            cur.append(s)
            cur_n += n
    flush()
    return [header + c + footer for c in chunks]


def build_jobs(df: pd.DataFrame, tc: TokenCounter) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Decide which text(s) to embed for each movie.

    Returns (kept movies, {column: [texts of movie 1, texts of movie 2, ...]}, skipped movies).
    """
    columns: dict[str, list[list[str]]] = {}
    if EMBED_MODE in {"combined", "both"}:
        columns["embedding"] = []
    if EMBED_MODE in {"separate", "both"}:
        for f in SEPARATE_FIELDS:
            columns[f"{f}_embedding"] = []

    def texts_for(h: str, plot: str, f: str) -> list[str]:
        if LONG_TEXT_POLICY == "chunk" and tc.full(h + plot + f) > MAX_TOKENS:
            return split_plot(plot, h, f, tc, MAX_TOKENS)
        return [h + plot + f]

    keep, skipped, n_tokens = [], [], []
    for i, r in df.iterrows():
        header, footer = text_parts(r["title"], r["genre"], r["director"])
        n = tc.full(header + r["plot"] + footer)
        too_long = n > MAX_TOKENS or (EMBED_MODE != "combined" and tc.full(r["plot"]) > MAX_TOKENS)

        if too_long and LONG_TEXT_POLICY == "skip":
            skipped.append({"title": r["title"], "release_year": r["release_year"], "tokens": n})
            continue

        if "embedding" in columns:
            columns["embedding"].append(texts_for(header, r["plot"], footer))
        if "plot_embedding" in columns:
            columns["title_embedding"].append([r["title"]])
            columns["genre_embedding"].append([r["genre"]] if r["genre"] else [])
            columns["plot_embedding"].append(texts_for("", r["plot"], ""))
        keep.append(i)
        n_tokens.append(n)

    kept = df.loc[keep].assign(tokens=n_tokens).reset_index(drop=True)
    main_col = "embedding" if "embedding" in columns else "plot_embedding"
    kept["chunks"] = [len(t) for t in columns[main_col]]
    return kept, columns, pd.DataFrame(skipped, columns=["title", "release_year", "tokens"])


# ---------------------------------------------------------------- embedding
def load_model():
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # silence "sequence longer than max length" warnings
    if not os.environ.get("HF_TOKEN"):
        os.environ.pop("HF_TOKEN", None)
    model = SentenceTransformer(MODEL_NAME, device=DEVICE, trust_remote_code=TRUST_REMOTE_CODE)
    model.max_seq_length = min(MAX_TOKENS, model.max_seq_length or MAX_TOKENS)
    return model


def vector_to_text(v) -> str:
    """float32 vector -> '[0.0123, -0.0456, ...]' (shortest exact float32 digits); None -> ''."""
    if v is None:
        return ""
    return "[" + ", ".join(map(str, np.asarray(v, dtype=np.float32))) + "]"


def encode_groups(model, groups: list[list[str]], doc_prefix: str) -> list:
    """Encode every text, average the pieces of each movie and re-normalize.

    A movie without text (e.g. unknown genre in separate mode) gets None -> null in Cassandra.
    """
    flat = [doc_prefix + t for g in groups for t in g]
    if not flat:
        return [None] * len(groups)
    vecs = model.encode(flat, batch_size=BATCH_SIZE, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    out, pos = [], 0
    for g in groups:
        if not g:
            out.append(None)
            continue
        v = vecs[pos:pos + len(g)].mean(axis=0)
        pos += len(g)
        out.append((v / np.linalg.norm(v)).astype(np.float32))
    return out


def run() -> Path:
    if EMBED_MODE not in {"combined", "separate", "both"}:
        raise SystemExit(f"EMBED_MODE must be combined, separate or both (got '{EMBED_MODE}')")
    if LONG_TEXT_POLICY not in {"skip", "chunk", "truncate"}:
        raise SystemExit(f"LONG_TEXT_POLICY must be skip, chunk or truncate (got '{LONG_TEXT_POLICY}')")
    if not RAW_CSV.exists():
        raise SystemExit(f"{RAW_CSV} not found - run download first.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_movies()
    if USE_MOVIE_LIST:
        from src.select_movies import select
        df = select(df, OUT_DIR)
    if LIMIT > 0:
        df = df.head(LIMIT)

    start = time.time()
    model = load_model()
    dim = model.get_sentence_embedding_dimension()
    doc_prefix, query_prefix = prefixes_for(MODEL_NAME)
    print(f"[embed] model={MODEL_NAME} dim={dim} max_tokens={model.max_seq_length} "
          f"mode={EMBED_MODE} long_text_policy={LONG_TEXT_POLICY} device={model.device}")

    kept, columns, skipped = build_jobs(df, TokenCounter(model.tokenizer, doc_prefix))
    skipped.to_csv(OUT_DIR / "skipped_too_long.csv", index=False)
    print(f"[embed] {len(kept)} movies to embed, {len(skipped)} skipped as longer than {MAX_TOKENS} tokens")
    if LONG_TEXT_POLICY == "chunk":
        print(f"[embed] {int(kept['chunks'].sum())} text pieces in total (long plots are split)")
    if kept.empty:
        raise SystemExit("[embed] Nothing to embed.")

    out = kept.copy()
    for col, groups in columns.items():
        print(f"[embed] encoding {col} ...")
        out[col] = [vector_to_text(v) for v in encode_groups(model, groups, doc_prefix)]

    out_file = OUT_DIR / "movies_embedded.csv"
    out.to_csv(out_file, index=False, encoding="utf-8")

    info = {
        "model_name": MODEL_NAME,
        "dimension": dim,
        "cassandra_type": f"vector<float, {dim}>",
        "embed_mode": EMBED_MODE,
        "long_text_policy": LONG_TEXT_POLICY,
        "max_tokens": model.max_seq_length,
        "embedding_columns": list(columns),
        "rows": len(out),
        "skipped_too_long": len(skipped),
        "normalized": True,
        "suggested_similarity_function": "COSINE",
        "document_prefix": doc_prefix,
        "query_prefix": query_prefix,
        "text_pattern": "The title of the movie is '<title>', The movie's genre is <genre>, "
                        "The movie is directed by <director>, Here is the movie's plot: '<plot>'",
    }
    (OUT_DIR / "embedding_info.json").write_text(json.dumps(info, indent=2))
    print(f"[embed] Done in {time.time() - start:.0f}s -> {out_file}")
    print(json.dumps(info, indent=2))
    return out_file


if __name__ == "__main__":
    run()
