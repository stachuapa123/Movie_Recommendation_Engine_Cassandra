"""Create keyspace/table, load movies_embedded.csv into Cassandra, and build SAI indexes."""
import json
import os
import uuid
from pathlib import Path

import pandas as pd
from cassandra.cluster import Cluster

HOST = os.getenv("CASSANDRA_HOST", "cassandra")
PORT = int(os.getenv("CASSANDRA_PORT", "9042"))
CSV_PATH = Path(os.getenv("OUT_DIR", "/data/output")) / "movies_embedded.csv"


def main() -> None:
    if not CSV_PATH.exists():
        raise SystemExit(f"[load] Brak pliku {CSV_PATH}. Uruchom najpierw src.pipeline.")

    df = pd.read_csv(CSV_PATH)
    cluster = Cluster([HOST], port=PORT)
    session = cluster.connect()

    session.execute("""
        CREATE KEYSPACE IF NOT EXISTS movies_ks
        WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 1}
    """)
    session.execute("""
        CREATE TABLE IF NOT EXISTS movies_ks.movies (
            movie_id     uuid PRIMARY KEY,
            title        text,
            release_year int,
            director     text,
            cast         text,
            genre        text,
            origin       text,
            wiki_page    text,
            plot         text,
            rank         int,
            tokens       int,
            chunks       int,
            embedding    vector<float, 768>
        )
    """)

    session.execute("DROP INDEX IF EXISTS movies_ks.movies_embedding_sai")

    stmt = session.prepare("""
        INSERT INTO movies_ks.movies (
            movie_id, title, release_year, director, cast,
            genre, origin, wiki_page, plot, rank, tokens, chunks, embedding
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """)

    for _, r in df.iterrows():
        session.execute(stmt, (
            uuid.UUID(str(r["movie_id"])),
            "" if pd.isna(r["title"]) else str(r["title"]),
            None if pd.isna(r["release_year"]) else int(r["release_year"]),
            "" if pd.isna(r["director"]) else str(r["director"]),
            "" if pd.isna(r["cast"]) else str(r["cast"]),
            "" if pd.isna(r["genre"]) else str(r["genre"]),
            "" if pd.isna(r["origin"]) else str(r["origin"]),
            "" if pd.isna(r["wiki_page"]) else str(r["wiki_page"]),
            "" if pd.isna(r["plot"]) else str(r["plot"]),
            None if pd.isna(r["rank"]) else int(r["rank"]),
            None if pd.isna(r["tokens"]) else int(r["tokens"]),
            None if pd.isna(r["chunks"]) else int(r["chunks"]),
            None if pd.isna(r["embedding"]) else [float(x) for x in json.loads(str(r["embedding"]))],
        ))

    session.execute("""
        CREATE INDEX IF NOT EXISTS movies_embedding_sai
        ON movies_ks.movies (embedding)
        USING 'sai'
        WITH OPTIONS = { 'similarity_function': 'COSINE' }
    """)
    session.execute("""
        CREATE INDEX IF NOT EXISTS movies_year_sai
        ON movies_ks.movies (release_year)
        USING 'sai'
    """)

    count = session.execute("SELECT COUNT(*) FROM movies_ks.movies").one().count
    print(f"[load] Gotowe! Wierszy w movies_ks.movies: {count}")
    cluster.shutdown()


if __name__ == "__main__":
    main()
