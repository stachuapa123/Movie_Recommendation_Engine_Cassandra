# python/src/search_movies.py

import json
import os
import sys
from pathlib import Path

from cassandra.cluster import Cluster
from sentence_transformers import SentenceTransformer


INFO_FILE = Path("/data/output/embedding_info.json")

KEYSPACE = "movie_search"  # Change this to the keyspace Part 1 creates.
TABLE = "movies"            # Change this if Part 1 chooses another table name.

HOST = os.getenv("CASSANDRA_HOST", "cassandra")
PORT = int(os.getenv("CASSANDRA_PORT", "9042"))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            'Usage: python -m src.search_movies "words describing a movie"'
        )

    # Join the command-line words into one search question.
    user_text = " ".join(sys.argv[1:])

    # Read the settings recorded when the movie vectors were generated.
    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    model_name = info["model_name"]
    query_prefix = info["query_prefix"]
    dimension = info["dimension"]

    # Load the same pretrained model used for the movie catalog.
    trust_remote_code = os.getenv("TRUST_REMOTE_CODE", "false").lower() in {
    "1", "true", "yes"
    }
    model = SentenceTransformer(
        model_name,
        trust_remote_code=trust_remote_code,
    )

    # Convert the user's text to a normalized vector, using the query prefix.
    query_vector = model.encode(
        query_prefix + user_text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # Check that the generated vector matches the catalog's vector size.
    if len(query_vector) != dimension:
        raise ValueError(
            f"Expected a {dimension}-number vector, got {len(query_vector)}"
        )

    # Connect to the Cassandra service on the Docker Compose network.
    cluster = Cluster([HOST], port=PORT)

    try:
        session = cluster.connect(KEYSPACE)

        # ANN OF finds the three nearest movies; similarity_cosine shows the score.
        cql = f"""
            SELECT title, release_year, genre,
                   similarity_cosine(embedding, ?) AS score
            FROM {TABLE}
            ORDER BY embedding ANN OF ?
            LIMIT 3
        """
        statement = session.prepare(cql)

        # The vector is bound twice: once for the score, once for ANN OF.
        vector = query_vector.tolist()
        rows = session.execute(
            statement,
            [vector, vector],
        )

        print(f"Search: {user_text!r}\n")
        for row in rows:
            print(f"{row.score:.4f} | {row.title} ({row.release_year}) — {row.genre}")

    finally:
        # Close the connection even if the query or printing fails.
        cluster.shutdown()


if __name__ == "__main__":
    main()