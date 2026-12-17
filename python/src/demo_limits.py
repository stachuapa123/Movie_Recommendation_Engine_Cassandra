"""Show the limits of Cassandra vector search. Read-only: changes nothing.

Runs one valid search and three invalid ones, and prints what Cassandra answers.
No model is needed: the vector of a stored movie is used as the query.
"""
import os

from cassandra import InvalidRequest
from cassandra.cluster import Cluster

HOST = os.getenv("CASSANDRA_HOST", "cassandra")
PORT = int(os.getenv("CASSANDRA_PORT", "9042"))
KEYSPACE = "movie_search"


def run_test(session, name: str, vector: list[float], limit: str) -> None:
    print(f"\n=== {name} ===")
    print(f"... ORDER BY embedding ANN OF [{len(vector)} numbers] {limit}".rstrip())
    try:
        rows = session.execute(
            f"SELECT title FROM movies ORDER BY embedding ANN OF {vector} {limit}"
        )
        print("OK:", ", ".join(row.title for row in rows))
    except InvalidRequest as exc:
        print("REJECTED:", exc)


def main() -> None:
    cluster = Cluster([HOST], port=PORT)
    try:
        session = cluster.connect(KEYSPACE)
        movie = session.execute("SELECT title, embedding FROM movies LIMIT 1").one()
        if movie is None:
            raise SystemExit("The table is empty. Run src.load_cassandra first.")

        vector = list(movie.embedding)
        print(f"Query vector: the movie {movie.title!r}")

        run_test(session, "Valid search", vector, "LIMIT 3")
        run_test(session, "Wrong dimension", vector[:384], "LIMIT 3")
        run_test(session, "Missing LIMIT", vector, "")
        run_test(session, "LIMIT above 1000", vector, "LIMIT 1001")
    finally:
        cluster.shutdown()


if __name__ == "__main__":
    main()
