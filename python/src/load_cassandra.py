import csv
import json
import uuid

from cassandra.cluster import Cluster


CSV_PATH = "/data/output/movies_embedded.csv"
HOST = "cassandra"
PORT = 9042
EXPECTED_DIMENSION = 768


def main():
    cluster = Cluster([HOST], port=PORT)

    try:
        session = cluster.connect("movie_search")

        insert = session.prepare("""
            INSERT INTO movies (
                movie_id, title, release_year, director, cast_members,
                genre, origin, wiki_page, plot, rank, embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """)

        with open(CSV_PATH, encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                vector = json.loads(row["embedding"])

                if len(vector) != EXPECTED_DIMENSION:
                    raise ValueError(
                        f"{row['title']}: expected {EXPECTED_DIMENSION} numbers, "
                        f"got {len(vector)}"
                    )

                session.execute(insert, (
                    uuid.UUID(row["movie_id"]),
                    row["title"],
                    int(row["release_year"]),
                    row["director"] or None,
                    row["cast"] or None,
                    row["genre"] or None,
                    row["origin"] or None,
                    row["wiki_page"] or None,
                    row["plot"] or None,
                    int(row["rank"]),
                    [float(value) for value in vector],
                ))

        print("Finished loading movie rows into Cassandra.")

    finally:
        cluster.shutdown()


if __name__ == "__main__":
    main()