CREATE KEYSPACE IF NOT EXISTS movies_ks
WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 1};

USE movies_ks;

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
);

CREATE INDEX IF NOT EXISTS movies_embedding_sai
ON movies_ks.movies (embedding)
USING 'sai'
WITH OPTIONS = { 'similarity_function': 'COSINE' };

CREATE INDEX IF NOT EXISTS movies_year_sai
ON movies_ks.movies (release_year)
USING 'sai';
