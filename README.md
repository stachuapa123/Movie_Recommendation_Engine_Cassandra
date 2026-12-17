# Filmweb list → Wikipedia plots → embeddings (+ Cassandra 5.0)

Docker environment that:

1. runs **Apache Cassandra 5.0** (empty: no keyspace, no tables),
2. downloads the Kaggle dataset **jrobischon/wikipedia-movie-plots**,
3. keeps only the **346 films from `data/movie_list.csv`**,
4. embeds each film with **`nomic-ai/nomic-embed-text-v1.5`** (137M parameters, 768 dims, 2048-token context)
   using this sentence (prefixed with `search_document: `, as the model requires):

   ```
   The title of the movie is '<title>', The movie's genre is '<genre>', The movie is directed by '<director>', Here is the movie's plot: '<plot>'
   ```

5. saves the result to `data/output/movies_embedded.csv`, ready to load into Cassandra.

```
.
├── docker-compose.yml          # cassandra + embedder
├── docker-compose.gpu.yml      # optional NVIDIA GPU override
├── .env.example                # settings (copy to .env)
├── data/
│   └── movie_list.csv          # the 346 films: rank, title, year, aliases
└── python/
    ├── Dockerfile
    ├── requirements.txt
    └── src/
        ├── download_dataset.py # Kaggle -> data/raw/wiki_movie_plots_deduped.csv
        ├── select_movies.py    # match the list to the dataset (title + year)
        ├── embed.py            # build the sentences, embed, save CSV
        ├── load_cassandra.py   # load movie CSV rows into Cassandra
        ├── search_movies.py    # embed a user query and search Cassandra
        ├── demo_limits.py      # show the limits of vector search
        ├── pipeline.py         # download + embed
        └── check_cassandra.py  # read-only connection test
```
## How to run
## Load embeddings into Cassandra and search


```powershell
docker compose build embedder
docker compose up -d cassandra
docker compose ps
```

The embeddings are already in `data/output/movies_embedded.csv`, so there is no need
to run `src.pipeline` (it recalculates them, which takes several minutes on a CPU).

Wait until `docker compose ps` shows `healthy`, then open the Cassandra shell:

```powershell
docker exec -it cassandra cqlsh
```

Create the keyspace, table, and SAI vector index. The vector dimension must match
`dimension` in `data/output/embedding_info.json` (768 for the current model):

```sql
CREATE KEYSPACE IF NOT EXISTS movie_search
WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 1};

CREATE TABLE IF NOT EXISTS movie_search.movies (
    movie_id uuid PRIMARY KEY,
    title text,
    release_year int,
    director text,
    cast_members text,
    genre text,
    origin text,
    wiki_page text,
    plot text,
    rank int,
    embedding vector<float, 768>
);

CREATE CUSTOM INDEX IF NOT EXISTS movies_embedding_idx
ON movie_search.movies (embedding)
USING 'StorageAttachedIndex'
WITH OPTIONS = {'similarity_function': 'COSINE'};
```

Exit `cqlsh` with `exit`, then load the movie rows:

```powershell
docker compose run --rm embedder python -m src.load_cassandra
```

Save the rows from memory to disk, so Cassandra does not have to replay them on restart:

```powershell
docker exec cassandra nodetool flush movie_search
```

Search for the 3 most similar movies:

```powershell
docker compose run --rm -e TRUST_REMOTE_CODE=true embedder python -m src.search_movies "a hopeful prison drama about friendship"
docker compose run --rm -e TRUST_REMOTE_CODE=true embedder python -m src.search_movies "a science fiction movie about artificial intelligence becoming self-aware"
```

Each result starts with its `similarity_cosine()` score. Cassandra scales it to 0-1,
where 1 means the same direction. Compare scores with each other: they are not
percentages, and even a nonsense query returns its 3 nearest movies.

### Limits of vector search

```powershell
docker compose run --rm embedder python -m src.demo_limits
```

This runs one valid search and three that Cassandra rejects:

- **Wrong dimension**: the column is `vector<float, 768>`, so a vector with 384 numbers
  is refused.
- **Missing `LIMIT`**: `ANN OF` can rank every row by similarity, so Cassandra must know
  how many results to look for. The index search uses this number to decide when to
  stop, and the coordinator merges the best results from all nodes in memory.
- **`LIMIT` above 1000**: 1000 is the maximum for `ANN OF`.

### Stop

```powershell
docker compose down
```
The Cassandra table and index, and the movie rows, are set up once per local
Cassandra database. Search can then be run whenever needed.

## Quick start

```bash
cp .env.example .env        # optional; add KAGGLE_USERNAME / KAGGLE_KEY if the download asks

docker compose up -d cassandra      # wait until `docker compose ps` shows "healthy"
docker compose build embedder
docker compose run --rm -e LIMIT=20 embedder   # quick test on 20 films
docker compose run --rm embedder               # all 346 films (several minutes on CPU)

docker compose run --rm embedder python -m src.check_cassandra   # creates nothing
docker exec -it cassandra cqlsh
```

If `kagglehub` asks for credentials, create a token at kaggle.com → Settings → API
and put it in `.env`, **or** download the CSV in your browser and save it as
`data/raw/wiki_movie_plots_deduped.csv`.

## How the list is matched

Your list has no years, and many titles exist several times in the dataset
(e.g. *Crash*, *Heat*, *The Thing*, *Psycho*). So `data/movie_list.csv` stores
each film with its release year and alternative titles, and a film is matched by
**normalized title + year (±1)**.

Titles in the dataset are cleaned first, so the embedded sentence has a proper title:

| dataset title | cleaned |
|---|---|
| `Wolf of Wall Street, TheThe Wolf of Wall Street` | `The Wolf of Wall Street` |
| `Color Purple, The` | `The Color Purple` |
| `Room (2015 film)` | `Room` |

Tested against the real dataset: **346 / 346 matched, none by guessing**.
Check every decision in `data/output/match_report.csv`. To add or fix a film, edit
`movie_list.csv` (`aliases` takes several names separated by `;`).

## Long plots (2048-token limit)

Wikipedia plots are long: for these 346 films the median sentence is about 900 tokens
and the longest is about 2070. With `MAX_TOKENS=2048` almost every film fits whole;
only the one or two longest lose a few final words. `LONG_TEXT_POLICY` decides what
happens to texts over the limit:

| value | result |
|---|---|
| `truncate` (default) | all films; the model reads the first `MAX_TOKENS` tokens |
| `chunk` | all films; a plot over the limit is split into pieces, each piece is embedded with the same sentence pattern, and the vectors are averaged |
| `skip` | only the films that fit; the rest are listed in `skipped_too_long.csv` |

Long inputs use a lot of memory on CPU, which is why `BATCH_SIZE` defaults to 8.

## Output

`data/output/`:

- `movies_embedded.csv` (UTF-8, comma-separated, text fields quoted when needed):
  `movie_id` (stable UUID), `title`, `release_year`, `director`, `cast`, `genre`, `origin`,
  `wiki_page`, `plot`, `rank`, `tokens`, `chunks`, `embedding`.
  Each vector is one field written as a CQL list literal: `"[0.03163594, 0.02273964, ...]"`
  (exact float32 values). An empty field means no vector (`null`).
- `embedding_info.json`: model, dimension (`vector<float, 768>`), query prefix
- `match_report.csv`, `skipped_too_long.csv`

Vectors are normalized, so use `similarity_function: COSINE` in Cassandra.
When you embed a **search query** with nomic, add the prefix stored in
`embedding_info.json` (`search_query: `); documents were embedded with `search_document: `.

`EMBED_MODE=separate` adds separate `title_embedding`, `genre_embedding` and `plot_embedding`
columns (`both` = all of them). Films with unknown genre get a `null` genre vector.

Reading it back in Python:

```python
import json, pandas as pd
df = pd.read_csv("data/output/movies_embedded.csv")
df["embedding"] = df["embedding"].map(json.loads)   # str -> list of 768 floats
```

## Other settings (`.env`)

| setting | default | meaning |
|---|---|---|
| `MODEL_NAME` | `nomic-ai/nomic-embed-text-v1.5` | any sentence-transformers model from Hugging Face |
| `MAX_TOKENS` | `2048` | model input limit (prefix included) |
| `BATCH_SIZE` | `8` | texts per batch; lower it if you run out of memory |
| `TRUST_REMOTE_CODE` | `true` | run the model's own code from Hugging Face (always on for nomic) |
| `USE_MOVIE_LIST` | `true` | `false` = embed the whole dataset (~34k films) |
| `LIMIT` | `0` | embed only the first N films (testing) |

## Reset

```bash
docker compose down        # stop containers
docker compose down -v     # also delete Cassandra data and the model cache
rm -rf data/output         # delete embeddings
```
