# Filmweb list → Wikipedia plots → embeddings (+ Cassandra 5.0)

Docker environment that:

1. runs **Apache Cassandra 5.0** (empty: no keyspace, no tables),
2. downloads the Kaggle dataset **jrobischon/wikipedia-movie-plots**,
3. keeps only the **346 films from `data/movie_list.csv`**,
4. embeds each film with **`BAAI/bge-small-en-v1.5`** (BERT-style, 33M parameters, 384 dims, 512 tokens)
   using this sentence:

   ```
   The title of the movie is '<title>', The movie's genre is '<genre>', Here is the movie's plot: '<plot>'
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
        ├── pipeline.py         # download + embed
        └── check_cassandra.py  # read-only connection test
```

## Quick start

```bash
cp .env.example .env        # optional; add KAGGLE_USERNAME / KAGGLE_KEY if the download asks

docker compose up -d cassandra      # wait until `docker compose ps` shows "healthy"
docker compose build embedder
docker compose run --rm -e LIMIT=20 embedder   # quick test on 20 films
docker compose run --rm embedder               # all 346 films (about 1-2 min on CPU)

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

## Long plots (512-token limit)

Most Wikipedia plots are long: for these 346 films, the median sentence is about
900 tokens and only 15 fit in 512. `LONG_TEXT_POLICY` decides what happens:

| value | result |
|---|---|
| `truncate` (default) | all 346 films; the model reads the first 512 tokens (title, genre and roughly the first half of the plot) |
| `chunk` | all 346 films; the plot is split into ≤512-token pieces, each piece is embedded with the same sentence pattern, and the vectors are averaged (756 pieces) |
| `skip` | only the 15 films that fit; the rest are listed in `skipped_too_long.csv` |

## Output

`data/output/`:

- `movies_embedded.csv` (UTF-8, comma-separated, text fields quoted when needed):
  `movie_id` (stable UUID), `title`, `release_year`, `director`, `cast`, `genre`, `origin`,
  `wiki_page`, `plot`, `rank`, `tokens`, `chunks`, `embedding`.
  Each vector is one field written as a CQL list literal: `"[0.03163594, 0.02273964, ...]"`
  (exact float32 values). An empty field means no vector (`null`).
- `embedding_info.json`: model, dimension (`vector<float, 384>`), query prefix
- `match_report.csv`, `skipped_too_long.csv`

Vectors are normalized, so use `similarity_function: COSINE` in Cassandra.
When you embed a **search query** with bge, add the prefix stored in
`embedding_info.json` (`Represent this sentence for searching relevant passages: `).

`EMBED_MODE=separate` adds separate `title_embedding`, `genre_embedding` and `plot_embedding`
columns (`both` = all of them). Films with unknown genre get a `null` genre vector.

Reading it back in Python:

```python
import json, pandas as pd
df = pd.read_csv("data/output/movies_embedded.csv")
df["embedding"] = df["embedding"].map(json.loads)   # str -> list of 384 floats
```

## Other settings (`.env`)

| setting | default | meaning |
|---|---|---|
| `MODEL_NAME` | `BAAI/bge-small-en-v1.5` | any sentence-transformers model from Hugging Face |
| `MAX_TOKENS` | `512` | model input limit |
| `USE_MOVIE_LIST` | `true` | `false` = embed the whole dataset (~34k films) |
| `LIMIT` | `0` | embed only the first N films (testing) |

## Reset

```bash
docker compose down        # stop containers
docker compose down -v     # also delete Cassandra data and the model cache
rm -rf data/output         # delete embeddings
```
