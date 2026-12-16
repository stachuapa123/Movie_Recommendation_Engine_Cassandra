# Cassandra 5.0 Vector Search - Live Demo

## 1. Schemat i zaladowanie danych

    docker compose up -d cassandra
    docker compose build embedder
    docker compose run --rm embedder python -m src.load_cassandra

Podglad tabeli i danych w cqlsh:

    docker exec cassandra cqlsh -e "DESCRIBE TABLE movies_ks.movies;"
    docker exec cassandra cqlsh -e "SELECT rank, title, release_year, genre, tokens FROM movies_ks.movies LIMIT 10;"
    docker exec cassandra cqlsh -e "DESCRIBE INDEX movies_ks.movies_embedding_sai;"

## 2. Wygenerowanie zapytan testowych (wektor filmu Inception)

    docker cp data/output/movies_embedded.csv cassandra:/tmp/movies_embedded.csv
    docker exec cassandra python3 -c "
    import csv
    with open('/tmp/movies_embedded.csv', encoding='utf-8') as f:
        row = next(r for r in csv.DictReader(f) if r['title'] == 'Inception')
    v = row['embedding']
    open('/tmp/1_bez_limit.cql', 'w').write(f'SELECT title, release_year FROM movies_ks.movies ORDER BY embedding ANN OF {v};\n')
    open('/tmp/2_limit_1001.cql', 'w').write(f'SELECT title, release_year FROM movies_ks.movies ORDER BY embedding ANN OF {v} LIMIT 1001;\n')
    open('/tmp/3_poprawne.cql', 'w').write(f'SELECT title, release_year, genre, similarity_cosine(embedding, {v}) AS score FROM movies_ks.movies ORDER BY embedding ANN OF {v} LIMIT 6;\n')
    open('/tmp/4_hybrid.cql', 'w').write(f'SELECT title, release_year, genre, similarity_cosine(embedding, {v}) AS score FROM movies_ks.movies WHERE release_year >= 2010 ORDER BY embedding ANN OF {v} LIMIT 5;\n')
    "

## 3. Testy na zywo (SAI + wymog LIMIT)

    docker exec cassandra cqlsh -f /tmp/1_bez_limit.cql
    docker exec cassandra cqlsh -f /tmp/2_limit_1001.cql
    docker exec cassandra cqlsh -f /tmp/3_poprawne.cql
    docker exec cassandra cqlsh -f /tmp/4_hybrid.cql
    docker exec cassandra cqlsh -e "TRACING ON; SOURCE '/tmp/3_poprawne.cql';" | grep -v "Parsing SELECT" | sed 's/  */ /g' | sed 's/-\{10,\}/---/g'

## 4. Wyszukiwanie semantyczne dowolnym tekstem

    docker compose run --rm embedder python -c "
    import os
    from cassandra.cluster import Cluster
    from src.embed import MODEL_NAME, load_model, prefixes_for

    prompt = 'a lonely robot on Earth learns to love'
    model = load_model()
    _, q_prefix = prefixes_for(MODEL_NAME)
    vec = model.encode([q_prefix + prompt], normalize_embeddings=True)[0].tolist()

    cluster = Cluster([os.getenv('CASSANDRA_HOST', 'cassandra')])
    session = cluster.connect('movies_ks')
    stmt = session.prepare('SELECT title, release_year, genre, similarity_cosine(embedding, ?) AS score FROM movies ORDER BY embedding ANN OF ? LIMIT 5')
    for r in session.execute(stmt, [vec, vec]):
        print(f'{r.score:.4f} | {r.title} ({r.release_year}) [{r.genre}]')
    cluster.shutdown()
    "

## 5. Dlaczego klauzula LIMIT jest konieczna przy ANN OF?

1. Sharding i lokalnosc SAI: Dane sa rozproszone po kluczu partycji (movie_id, token ring), a indeks SAI jest lokalny dla kazdej SSTable na kazdym wezle - kolejnosc wektorowa nie pokrywa sie z tokenami.
2. Scatter-Gather i pamiec Koordynatora: Koordynator odpytuje caly pierscien tokenow, zbiera lokalne top-k z wezlow i scala je w RAM. Bez LIMIT musialby pobrac i posortowac caly klaster (OOM); stad twardy limit max 1000.
3. Brak paginacji: Zwykly SELECT stronicuje po kolei po tokenach, a przy ANN kolejny sasiad moze lezec na dowolnym juz odwiedzonym wezle.
4. Algorytm grafowy (JVector / HNSW): Przeszukiwanie grafu potrzebuje k z gory jako rozmiaru kolejki kandydatow i warunku stopu.
