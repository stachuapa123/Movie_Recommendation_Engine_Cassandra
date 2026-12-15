"""Pick only the movies from data/movie_list.csv out of the Kaggle dataset.

Matching: normalized title (or one of its aliases) + release year within +-1.
If that fails, a fuzzy title match within the same years is tried.
Writes data/output/match_report.csv so you can check every decision.
"""
import difflib
import os
import re
import unicodedata
from pathlib import Path

import pandas as pd

MOVIE_LIST = Path(os.getenv("MOVIE_LIST", "/data/movie_list.csv"))
YEAR_TOLERANCE = int(os.getenv("YEAR_TOLERANCE", "1"))
FUZZY_CUTOFF = float(os.getenv("FUZZY_CUTOFF", "0.9"))
FUZZY_MIN_LEN = 8  # never fuzzy-match short titles ("Room" must not become "The Groom")
PREFERRED_ORIGINS = ["American", "British"]


def norm(title: str) -> str:
    """'The Lord of the Rings: The Two Towers' -> 'lord of the rings the two towers'."""
    t = unicodedata.normalize("NFKD", str(title)).encode("ascii", "ignore").decode()
    t = t.lower().replace("&", " and ")
    t = re.sub(r"[^a-z0-9]+", " ", t).strip()
    t = re.sub(r"^(the|a|an) ", "", t)
    return re.sub(r"\s+", " ", t)


def load_list() -> pd.DataFrame:
    wanted = pd.read_csv(MOVIE_LIST, dtype={"aliases": str}).fillna({"aliases": ""})
    wanted["title"] = wanted["title"].str.strip()
    return wanted


def _pick(cands: pd.DataFrame, year: int) -> pd.Series:
    cands = cands.assign(
        _year_diff=(cands["release_year"].astype(int) - year).abs(),
        _origin_rank=cands["origin"].map(lambda o: PREFERRED_ORIGINS.index(o) if o in PREFERRED_ORIGINS else 99),
    )
    return cands.sort_values(["_year_diff", "_origin_rank"]).iloc[0]


def select(movies: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Return the matched movies (one row per list entry, in list order)."""
    wanted = load_list()
    movies = movies.assign(_norm=movies["title"].map(norm))
    by_norm = {k: g for k, g in movies.groupby("_norm")}

    picked, report = [], []
    for _, w in wanted.iterrows():
        year = int(w["year"])
        names = [w["title"], w["list_title"]] + [a for a in w["aliases"].split(";") if a.strip()]
        keys = {norm(n) for n in names}

        cands = pd.concat([by_norm[k] for k in keys if k in by_norm]) if any(k in by_norm for k in keys) else movies.iloc[0:0]
        cands = cands[(cands["release_year"].astype(int) - year).abs() <= YEAR_TOLERANCE]
        how = "exact"

        if cands.empty:  # fuzzy fallback within the same years
            pool = movies[(movies["release_year"].astype(int) - year).abs() <= YEAR_TOLERANCE]
            best, best_score = None, 0.0
            for k in (k for k in keys if len(k) >= FUZZY_MIN_LEN):
                for cand_norm in pool["_norm"].unique():
                    s = difflib.SequenceMatcher(None, k, cand_norm).ratio()
                    if s > best_score:
                        best, best_score = cand_norm, s
            if best is not None and best_score >= FUZZY_CUTOFF:
                cands = pool[pool["_norm"] == best]
                how = f"fuzzy {best_score:.2f}"

        if cands.empty:
            report.append({"rank": w["rank"], "list_title": w["title"], "year": year,
                           "status": "not_found", "matched_title": "", "matched_year": "", "wiki_page": ""})
            continue

        m = _pick(cands, year)
        row = m.drop(labels=["_norm", "_year_diff", "_origin_rank"]).copy()
        row["rank"] = int(w["rank"])
        picked.append(row)
        report.append({"rank": w["rank"], "list_title": w["title"], "year": year, "status": how,
                       "matched_title": m["title"], "matched_year": int(m["release_year"]), "wiki_page": m["wiki_page"]})

    out_dir.mkdir(parents=True, exist_ok=True)
    rep = pd.DataFrame(report)
    rep.to_csv(out_dir / "match_report.csv", index=False)

    found = rep["status"] != "not_found"
    print(f"[select] {found.sum()}/{len(rep)} movies from the list found in the dataset "
          f"({(rep['status'].str.startswith('fuzzy')).sum()} by fuzzy match)")
    missing = rep.loc[~found, "list_title"].tolist()
    if missing:
        print(f"[select] Not in the dataset ({len(missing)}): {', '.join(missing)}")

    result = pd.DataFrame(picked).reset_index(drop=True)
    return result.drop_duplicates(subset="movie_id")
