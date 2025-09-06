# recommend.py
import joblib
import logging
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("recommend.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logging.info("🔁 Loading data...")
df: pd.DataFrame = joblib.load('df_cleaned.pkl')
X = joblib.load('tfidf_matrix.pkl')
logging.info("✅ Data loaded. df=%s, X=%s", df.shape, X.shape)

# Build nearest-neighbors index (cosine distance)
nn = NearestNeighbors(metric="cosine")
nn.fit(X)

def _find_index_by_title(title: str) -> int | None:
    hits = df.index[df["title"].str.lower() == str(title).lower()].tolist()
    return hits[0] if hits else None

def recommend_movies(movie_name: str, top_n: int = 8) -> pd.DataFrame | None:
    """
    Returns a DataFrame: title, similarity
    """
    idx = _find_index_by_title(movie_name)
    if idx is None:
        logging.warning("⚠️ Movie not found: %s", movie_name)
        return None

    n = min(top_n + 1, X.shape[0])
    distances, indices = nn.kneighbors(X[idx], n_neighbors=n)
    distances = distances.ravel()
    indices = indices.ravel()

    # Drop self
    mask = indices != idx
    indices = indices[mask][:top_n]
    distances = distances[mask][:top_n]
    similarities = 1 - distances

    out = pd.DataFrame({
        "title": df.iloc[indices]["title"].to_list(),
        "similarity": np.round(similarities, 3)
    })
    out.index = np.arange(1, len(out) + 1)
    out.index.name = "S.No."
    return out

# ---------- People helpers (robust to different column names) ----------
_POSSIBLE_DIRECTOR_COLS = ["director", "directors", "director_name"]
_POSSIBLE_CAST_COLS = ["cast", "actors", "actor_list", "stars"]

def _get_col_name(candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None

_DIR_COL = _get_col_name(_POSSIBLE_DIRECTOR_COLS)
_CAST_COL = _get_col_name(_POSSIBLE_CAST_COLS)

def _split_pipe_or_comma(s: str) -> list[str]:
    s = str(s).strip().strip("|").strip(",")
    if not s:
        return []
    # split on pipe first, then comma for safety
    parts = []
    for chunk in s.split("|"):
        parts.extend([x.strip() for x in chunk.split(",") if x.strip()])
    # unique while keeping order
    seen = set()
    out = []
    for x in parts:
        key = x.lower()
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out

def get_people_for_title(title: str) -> tuple[str | None, list[str]]:
    """
    Returns (director_str, cast_list) from the dataset if available.
    If the dataset lacks these fields for the movie, returns (None, []).
    """
    row = df.loc[df["title"] == title]
    if row.empty:
        return None, []

    row = row.iloc[0]
    director_str = None
    cast_list: list[str] = []

    if _DIR_COL:
        d = str(row.get(_DIR_COL, "")).strip().strip("|").strip(",")
        director_str = d if d else None

    if _CAST_COL:
        cast_list = _split_pipe_or_comma(row.get(_CAST_COL, ""))

    return director_str, cast_list

def get_year_for_title(title: str) -> int | None:
    if "release_year" not in df.columns:
        return None
    row = df.loc[df["title"] == title]
    if row.empty:
        return None
    try:
        return int(row["release_year"].iloc[0])
    except Exception:
        return None

def get_shared_rationale(seed_title: str, rec_title: str) -> str:
    """
    Explanation with priority: Director > Cast > Genres > Keywords
    """
    srow = df.loc[df["title"] == seed_title]
    rrow = df.loc[df["title"] == rec_title]
    if srow.empty or rrow.empty:
        return ""
    srow, rrow = srow.iloc[0], rrow.iloc[0]

    chunks = []

    # Director
    if _DIR_COL:
        sd = set(_split_pipe_or_comma(srow.get(_DIR_COL, "")))
        rd = set(_split_pipe_or_comma(rrow.get(_DIR_COL, "")))
        common_d = sorted(sd.intersection(rd), key=str.lower)
        if common_d:
            chunks.append("Director: " + ", ".join(common_d))

    # Cast
    if _CAST_COL:
        sc = set(_split_pipe_or_comma(srow.get(_CAST_COL, "")))
        rc = set(_split_pipe_or_comma(rrow.get(_CAST_COL, "")))
        common_c = sorted(sc.intersection(rc), key=str.lower)
        if common_c:
            chunks.append("Cast overlap: " + ", ".join(common_c))

    # Genres
    sg = set(_split_pipe_or_comma(srow.get("genres", "").replace(",", "|")))
    rg = set(_split_pipe_or_comma(rrow.get("genres", "").replace(",", "|")))
    common_g = sorted(sg.intersection(rg), key=str.lower)
    if common_g:
        chunks.append("Genres: " + ", ".join(common_g))

    # Keywords
    sk = set(_split_pipe_or_comma(srow.get("keywords", "")))
    rk = set(_split_pipe_or_comma(rrow.get("keywords", "")))
    common_k = sorted(sk.intersection(rk), key=str.lower)
    if common_k:
        chunks.append("Keywords: " + ", ".join(common_k))

    return " • ".join(chunks)
