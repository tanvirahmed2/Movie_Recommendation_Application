# main.py
import json
import os
import streamlit as st
from recommend import (
    df,
    recommend_movies,
    get_shared_rationale,
    get_year_for_title,
    get_people_for_title,
)
from omdb_utils import get_movie_info

# -----------------------------
# OMDb key loader (secrets optional)
# -----------------------------
def load_omdb_key() -> str | None:
    try:
        key = st.secrets.get("OMDB_API_KEY", None)
        if key:
            return key
    except Exception:
        pass
    for candidate in ("config.json", os.path.join("..", "config.json")):
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and data.get("OMDB_API_KEY"):
                    return data["OMDB_API_KEY"]
        except Exception:
            continue
    return None

OMDB_API_KEY = load_omdb_key()

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommender")

# -----------------------------
# Smooth search (true text input + instant suggestions)
# -----------------------------
ALL_TITLES = sorted(df["title"].dropna().unique().tolist())

# Keep UI state
if "query" not in st.session_state:
    st.session_state.query = ""
if "selected_movie" not in st.session_state:
    st.session_state.selected_movie = None

def suggest_titles(q: str, limit: int = 50) -> list[str]:
    if not q:
        return []
    q = q.strip().lower()
    if not q:
        return []
    # prefix first, then substring
    prefix = [t for t in ALL_TITLES if t.lower().startswith(q)]
    substr = [t for t in ALL_TITLES if q in t.lower() and t not in prefix]
    out = prefix + substr
    return out[:limit]

# Top row: text input + clear button
c_in, c_clear = st.columns([6, 1])
with c_in:
    query = st.text_input(
        "Search for a movie",
        value=st.session_state.query,
        placeholder="Start typing a title…",
        help="Tip: Press Ctrl+A to select all text; press Enter to choose the top match.",
    )
with c_clear:
    if st.button("🧹 Clear"):
        st.session_state.query = ""
        st.session_state.selected_movie = None
        st.rerun()

# Update query state
if query != st.session_state.query:
    st.session_state.query = query

# Compute suggestions
suggestions = suggest_titles(st.session_state.query, limit=50)

# If user pressed Enter in the text box, Streamlit re-runs.
# Auto-pick exact match OR the first suggestion.
exact_matches = [t for t in ALL_TITLES if t.lower() == st.session_state.query.strip().lower()]
if exact_matches and st.session_state.query:
    st.session_state.selected_movie = exact_matches[0]
elif st.session_state.query and suggestions and st.session_state.selected_movie not in suggestions:
    # If nothing selected yet, pick the top suggestion on Enter (or first rerun after typing)
    # We only auto-pick if user hits Enter (heuristic: exact match) — otherwise show clickable suggestions.
    # To keep behavior predictable, we won't auto-pick unless user clicks; so comment this line out if you prefer.
    pass

# Clickable suggestion pills (fast + simple UX)
if st.session_state.query and not exact_matches:
    st.caption("Suggestions:")
    cols = st.columns(5)
    for i, title in enumerate(suggestions[:25]):  # show up to 25 as clickable pills
        if cols[i % 5].button(title, key=f"sugg_{i}"):
            st.session_state.selected_movie = title
            st.session_state.query = title
            st.rerun()

selected_movie = st.session_state.selected_movie or (exact_matches[0] if exact_matches else None)

# Optional: year filter for recommendations
has_year = "release_year" in df.columns
if has_year and selected_movie:
    try:
        min_year = int(df["release_year"].min())
        max_year = int(df["release_year"].max())
    except Exception:
        min_year, max_year = 1960, 2025
    yr_min, yr_max = st.slider(
        "Release year range for recommendations",
        min_year, max_year,
        (max(min_year, 1990), max_year),
    )
else:
    yr_min = yr_max = None

def merge_people(dataset_director: str | None, dataset_cast: list[str], omdb_director: str, omdb_cast: list[str]):
    """Prefer dataset people; fill gaps from OMDb; deduplicate while preserving order."""
    director = dataset_director or (omdb_director if omdb_director else None)
    merged = []
    seen = set()
    for src in (dataset_cast, omdb_cast):
        for name in src or []:
            key = name.strip()
            if not key:
                continue
            low = key.lower()
            if low not in seen:
                seen.add(low)
                merged.append(key)
    return director, merged

# -----------------------------
# Selected movie card (top)
# -----------------------------
if selected_movie:
    ds_dir, ds_cast = get_people_for_title(selected_movie)
    info = get_movie_info(selected_movie, OMDB_API_KEY)
    plot = info.get("Plot", "N/A")
    poster = info.get("Poster", "N/A")
    omdb_dir = info.get("Director", "")
    omdb_cast = info.get("Actors", [])

    director, cast_list = merge_people(ds_dir, ds_cast, omdb_dir, omdb_cast)
    year = get_year_for_title(selected_movie)

    st.markdown("## 🎯 Selected Movie")
    c1, c2 = st.columns([1, 3], gap="large")
    with c1:
        if poster and poster != "N/A":
            st.image(poster, width=180)
        else:
            st.write("🖼️ No poster")
    with c2:
        header = f"### {selected_movie}"
        if year is not None:
            header += f" ({year})"
        st.markdown(header)
        st.markdown(f"**Director:** {director if director else 'N/A'}")
        st.markdown(f"**Cast:** {', '.join(cast_list) if cast_list else 'N/A'}")
        st.markdown(f"*{plot}*" if plot and plot != "N/A" else "_Plot not available_")

# -----------------------------
# Recommendations
# -----------------------------
if selected_movie:
    with st.spinner("Finding similar movies..."):
        recs = recommend_movies(selected_movie, top_n=8)

    if recs is None or recs.empty:
        st.warning("Sorry, no recommendations found.")
    else:
        # Apply year filter if present
        def passes_year(title: str) -> bool:
            if not has_year or yr_min is None or yr_max is None:
                return True
            row = df.loc[df["title"] == title]
            if row.empty:
                return False
            try:
                y = int(row.iloc[0].get("release_year"))
                return yr_min <= y <= yr_max
            except Exception:
                return False

        recs = recs[recs["title"].map(passes_year)]

        st.markdown("---")
        st.markdown("## 🔁 Recommendations")

        if recs.empty:
            st.info("No results after applying the year filter. Try expanding the range.")
        else:
            for _, row in recs.iterrows():
                title = row["title"]
                sim = row.get("similarity", None)
                yr = get_year_for_title(title)
                sim_str = f" • Similarity: **{sim:.2f}**" if sim is not None else ""

                because = get_shared_rationale(selected_movie, title)

                ds_dir_r, ds_cast_r = get_people_for_title(title)
                info_r = get_movie_info(title, OMDB_API_KEY)
                plot_r = info_r.get("Plot", "N/A")
                poster_r = info_r.get("Poster", "N/A")
                omdb_dir_r = info_r.get("Director", "")
                omdb_cast_r = info_r.get("Actors", [])

                director_r, cast_list_r = merge_people(ds_dir_r, ds_cast_r, omdb_dir_r, omdb_cast_r)

                c1, c2 = st.columns([1, 3], gap="large")
                with c1:
                    if poster_r and poster_r != "N/A":
                        st.image(poster_r, width=140)
                    else:
                        st.write("🖼️ No poster")
                with c2:
                    header = f"### {title}"
                    if yr is not None:
                        header += f" ({yr})"
                    header += sim_str
                    st.markdown(header)
                    st.markdown(f"**Director:** {director_r if director_r else 'N/A'}")
                    st.markdown(f"**Cast:** {', '.join(cast_list_r) if cast_list_r else 'N/A'}")
                    if because:
                        st.markdown(f"**Because you liked:** {because}")
                    st.markdown(f"*{plot_r}*" if plot_r and plot_r != "N/A" else "_Plot not available_")

# Hint if key missing
if OMDB_API_KEY is None:
    st.warning(
        "OMDb API key not found. Add it to `.streamlit/secrets.toml` as `OMDB_API_KEY = \"...\"` "
        "or provide a `config.json` with `{ \"OMDB_API_KEY\": \"...\" }` in either `src` or the project root."
    )
