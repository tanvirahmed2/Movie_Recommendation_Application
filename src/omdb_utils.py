# omdb_utils.py
from functools import lru_cache
from urllib.parse import urlencode
import requests

DEFAULT_TIMEOUT = 6

@lru_cache(maxsize=4096)
def get_movie_info(title: str, api_key: str | None, imdb_id: str | None = None) -> dict:
    """
    Returns a dict with keys:
      Plot (str), Poster (str), Director (str), Actors (list[str]), Response ("True"/"False")
    Falls back to empty values if api_key is missing or request fails.
    """
    empty = {"Plot": "N/A", "Poster": "N/A", "Director": "", "Actors": [], "Response": "False"}
    if not api_key:
        return empty

    params = {"apikey": api_key, "plot": "full"}
    if imdb_id:
        params["i"] = imdb_id
    else:
        params["t"] = title

    url = f"http://www.omdbapi.com/?{urlencode(params)}"
    try:
        res = requests.get(url, timeout=DEFAULT_TIMEOUT)
        data = res.json()
        if data.get("Response") == "True":
            actors_raw = data.get("Actors", "") or ""
            actors = [a.strip() for a in actors_raw.split(",") if a.strip()]
            return {
                "Plot": data.get("Plot", "N/A"),
                "Poster": data.get("Poster", "N/A"),
                "Director": data.get("Director", ""),
                "Actors": actors,
                "Response": "True",
            }
    except Exception:
        pass
    return empty

def get_movie_details(title: str, api_key: str | None, imdb_id: str | None = None):
    """
    Backward-compatible helper used elsewhere: returns (plot, poster).
    """
    info = get_movie_info(title, api_key, imdb_id)
    return info.get("Plot", "N/A"), info.get("Poster", "N/A")
