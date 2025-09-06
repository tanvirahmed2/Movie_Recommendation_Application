# preprocess.py
import pandas as pd
import re
import joblib
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("preprocess.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logging.info("🚀 Starting preprocessing...")

# 1) Load dataset
try:
    df = pd.read_csv("movies.csv")
    logging.info("✅ Dataset loaded. Rows: %d, Cols: %d", df.shape[0], df.shape[1])
except Exception as e:
    logging.exception("❌ Failed to load movies.csv")
    raise e

# 2) Required columns (minimum)
required_columns = ["title", "genres", "keywords", "overview"]
missing = [c for c in required_columns if c not in df.columns]
if missing:
    raise ValueError(f"Required column(s) missing in movies.csv: {missing}")

# Optional metadata we’ll use if present
optional_cols = []
for c in ["release_year", "director", "cast"]:
    if c in df.columns:
        optional_cols.append(c)

df = df[required_columns + optional_cols].copy()

# Drop rows missing critical text
df = df.dropna(subset=["title", "genres", "keywords", "overview"]).reset_index(drop=True)

# 3) Normalizers
def normalize_tags(s: str) -> str:
    """
    Normalize a tag-like column that can be list-ish or delimited.
    Produces a pipe-separated, cleaned string.
    """
    s = str(s)
    s = s.replace("[", "").replace("]", "")
    s = s.replace("'", "").replace('"', "")
    s = s.replace(",", "|").replace("/", " ")
    s = re.sub(r"[^a-zA-Z0-9\-\|\s]", " ", s)
    s = re.sub(r"\s*\|\s*", "|", s)
    s = re.sub(r"\s+", " ", s).strip()
    # collapse repeated pipes
    s = re.sub(r"\|{2,}", "|", s).strip("| ")
    return s

def normalize_people(s: str) -> str:
    """
    Normalize director/cast fields. We keep names and spaces and pipes.
    """
    s = str(s)
    s = s.replace("[", "").replace("]", "")
    s = s.replace("'", "").replace('"', "")
    s = s.replace(",", "|")
    # keep letters, spaces, pipes, dots, hyphens, apostrophes
    s = re.sub(r"[^a-zA-Z\.\-\'\|\s]", " ", s)
    s = re.sub(r"\s*\|\s*", "|", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\|{2,}", "|", s).strip("| ")
    return s

df["genres"] = df["genres"].apply(normalize_tags)
df["keywords"] = df["keywords"].apply(normalize_tags)

has_director = "director" in df.columns
has_cast = "cast" in df.columns

if has_director:
    df["director"] = df["director"].fillna("").apply(normalize_people)
if has_cast:
    df["cast"] = df["cast"].fillna("").apply(normalize_people)

# 4) Build combined text with weights
# Upweight people > tags > overview
parts = []
if has_director:
    parts.append((df["director"] + " ") * 3)
if has_cast:
    parts.append((df["cast"] + " ") * 3)

parts.extend([
    (df["genres"] + " " + df["keywords"] + " ") * 2,
    df["overview"].astype(str)
])

df["combined"] = "".join([""] * len(df))  # init
df["combined"] = sum(parts)

# 5) Cleaning for vectorizer
def clean_basic(series: pd.Series) -> pd.Series:
    series = series.astype(str).str.lower()
    series = series.apply(lambda x: re.sub(r"[^a-z0-9\-\'\.\|\s]", " ", x))
    series = series.apply(lambda x: re.sub(r"\s+", " ", x).strip())
    return series

# 6) Vectorize with n-grams
pipe = Pipeline([
    ("clean", FunctionTransformer(clean_basic, validate=False)),
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9,
        max_features=60000,
        norm="l2"
    ))
])

logging.info("🔠 Fitting TF-IDF pipeline...")
X = pipe.fit_transform(df["combined"])
logging.info("✅ TF-IDF done. Shape: %s", X.shape)

# 7) Save artifacts
joblib.dump(df, "df_cleaned.pkl")
joblib.dump(X, "tfidf_matrix.pkl")
joblib.dump(pipe, "tfidf_pipe.pkl")
logging.info("💾 Saved: df_cleaned.pkl, tfidf_matrix.pkl, tfidf_pipe.pkl")

logging.info("✅ Preprocessing complete.")
