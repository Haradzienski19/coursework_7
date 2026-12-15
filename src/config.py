"""Единая конфигурация проекта «ЛитТренд»."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("LITTREND_DATA_DIR", BASE_DIR / "data")).resolve()
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_DIR = Path(os.getenv("LITTREND_MODEL_DIR", BASE_DIR / "saved_models")).resolve()
CACHE_DB_PATH = DATA_DIR / "raw_cache.sqlite"

APP_NAME = "ЛитТренд"
APP_VERSION = "0.2.0"
STAGE = 6

OLAP_DB_PATH = DATA_DIR / "littrend.duckdb"
DEMO_DB_PATH = DATA_DIR / "littrend_demo.duckdb"
SNAPSHOT_MANIFEST_PATH = DATA_DIR / "snapshot_manifest.json"
NOBEL_LAUREATES_PATH = DATA_DIR / "nobel_laureates.json"
SCHEMA_VERSION = 5

SENTIMENT_MODEL_ID = os.getenv("SENTIMENT_MODEL_ID", "tabularisai/multilingual-sentiment-analysis")
SENTIMENT_MODEL_DIR = Path(
    os.getenv("SENTIMENT_MODEL_DIR", MODEL_DIR / "sentiment_model")
).resolve()
SENTIMENT_DEVICE = int(os.getenv("SENTIMENT_DEVICE", "-1"))
SENTIMENT_BATCH_SIZE = int(os.getenv("SENTIMENT_BATCH_SIZE", "16"))
SENTIMENT_MAX_CHARS = 512

# Этап 3: мнения читателей (сбор отзывов и агрегаты тональности по трендам).
# Базовый контур работает на лексиконе и TF-IDF/NMF без ML-экстр; трансформер
# включается переменной окружения и деградирует до лексикона при отсутствии весов.
OPINION_USE_TRANSFORMER = os.getenv("OPINION_USE_TRANSFORMER", "0") not in {"0", "", "false"}
OPINION_SOURCES: tuple[str, ...] = ("fantlab", "labirint", "goodreads")
OPINION_MAX_BOOKS = int(os.getenv("OPINION_MAX_BOOKS", "40"))
OPINION_REVIEWS_PER_SOURCE = int(os.getenv("OPINION_REVIEWS_PER_SOURCE", "60"))
OPINION_MIN_REVIEWS = int(os.getenv("OPINION_MIN_REVIEWS", "3"))
OPINION_N_TOPICS = int(os.getenv("OPINION_N_TOPICS", "5"))

# Этап 4: экспертный слой «Почему». Карточки строятся детерминированно,
# локальная Ollama включается только явным флагом, платные API не используются.
EXPERT_MAX_BOOKS = int(os.getenv("EXPERT_MAX_BOOKS", "40"))
EXPERT_TOP_TERMS = int(os.getenv("EXPERT_TOP_TERMS", "8"))
EXPERT_MIN_TERM_COUNT = int(os.getenv("EXPERT_MIN_TERM_COUNT", "2"))
EXPERT_MAX_REVIEW_EXAMPLES = int(os.getenv("EXPERT_MAX_REVIEW_EXAMPLES", "3"))
EXPERT_REVIEW_SNIPPET_CHARS = int(os.getenv("EXPERT_REVIEW_SNIPPET_CHARS", "180"))
EXPERT_LLM_ENABLED = os.getenv("EXPERT_LLM_ENABLED", "0") not in {"0", "", "false"}
EXPERT_LLM_TIMEOUT_SECONDS = float(os.getenv("EXPERT_LLM_TIMEOUT_SECONDS", "60"))

SSL_VERIFY = True
SSL_CA_BUNDLE = os.getenv("SSL_CA_BUNDLE", "").strip() or None

HTTP_TIMEOUT_SECONDS = float(os.getenv("HTTP_TIMEOUT_SECONDS", "60"))
REQUEST_DELAY_SECONDS = float(os.getenv("REQUEST_DELAY_SECONDS", "0.5"))
CACHE_TTL_HOURS = int(os.getenv("CACHE_TTL_HOURS", "24"))
HTTP_RETRY_ATTEMPTS = int(os.getenv("HTTP_RETRY_ATTEMPTS", "3"))
HTTP_RETRY_BACKOFF_SECONDS = float(os.getenv("HTTP_RETRY_BACKOFF_SECONDS", "2"))
HTTP_RETRY_MAX_DELAY_SECONDS = float(os.getenv("HTTP_RETRY_MAX_DELAY_SECONDS", "30"))
HTTP_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
HTTP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
GROUP_COLUMN = "book_id"
CV_FOLDS = 5

# Этап 1: сбор данных и OLAP-снимок
PAGEVIEWS_DAYS = int(os.getenv("PAGEVIEWS_DAYS", "365"))
PAGEVIEWS_PROJECTS: dict[str, str] = {
    "ru": "ru.wikipedia.org",
    "en": "en.wikipedia.org",
    "ja": "ja.wikipedia.org",
    "es": "es.wikipedia.org",
    "fr": "fr.wikipedia.org",
    "de": "de.wikipedia.org",
}
WIKIMEDIA_PAGEVIEWS_URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews"
WIKIMEDIA_TOP_LIMIT = 1000
WIKIMEDIA_DISCOVERY_LIMIT = 200
WIKIDATA_ENDPOINT = "https://query.wikidata.org/sparql"
WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
WIKIDATA_BATCH_SIZE = 50
MEDIAWIKI_API_URL = "https://{project}/w/api.php"
OPENLIBRARY_BASE_URL = "https://openlibrary.org"
NOBEL_API_URL = "https://api.nobelprize.org/2.1"
RSS_FEEDS: dict[str, str] = {
    "Арзамас": "https://arzamas.academy/feed_v1.rss",
}
MIN_SNAPSHOT_BOOKS = int(os.getenv("MIN_SNAPSHOT_BOOKS", "500"))
MAX_SNAPSHOT_BOOKS = int(os.getenv("MAX_SNAPSHOT_BOOKS", "1500"))
# Доля слотов снимка, зарезервированная под русскоязычные произведения.
RU_BOOK_QUOTA_SHARE = float(os.getenv("RU_BOOK_QUOTA_SHARE", "0.4"))
SITELINK_LIMIT = int(os.getenv("SITELINK_LIMIT", "1200"))
SITELINK_LANGUAGES: tuple[str, ...] = tuple(
    item.strip() for item in os.getenv("SITELINK_LANGUAGES", "ru,en").split(",") if item.strip()
)
# Идентификатор «русский язык» в Wikidata (P407/P364).
WIKIDATA_RUSSIAN_LANGUAGE_QID = "Q7737"
CLUSTER_ALGORITHM = os.getenv("CLUSTER_ALGORITHM", "kmeans")
CLUSTER_MAX_CLUSTERS = int(os.getenv("CLUSTER_MAX_CLUSTERS", "8"))
COLLECTOR_CONCURRENCY = int(os.getenv("COLLECTOR_CONCURRENCY", "4"))
WIKIDATA_USER_AGENT = os.getenv(
    "WIKIDATA_USER_AGENT",
    "LitTrend/0.1 (educational research project; contact: littrend.student@example.org)",
)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")


def ensure_directories() -> None:
    """Создаёт каталоги, необходимые для работы приложения."""
    for directory in (DATA_DIR, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
