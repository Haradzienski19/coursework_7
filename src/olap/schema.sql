-- Схема «Звезда» для аналитического хранилища «ЛитТренд» (DuckDB).
-- Измерения описывают книгу, автора, направление, источник и дату,
-- таблица фактов хранит дневной интерес по тройке (дата, книга, источник).

CREATE TABLE IF NOT EXISTS dim_date (
    date_id INTEGER PRIMARY KEY,
    full_date DATE NOT NULL,
    year INTEGER NOT NULL,
    quarter INTEGER NOT NULL,
    month INTEGER NOT NULL,
    iso_week INTEGER NOT NULL,
    day_of_week INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_author (
    author_id VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,
    country VARCHAR,
    era VARCHAR,
    awards VARCHAR[]
);

CREATE TABLE IF NOT EXISTS dim_book (
    book_id VARCHAR PRIMARY KEY,
    title VARCHAR NOT NULL,
    original_title VARCHAR,
    original_language VARCHAR,
    has_ru_translation BOOLEAN DEFAULT FALSE,
    first_published_year INTEGER,
    inception_year INTEGER,
    year_basis VARCHAR DEFAULT 'unknown',
    age_category VARCHAR DEFAULT 'unknown',
    author_id VARCHAR,
    wikidata_id VARCHAR,
    openlibrary_id VARCHAR,
    wikipedia_url_ru VARCHAR,
    wikipedia_url_en VARCHAR,
    discovery_source VARCHAR NOT NULL,
    quality_status VARCHAR DEFAULT 'ok',
    quality_reason VARCHAR,
    discovered_at TIMESTAMP DEFAULT current_timestamp,
    CHECK (age_category IN ('new', 'backlist', 'classic', 'unknown')),
    CHECK (year_basis IN ('publication', 'inception', 'unknown')),
    CHECK (quality_status IN ('ok', 'service', 'non_literary'))
);

CREATE TABLE IF NOT EXISTS dim_direction (
    direction_id VARCHAR PRIMARY KEY,
    macro_region VARCHAR,
    genre VARCHAR,
    form VARCHAR,
    tag VARCHAR
);

CREATE TABLE IF NOT EXISTS dim_source (
    source_id VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,
    contour VARCHAR NOT NULL,
    metric_type VARCHAR NOT NULL,
    base_url VARCHAR,
    language VARCHAR,
    CHECK (contour IN ('RU', 'World')),
    CHECK (metric_type IN ('pageviews', 'mentions', 'rating'))
);

CREATE TABLE IF NOT EXISTS bridge_book_direction (
    book_id VARCHAR NOT NULL,
    direction_id VARCHAR NOT NULL,
    weight DOUBLE DEFAULT 1.0,
    PRIMARY KEY (book_id, direction_id)
);

CREATE TABLE IF NOT EXISTS fact_interest_daily (
    date_id INTEGER NOT NULL,
    book_id VARCHAR NOT NULL,
    source_id VARCHAR NOT NULL,
    views_count BIGINT DEFAULT 0,
    mentions_count INTEGER DEFAULT 0,
    avg_rating DOUBLE,
    sentiment_pos_share DOUBLE,
    sentiment_neg_share DOUBLE,
    z_score_30 DOUBLE,
    accel_7_30 DOUBLE,
    PRIMARY KEY (date_id, book_id, source_id)
);

-- Аудит обнаружения книг: каждая запись объясняет, откуда взялась книга.
CREATE TABLE IF NOT EXISTS stg_candidate (
    book_id VARCHAR NOT NULL,
    title VARCHAR,
    author_name VARCHAR,
    discovery_source VARCHAR NOT NULL,
    discovery_detail VARCHAR,
    score DOUBLE,
    discovered_at TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (book_id, discovery_source)
);

CREATE TABLE IF NOT EXISTS etl_run (
    run_id VARCHAR PRIMARY KEY,
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP,
    params VARCHAR,
    status VARCHAR DEFAULT 'running',
    books_loaded INTEGER DEFAULT 0,
    fact_rows BIGINT DEFAULT 0,
    notes VARCHAR
);

CREATE TABLE IF NOT EXISTS source_status (
    run_id VARCHAR NOT NULL,
    source_id VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    requests INTEGER DEFAULT 0,
    errors INTEGER DEFAULT 0,
    message VARCHAR,
    PRIMARY KEY (run_id, source_id),
    CHECK (status IN ('ok', 'degraded', 'failed', 'skipped'))
);

-- Этап 2: результаты детектора трендов (витрины для API и отчёта).
CREATE TABLE IF NOT EXISTS trend_run (
    run_id VARCHAR PRIMARY KEY,
    as_of INTEGER NOT NULL,
    created_at TIMESTAMP DEFAULT current_timestamp,
    thresholds VARCHAR,
    books_scanned INTEGER DEFAULT 0,
    signals INTEGER DEFAULT 0,
    status VARCHAR DEFAULT 'ok',
    notes VARCHAR
);

CREATE TABLE IF NOT EXISTS mart_book_trend (
    run_id VARCHAR NOT NULL,
    as_of INTEGER NOT NULL,
    book_id VARCHAR NOT NULL,
    stream VARCHAR NOT NULL,
    score DOUBLE NOT NULL,
    z_score_30 DOUBLE,
    accel_7_30 DOUBLE,
    views_30 BIGINT,
    views_365 BIGINT,
    ru_share_30 DOUBLE,
    world_share_30 DOUBLE,
    rank INTEGER,
    flags VARCHAR,
    evidence_json VARCHAR,
    PRIMARY KEY (run_id, book_id),
    CHECK (stream IN ('new_wave', 'second_wave', 'rising_early'))
);

CREATE TABLE IF NOT EXISTS mart_direction_trend (
    run_id VARCHAR NOT NULL,
    as_of INTEGER NOT NULL,
    direction_id VARCHAR NOT NULL,
    score DOUBLE NOT NULL,
    trend_books INTEGER NOT NULL,
    avg_z DOUBLE,
    ru_views BIGINT,
    world_views BIGINT,
    top_book_ids VARCHAR,
    rank INTEGER,
    PRIMARY KEY (run_id, direction_id)
);

-- Этап 3: сырые отзывы и агрегаты мнений читателей по трендовым книгам.
CREATE TABLE IF NOT EXISTS review_raw (
    book_id VARCHAR NOT NULL,
    source_id VARCHAR NOT NULL,
    source_url VARCHAR,
    language VARCHAR,
    text_hash VARCHAR NOT NULL,
    review_text VARCHAR NOT NULL,
    fetched_at TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (book_id, source_id, text_hash)
);

CREATE TABLE IF NOT EXISTS opinion_run (
    run_id VARCHAR PRIMARY KEY,
    as_of INTEGER NOT NULL,
    trend_run_id VARCHAR,
    created_at TIMESTAMP DEFAULT current_timestamp,
    sources VARCHAR,
    books_targeted INTEGER DEFAULT 0,
    books_with_reviews INTEGER DEFAULT 0,
    reviews_stored INTEGER DEFAULT 0,
    degraded INTEGER DEFAULT 0,
    sentiment_source VARCHAR,
    status VARCHAR DEFAULT 'ok',
    notes VARCHAR
);

CREATE TABLE IF NOT EXISTS mart_book_opinion (
    run_id VARCHAR NOT NULL,
    as_of INTEGER NOT NULL,
    book_id VARCHAR NOT NULL,
    stream VARCHAR,
    reviews_total INTEGER NOT NULL DEFAULT 0,
    positive INTEGER DEFAULT 0,
    neutral INTEGER DEFAULT 0,
    negative INTEGER DEFAULT 0,
    positive_share DOUBLE,
    neutral_share DOUBLE,
    negative_share DOUBLE,
    sentiment_source VARCHAR,
    themes_pos_json VARCHAR,
    themes_neg_json VARCHAR,
    topics_json VARCHAR,
    theme_summary VARCHAR,
    sources_json VARCHAR,
    coverage_note VARCHAR,
    PRIMARY KEY (run_id, book_id)
);

-- Этап 4: экспертный слой «Почему» с проверяемыми доказательствами.
CREATE TABLE IF NOT EXISTS expert_run (
    run_id VARCHAR PRIMARY KEY,
    as_of INTEGER NOT NULL,
    trend_run_id VARCHAR,
    opinion_run_id VARCHAR,
    created_at TIMESTAMP DEFAULT current_timestamp,
    books_targeted INTEGER DEFAULT 0,
    cards_built INTEGER DEFAULT 0,
    cards_verified INTEGER DEFAULT 0,
    facts_total INTEGER DEFAULT 0,
    llm_used INTEGER DEFAULT 0,
    status VARCHAR DEFAULT 'ok',
    notes VARCHAR
);

CREATE TABLE IF NOT EXISTS explain_fact (
    run_id VARCHAR NOT NULL,
    book_id VARCHAR NOT NULL,
    fact_id VARCHAR NOT NULL,
    fact_type VARCHAR NOT NULL,
    statement VARCHAR NOT NULL,
    source_kind VARCHAR NOT NULL,
    source_name VARCHAR,
    source_url VARCHAR,
    payload_json VARCHAR,
    confidence DOUBLE DEFAULT 1.0,
    PRIMARY KEY (run_id, fact_id)
);

CREATE TABLE IF NOT EXISTS mart_book_explain (
    run_id VARCHAR NOT NULL,
    as_of INTEGER NOT NULL,
    book_id VARCHAR NOT NULL,
    stream VARCHAR,
    title_snapshot VARCHAR,
    trigger_count INTEGER DEFAULT 0,
    contrast_json VARCHAR,
    card_json VARCHAR,
    sources_json VARCHAR,
    claims_total INTEGER DEFAULT 0,
    claims_verified INTEGER DEFAULT 0,
    verification_json VARCHAR,
    coverage_note VARCHAR,
    llm_used BOOLEAN DEFAULT FALSE,
    PRIMARY KEY (run_id, book_id)
);

-- Этап 6: кластеризация книг для визуализации читательских ниш.
CREATE TABLE IF NOT EXISTS cluster_run (
    run_id VARCHAR PRIMARY KEY,
    as_of INTEGER NOT NULL,
    created_at TIMESTAMP DEFAULT current_timestamp,
    algorithm VARCHAR,
    books INTEGER DEFAULT 0,
    clusters INTEGER DEFAULT 0,
    status VARCHAR DEFAULT 'ok',
    notes VARCHAR
);

CREATE TABLE IF NOT EXISTS mart_book_cluster (
    run_id VARCHAR NOT NULL,
    as_of INTEGER NOT NULL,
    cluster_id VARCHAR NOT NULL,
    label VARCHAR,
    top_terms VARCHAR,
    book_id VARCHAR NOT NULL,
    views_30 BIGINT,
    ru_share_30 DOUBLE,
    world_share_30 DOUBLE,
    PRIMARY KEY (run_id, book_id)
);

CREATE INDEX IF NOT EXISTS idx_book_trend_asof ON mart_book_trend (as_of);
CREATE INDEX IF NOT EXISTS idx_direction_trend_asof ON mart_direction_trend (as_of);
CREATE INDEX IF NOT EXISTS idx_opinion_asof ON mart_book_opinion (as_of);
CREATE INDEX IF NOT EXISTS idx_review_raw_book ON review_raw (book_id);
CREATE INDEX IF NOT EXISTS idx_explain_asof ON mart_book_explain (as_of);
CREATE INDEX IF NOT EXISTS idx_explain_fact_book ON explain_fact (book_id);
CREATE INDEX IF NOT EXISTS idx_cluster_book ON mart_book_cluster (book_id);
CREATE INDEX IF NOT EXISTS idx_cluster_run ON mart_book_cluster (run_id, cluster_id);

CREATE INDEX IF NOT EXISTS idx_fact_book ON fact_interest_daily (book_id);
CREATE INDEX IF NOT EXISTS idx_fact_date ON fact_interest_daily (date_id);
CREATE INDEX IF NOT EXISTS idx_bridge_direction ON bridge_book_direction (direction_id);
CREATE INDEX IF NOT EXISTS idx_book_author ON dim_book (author_id);

CREATE OR REPLACE VIEW v_book_daily AS
SELECT
    f.date_id,
    d.full_date,
    f.book_id,
    b.title,
    b.age_category,
    b.author_id,
    f.source_id,
    s.name AS source_name,
    s.contour,
    s.metric_type,
    f.views_count,
    f.mentions_count,
    f.avg_rating,
    f.z_score_30,
    f.accel_7_30
FROM fact_interest_daily AS f
JOIN dim_date AS d ON d.date_id = f.date_id
JOIN dim_book AS b ON b.book_id = f.book_id
JOIN dim_source AS s ON s.source_id = f.source_id;

CREATE OR REPLACE VIEW v_book_direction AS
SELECT
    bd.book_id,
    b.title,
    bd.direction_id,
    bd.weight,
    d.macro_region,
    d.genre,
    d.form,
    d.tag
FROM bridge_book_direction AS bd
JOIN dim_book AS b ON b.book_id = bd.book_id
JOIN dim_direction AS d ON d.direction_id = bd.direction_id;

CREATE OR REPLACE VIEW v_book_opinion AS
SELECT
    o.run_id,
    o.as_of,
    o.book_id,
    b.title,
    b.author_id,
    o.stream,
    o.reviews_total,
    o.positive,
    o.neutral,
    o.negative,
    o.positive_share,
    o.neutral_share,
    o.negative_share,
    o.sentiment_source,
    o.theme_summary,
    o.coverage_note
FROM mart_book_opinion AS o
JOIN dim_book AS b ON b.book_id = o.book_id;

CREATE OR REPLACE VIEW v_book_explain AS
SELECT
    e.run_id,
    e.as_of,
    e.book_id,
    b.title,
    a.name AS author_name,
    e.stream,
    e.trigger_count,
    e.claims_total,
    e.claims_verified,
    e.coverage_note,
    e.llm_used
FROM mart_book_explain AS e
JOIN dim_book AS b ON b.book_id = e.book_id
LEFT JOIN dim_author AS a ON a.author_id = b.author_id;
