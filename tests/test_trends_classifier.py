from dataclasses import replace

import pytest

from src.trends.classifier import (
    FLAG_EARLY,
    FLAG_NOBEL,
    FLAG_REPRINT,
    FLAG_WORLD_LEADS,
    STREAM_EARLY,
    STREAM_NEW,
    STREAM_SECOND,
    classify,
)
from src.trends.config import DEFAULT_THRESHOLDS, TrendThresholds
from src.trends.features import BookFeatures


def features(**overrides: object) -> BookFeatures:
    base = dict(
        book_id="wd:Q1",
        title="Книга",
        age_category="classic",
        first_published_year=1950,
        inception_year=1950,
        year_basis="publication",
        discovery_source="wikidata_literary_ru",
        has_ru_translation=True,
        views_7=70,
        views_30=300,
        views_365=1200,
        mu7=10.0,
        mu30=10.0,
        mu365=10.0,
        sd30=1.0,
        sd365=1.0,
        z_score_30=3.0,
        accel_7_30=2.0,
        z_ru=1.0,
        z_world=1.0,
        max_day_30=15,
        persistence_30=0.8,
        active_days_30=30,
        active_sources_30=2,
        mentions_30=0,
        ru_views_30=0,
        world_views_30=300,
        last_active_date=20241231,
    )
    base.update(overrides)
    return BookFeatures(**base)  # type: ignore[arg-type]


def test_noise_gate_rejects_low_volume() -> None:
    assert classify(features(mu30=1.0), DEFAULT_THRESHOLDS) is None
    assert classify(features(active_days_30=3), DEFAULT_THRESHOLDS) is None


def test_new_wave_at_exact_thresholds() -> None:
    signal = classify(
        features(
            age_category="new",
            first_published_year=2025,
            inception_year=2025,
            mu30=20.0,
            mu365=5.0,
            z_score_30=DEFAULT_THRESHOLDS.new_z,
            accel_7_30=DEFAULT_THRESHOLDS.new_accel,
        ),
        DEFAULT_THRESHOLDS,
    )
    assert signal is not None
    assert signal.stream == STREAM_NEW


def test_new_wave_fails_below_threshold() -> None:
    signal = classify(
        features(
            age_category="new",
            first_published_year=2025,
            mu30=20.0,
            mu365=5.0,
            z_score_30=DEFAULT_THRESHOLDS.new_z - 0.01,
        ),
        DEFAULT_THRESHOLDS,
    )
    assert signal is None


def test_recent_year_with_high_baseline_is_not_new_wave() -> None:
    signal = classify(
        features(
            age_category="new",
            first_published_year=2025,
            mu30=20.0,
            mu365=18.0,
            z_score_30=5.0,
        ),
        DEFAULT_THRESHOLDS,
    )
    assert signal is None or signal.stream != STREAM_NEW


def test_unknown_year_basis_is_not_new_wave() -> None:
    signal = classify(
        features(
            age_category="new",
            year_basis="unknown",
            mu30=20.0,
            mu365=5.0,
            z_score_30=5.0,
        ),
        DEFAULT_THRESHOLDS,
    )
    assert signal is None


def test_reprint_flag_is_reported_on_early_signal() -> None:
    signal = classify(
        features(
            age_category="new",
            first_published_year=2025,
            mu30=20.0,
            mu365=18.0,
            z_score_30=1.0,
            accel_7_30=2.0,
            z_world=2.0,
            z_ru=0.2,
        ),
        DEFAULT_THRESHOLDS,
        volume_cap=50.0,
    )
    assert signal is not None
    assert signal.stream == STREAM_EARLY
    assert FLAG_REPRINT in signal.flags


def test_second_wave_at_exact_thresholds() -> None:
    signal = classify(
        features(
            z_score_30=DEFAULT_THRESHOLDS.classic_z,
            persistence_30=DEFAULT_THRESHOLDS.persistence_min,
        ),
        DEFAULT_THRESHOLDS,
    )
    assert signal is not None
    assert signal.stream == STREAM_SECOND


def test_second_wave_requires_persistence() -> None:
    signal = classify(
        features(
            z_score_30=3.0,
            persistence_30=DEFAULT_THRESHOLDS.persistence_min - 0.01,
        ),
        DEFAULT_THRESHOLDS,
    )
    assert signal is None


def test_rising_early_when_world_leads_ru() -> None:
    signal = classify(
        features(
            age_category="unknown",
            z_score_30=1.0,
            accel_7_30=DEFAULT_THRESHOLDS.early_accel,
            z_world=1.6,
            z_ru=0.4,
            mu30=10.0,
        ),
        DEFAULT_THRESHOLDS,
        volume_cap=50.0,
    )
    assert signal is not None
    assert signal.stream == STREAM_EARLY
    assert FLAG_WORLD_LEADS in signal.flags


def test_rising_early_rejected_when_ru_catches_up() -> None:
    signal = classify(
        features(
            age_category="unknown",
            z_score_30=1.0,
            accel_7_30=2.0,
            z_world=1.6,
            z_ru=1.4,
            mu30=10.0,
        ),
        DEFAULT_THRESHOLDS,
        volume_cap=50.0,
    )
    assert signal is None


def test_rising_early_rejected_above_volume_cap() -> None:
    signal = classify(
        features(
            age_category="unknown",
            z_score_30=1.0,
            accel_7_30=2.0,
            z_world=2.0,
            z_ru=0.0,
            mu30=100.0,
        ),
        DEFAULT_THRESHOLDS,
        volume_cap=50.0,
    )
    assert signal is None


def test_nobel_flag_overlays_second_wave() -> None:
    signal = classify(
        features(discovery_source="nobel", z_score_30=2.5),
        DEFAULT_THRESHOLDS,
    )
    assert signal is not None
    assert signal.stream == STREAM_SECOND
    assert FLAG_NOBEL in signal.flags


def test_early_flag_without_early_stream() -> None:
    signal = classify(
        features(
            z_score_30=2.5,
            persistence_30=0.9,
            accel_7_30=2.0,
        ),
        DEFAULT_THRESHOLDS,
    )
    assert signal is not None
    assert signal.stream == STREAM_SECOND
    assert FLAG_EARLY in signal.flags


def test_custom_thresholds_are_respected() -> None:
    strict = TrendThresholds(classic_z=5.0)
    assert classify(features(z_score_30=3.0), strict) is None
    lenient = TrendThresholds(classic_z=1.0)
    assert classify(features(z_score_30=3.0), lenient) is not None


def test_baseline_ratio_property() -> None:
    item = features(mu30=10.0, mu365=2.5)
    assert item.baseline_ratio == pytest.approx(0.25)
    assert replace(item, mu30=0.0).baseline_ratio == 0.0
