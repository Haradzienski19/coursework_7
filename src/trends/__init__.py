"""Детектор читательских трендов и ранних сигналов (Этап 2)."""

from src.trends.classifier import (
    STREAM_EARLY,
    STREAM_LABELS,
    STREAM_NEW,
    STREAM_SECOND,
    STREAMS,
    TrendSignal,
    classify,
    passes_noise_gate,
    stream_label,
)
from src.trends.config import DEFAULT_THRESHOLDS, TrendThresholds
from src.trends.directions import DirectionTrend, aggregate_directions
from src.trends.features import BookFeatures, load_features, resolve_as_of
from src.trends.service import NobelCase, TrendReport, detect_trends, write_report

__all__ = [
    "DEFAULT_THRESHOLDS",
    "STREAMS",
    "STREAM_EARLY",
    "STREAM_LABELS",
    "STREAM_NEW",
    "STREAM_SECOND",
    "BookFeatures",
    "DirectionTrend",
    "NobelCase",
    "TrendReport",
    "TrendSignal",
    "TrendThresholds",
    "aggregate_directions",
    "classify",
    "detect_trends",
    "load_features",
    "passes_noise_gate",
    "resolve_as_of",
    "stream_label",
    "write_report",
]
