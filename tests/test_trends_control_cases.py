import json
import re
from pathlib import Path

from src.trends.classifier import STREAMS

CASES_PATH = Path(__file__).parent / "data" / "control_cases.json"
TRENDS_SOURCE_DIR = Path(__file__).parent.parent / "src" / "trends"
NLP_SOURCE_DIRS = (
    Path(__file__).parent.parent / "src" / "nlp",
    Path(__file__).parent.parent / "src" / "collectors" / "secondary_search",
)
EXPERT_SOURCE_DIR = Path(__file__).parent.parent / "src" / "expert"
API_SOURCE_DIR = Path(__file__).parent.parent / "src" / "api"
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
VENDOR_DIR = FRONTEND_DIR / "static" / "vendor"


def _cases() -> list[dict[str, object]]:
    payload = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    return payload["cases"]


def test_control_set_is_large_and_unique() -> None:
    cases = _cases()
    assert len(cases) >= 15
    case_ids = [str(case["case_id"]) for case in cases]
    assert len(case_ids) == len(set(case_ids))


def test_control_set_covers_every_stream_and_negatives() -> None:
    cases = _cases()
    expected = {case.get("expected_stream") for case in cases if case.get("expected_stream")}
    assert expected == set(STREAMS)
    assert any(case.get("expected_stream") is None for case in cases)
    assert any(case.get("expected_nobel") for case in cases)


def test_control_cases_have_resolution_keys() -> None:
    for case in _cases():
        keys = {key for key in ("book_id", "wikidata_id", "title") if case.get(key)}
        assert keys, case["case_id"]


def test_detector_sources_do_not_hardcode_titles_or_ids() -> None:
    cases = _cases()
    titles = [str(case["title"]).lower() for case in cases if case.get("title")]
    for path in TRENDS_SOURCE_DIR.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\bQ\d{3,}\b", text), path.name
        lowered = text.lower()
        for title in titles:
            assert title not in lowered, f"{path.name} содержит название {title!r}"


def test_nlp_sources_do_not_hardcode_titles_or_ids() -> None:
    cases = _cases()
    titles = [str(case["title"]).lower() for case in cases if case.get("title")]
    for directory in NLP_SOURCE_DIRS:
        for path in directory.glob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert not re.search(r"\bQ\d{3,}\b", text), path.name
            lowered = text.lower()
            for title in titles:
                assert title not in lowered, f"{path.name} содержит название {title!r}"


def test_expert_sources_do_not_hardcode_titles_or_ids() -> None:
    cases = _cases()
    titles = [str(case["title"]).lower() for case in cases if case.get("title")]
    for path in EXPERT_SOURCE_DIR.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\bQ\d{3,}\b", text), path.name
        lowered = text.lower()
        for title in titles:
            assert title not in lowered, f"{path.name} содержит название {title!r}"


def test_api_sources_do_not_hardcode_titles_or_ids() -> None:
    cases = _cases()
    titles = [str(case["title"]).lower() for case in cases if case.get("title")]
    for path in API_SOURCE_DIR.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\bQ\d{3,}\b", text), path.name
        lowered = text.lower()
        for title in titles:
            assert title not in lowered, f"{path.name} содержит название {title!r}"


def test_frontend_uses_local_vendor_assets() -> None:
    for name in ("alpine.min.js", "chart.umd.min.js", "tailwind.min.js"):
        assert (VENDOR_DIR / name).exists(), f"нет локальной библиотеки {name}"


def test_frontend_has_no_cdn_references() -> None:
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    lowered = html.lower()
    for marker in ("cdn.jsdelivr", "unpkg.com", "cdnjs", "cdn.tailwindcss", "googleapis"):
        assert marker not in lowered, f"index.html ссылается на внешний CDN: {marker}"
    assert "/static/vendor/" in html
