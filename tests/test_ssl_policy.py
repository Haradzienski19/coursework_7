from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"

FORBIDDEN_PATTERNS = (
    "CERT_NONE",
    "verify=False",
    "check_hostname = False",
    "check_hostname=False",
)


def test_no_insecure_ssl_settings() -> None:
    offenders: list[str] = []
    for path in SRC_DIR.rglob("*.py"):
        content = path.read_text(encoding="utf-8")
        for pattern in FORBIDDEN_PATTERNS:
            if pattern in content:
                offenders.append(f"{path.relative_to(SRC_DIR)}: {pattern}")

    assert not offenders, "Найдены небезопасные настройки SSL: " + ", ".join(offenders)
