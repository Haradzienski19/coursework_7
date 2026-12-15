"""Групповое разбиение выборки без утечки по книгам и пользователям."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split

from src.config import CV_FOLDS, GROUP_COLUMN, RANDOM_STATE, TEST_SIZE
from src.nlp.dataset import ReviewRecord, group_ids

MISSING_GROUP = "missing"


@dataclass(frozen=True, slots=True)
class SplitReport:
    """Диагностика разбиения: размеры, группы и фактическая утечка."""

    protocol: str
    group_key: str
    train_size: int
    test_size: int
    train_groups: int
    test_groups: int
    book_overlap: int
    user_overlap_share: float
    class_share_train: dict[int, float]
    class_share_test: dict[int, float]

    @property
    def is_clean(self) -> bool:
        """Разбиение чистое, если книги не пересекаются."""
        return self.book_overlap == 0

    def as_dict(self) -> dict[str, object]:
        return {
            "protocol": self.protocol,
            "group_key": self.group_key,
            "train_size": self.train_size,
            "test_size": self.test_size,
            "train_groups": self.train_groups,
            "test_groups": self.test_groups,
            "book_overlap": self.book_overlap,
            "user_overlap_share": round(self.user_overlap_share, 4),
            "is_clean": self.is_clean,
            "class_share_train": {
                str(key): round(value, 4) for key, value in self.class_share_train.items()
            },
            "class_share_test": {
                str(key): round(value, 4) for key, value in self.class_share_test.items()
            },
        }


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    train: list[ReviewRecord]
    test: list[ReviewRecord]
    report: SplitReport


def _share(counter: Counter[int], total: int) -> dict[int, float]:
    if total <= 0:
        return {}
    return {key: count / total for key, count in sorted(counter.items())}


def _user_keys(records: Sequence[ReviewRecord]) -> set[str]:
    return {
        str(record.user_id) if record.user_id is not None else MISSING_GROUP for record in records
    }


def _book_keys(records: Sequence[ReviewRecord]) -> set[str]:
    return {
        str(record.book_id) if record.book_id is not None else MISSING_GROUP for record in records
    }


def user_overlap_share(train: Sequence[ReviewRecord], test: Sequence[ReviewRecord]) -> float:
    """Доля тестовых отзывов, чьи авторы встречаются в обучении."""
    if not test:
        return 0.0
    known_users = _user_keys(train)
    hits = sum(
        1
        for record in test
        if (str(record.user_id) if record.user_id is not None else MISSING_GROUP) in known_users
    )
    return hits / len(test)


def book_overlap_count(train: Sequence[ReviewRecord], test: Sequence[ReviewRecord]) -> int:
    """Количество тестовых отзывов, чьи книги встречаются в обучении."""
    known_books = _book_keys(train)
    return sum(
        1
        for record in test
        if (str(record.book_id) if record.book_id is not None else MISSING_GROUP) in known_books
    )


def build_report(
    train: Sequence[ReviewRecord],
    test: Sequence[ReviewRecord],
    protocol: str,
    group_key: str = GROUP_COLUMN,
) -> SplitReport:
    train_groups = set(group_ids(list(train), group_key))
    test_groups = set(group_ids(list(test), group_key))
    return SplitReport(
        protocol=protocol,
        group_key=group_key,
        train_size=len(train),
        test_size=len(test),
        train_groups=len(train_groups),
        test_groups=len(test_groups),
        book_overlap=book_overlap_count(train, test),
        user_overlap_share=user_overlap_share(train, test),
        class_share_train=_share(Counter(r.rating for r in train), len(train)),
        class_share_test=_share(Counter(r.rating for r in test), len(test)),
    )


def assert_no_group_leak(
    train: Sequence[ReviewRecord],
    test: Sequence[ReviewRecord],
    group_key: str = GROUP_COLUMN,
) -> None:
    """Падает, если тестовая группа встречается в обучении."""
    train_groups = set(group_ids(list(train), group_key))
    test_groups = set(group_ids(list(test), group_key))
    leaked = train_groups & test_groups
    if leaked:
        sample = ", ".join(sorted(leaked)[:5])
        raise AssertionError(f"Утечка по {group_key}: {len(leaked)} общих групп, например {sample}")


def grouped_train_test_split(
    records: Sequence[ReviewRecord],
    group_key: str = GROUP_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DatasetSplit:
    """Основной протокол: GroupShuffleSplit по книгам (или пользователям)."""
    if len(records) < 2:
        raise ValueError("Для разбиения нужно минимум два отзыва")

    groups = group_ids(list(records), group_key)
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_index, test_index = next(splitter.split(list(range(len(records))), groups=groups))
    train = [records[index] for index in train_index]
    test = [records[index] for index in test_index]
    assert_no_group_leak(train, test, group_key)
    return DatasetSplit(
        train=train,
        test=test,
        report=build_report(train, test, f"GroupShuffleSplit[{group_key}]", group_key),
    )


def grouped_cv_splits(
    records: Sequence[ReviewRecord],
    group_key: str = GROUP_COLUMN,
    n_splits: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> list[tuple[list[ReviewRecord], list[ReviewRecord]]]:
    """Кросс-валидация с сохранением целостности групп и баланса классов."""
    groups = group_ids(list(records), group_key)
    targets = [record.rating for record in records]
    folds = min(n_splits, len({group for group in groups}))
    if folds < 2:
        raise ValueError("Недостаточно групп для кросс-валидации")

    splitter = StratifiedGroupKFold(
        n_splits=folds,
        shuffle=True,
        random_state=random_state,
    )
    result: list[tuple[list[ReviewRecord], list[ReviewRecord]]] = []
    for train_index, test_index in splitter.split(list(range(len(records))), targets, groups):
        train = [records[index] for index in train_index]
        test = [records[index] for index in test_index]
        assert_no_group_leak(train, test, group_key)
        result.append((train, test))
    return result


def leaked_train_test_split(
    records: Sequence[ReviewRecord],
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DatasetSplit:
    """Старый (уязвимый) протокол для сравнения «до/после» в отчёте.

    Разбиение выполняется по отдельным отзывам без групп — ровно так, как
    это делал ``main_dataset.py``, поэтому одни и те же книги и авторы
    попадают и в обучение, и в тест.
    """
    targets = [record.rating for record in records]
    indices = list(range(len(records)))
    train_index, test_index = train_test_split(
        indices,
        test_size=test_size,
        stratify=targets,
        random_state=random_state,
    )
    train = [records[index] for index in train_index]
    test = [records[index] for index in test_index]
    return DatasetSplit(
        train=train,
        test=test,
        report=build_report(train, test, "train_test_split[leaked]"),
    )


def graph_component_stats(records: Sequence[ReviewRecord]) -> dict[str, float]:
    """Связные компоненты графа «книга-пользователь».

    Нужны, чтобы обосновать, почему одновременный запрет общих книг и общих
    пользователей физически уничтожает большую часть выборки.
    """
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for record in records:
        book = f"book:{record.book_id}" if record.book_id is not None else f"book:{MISSING_GROUP}"
        user = f"user:{record.user_id}" if record.user_id is not None else f"user:{MISSING_GROUP}"
        union(book, user)

    # После всех объединений пересчитываем корни: ключи, сохранённые в sizes
    # во время обхода, могли перестать быть корнями.
    component_sizes: Counter[str] = Counter()
    for record in records:
        book = f"book:{record.book_id}" if record.book_id is not None else f"book:{MISSING_GROUP}"
        component_sizes[find(book)] += 1

    ordered = sorted(component_sizes.values(), reverse=True)
    total = sum(ordered) or 1
    largest = ordered[0] if ordered else 0
    return {
        "records": float(len(records)),
        "components": float(len({find(node) for node in parent})),
        "largest_records": float(largest),
        "largest_share": round(largest / total, 4),
    }


def iter_group_balance(
    records: Sequence[ReviewRecord],
) -> Iterator[dict[str, object]]:
    """Печатает распределение классов и размеров групп для контроля."""
    by_book: dict[str, int] = defaultdict(int)
    for record in records:
        key = str(record.book_id) if record.book_id is not None else MISSING_GROUP
        by_book[key] += 1
    ratings = Counter(record.rating for record in records)
    yield {
        "records": len(records),
        "books": len(by_book),
        "max_reviews_per_book": max(by_book.values(), default=0),
        "ratings": dict(sorted(ratings.items())),
    }
