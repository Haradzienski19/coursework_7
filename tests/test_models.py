import pytest

from src.nlp.dataset import ReviewRecord
from src.nlp.models import (
    NUM_CLASSES,
    TfidfLogRegModel,
    compute_class_weights,
    evaluate_predictions,
)


def _records() -> list[ReviewRecord]:
    texts = {
        1: "terrible boring book with awful flat characters",
        2: "weak and disappointing story, slow plot",
        3: "ordinary book, nothing special about the story",
        4: "good engaging story with interesting characters",
        5: "wonderful brilliant masterpiece, loved every page",
    }
    records: list[ReviewRecord] = []
    for rating, text in texts.items():
        for index in range(8):
            records.append(
                ReviewRecord(
                    review_id=f"r{rating}_{index}",
                    book_id=f"b{rating}_{index}",
                    user_id=f"u{rating}_{index}",
                    rating=rating,
                    text=f"{text} sample {index}",
                )
            )
    return records


def test_class_weights_are_normalized() -> None:
    weights = compute_class_weights([0, 0, 0, 1], num_classes=2)
    assert weights[0] == pytest.approx(4 / (2 * 3))
    assert weights[1] == pytest.approx(4 / (2 * 1))


def test_class_weights_keep_mean_one_when_all_classes_present() -> None:
    weights = compute_class_weights(list(range(NUM_CLASSES)) * 4)
    assert sum(weights) / len(weights) == pytest.approx(1.0)


def test_class_weights_handle_missing_class() -> None:
    weights = compute_class_weights([0, 1], num_classes=3)
    assert weights[2] == 0.0


def test_evaluate_predictions_reports_scale_and_metrics() -> None:
    result = evaluate_predictions([0, 1, 2, 3, 4], [0, 1, 2, 4, 3])
    assert result.accuracy == pytest.approx(0.6)
    assert len(result.confusion) == NUM_CLASSES
    assert set(result.per_class_f1) == {0, 1, 2, 3, 4}
    assert result.as_dict()["support"]["0"] == 1


def test_logreg_predicts_known_classes() -> None:
    records = _records()
    model = TfidfLogRegModel(max_features=5_000, min_df=1, ngram_range=(1, 1))
    model.fit(records)
    predictions = model.predict(records[:5])
    assert len(predictions) == 5
    assert all(0 <= value < NUM_CLASSES for value in predictions)


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        evaluate_predictions([0, 1], [0])
