import pytest

from experiments.small_models.frozen_head import FrozenHead


def test_fixed_embedding_head_learns_separable_labels_and_preserves_allowed_sets():
    head = FrozenHead(2)
    head.fit([[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0], [-0.9, -0.1]], [{0}, {0}, {1}, {1}])
    assert head.predict_proba([1.0, 0.0])[0] > 0.8
    assert head.predict_proba([-1.0, 0.0])[1] > 0.8
    ambiguous = FrozenHead(2)
    ambiguous.fit([[1.0, 0.0]], [{0, 1}])
    assert ambiguous.predict_proba([1.0, 0.0]) == pytest.approx([0.5, 0.5])


def test_head_refuses_shape_mismatch_or_empty_allowed_labels():
    head = FrozenHead(2)
    with pytest.raises(ValueError):
        head.fit([[1.0, 0.0]], [set()])
    head.fit([[1.0, 0.0]], [{0}])
    with pytest.raises(ValueError):
        head.predict_proba([1.0])
