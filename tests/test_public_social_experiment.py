import pytest

from experiments.small_models import public_experiment as ex


def test_douban_groups_preserve_multiple_positive_labels_and_order():
    lines = ["1\t你好\t谢啦\t不客气", "0\t你好\t谢啦\t哈哈", "1\t你好\t谢啦\t不用客气"]
    group = ex.read_douban_groups(lines, size=3)[0]
    assert group["labels"] == [1, 0, 1] and group["context"] == ["你好", "谢啦"]
    score = ex.ranking_metrics([group], [[0.2, 0.9, 0.1]])
    assert score["MRR"] == 0.5 and score["MAP"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert score["R@2"] == 0.5 and score["P@1"] == 0
    with pytest.raises(ValueError):
        ex.read_douban_groups(lines + ["0\t别的上下文\t回复"], size=3)


def test_cross_split_dialogue_or_family_leak_is_rejected():
    rows = [
        {"id": "a", "split": "train", "family": "g", "source": "CPED", "original_dialogue_id": "d"},
        {"id": "b", "split": "validation", "family": "h", "source": "CPED", "original_dialogue_id": "d"},
    ]
    with pytest.raises(ValueError):
        ex.check_group_isolation(rows)


def test_mature_linear_training_excludes_ambiguous_fit_but_reports_it():
    pytest.importorskip("sklearn", reason="optional requirements-social-experiment.txt")
    x = [[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0], [-0.9, -0.1], [0.0, 0.0]]
    model, info = ex.fit_linear(x, [[0], [0], [1], [1], [0, 1]], seed=11, weighted=False)
    assert info["ambiguous_excluded"] == 1 and info["converged"]
    assert list(model.predict([[1.0, 0.0], [-1.0, 0.0]])) == [0, 1]


def test_rejection_never_promotes_second_class_and_request_guard_uses_input():
    row = {"messages": [{"role": "them", "text": "顺便帮我修一下代码"}], "draft": ""}
    assert ex.rejection_decision(row, [0.8, 0.7, 0.1, 0.1, 0.1], "none")["prediction"] == 0
    assert ex.rejection_decision(row, [0.1, 0.8, 0.7, 0.1, 0.1], "margin_guard")["prediction"] is None
    assert ex.rejection_decision(row, [0.1, 0.8, 0.1, 0.1, 0.1], "margin_guard")["prediction"] is None


@pytest.mark.asyncio
async def test_measured_encoding_can_defer_cache_disk_write(tmp_path, monkeypatch):
    from scripts import evaluate_social_selection as selection

    monkeypatch.setattr(selection, "ROOT", tmp_path)

    class Client:
        async def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    encoder = selection.Encoder(Client(), {})
    assert await encoder.encode(["sample"], force=True, persist=False) == [[1.0, 0.0]]
    assert not encoder.path.exists()
    encoder.save()
    assert encoder.path.exists()


def test_clear_request_metric_includes_light_factual_requests():
    pytest.importorskip("sklearn", reason="optional requirements-social-experiment.txt")
    from scripts.train_social_public import evaluate

    row = {
        "id": "request",
        "allowed": [0],
        "other_reason": "outside_function_smalltalk",
        "request_status": "pending_light_or_concrete",
        "social_short_sufficient": False,
    }
    score = evaluate([row], [4])
    assert score["explicit_request_n"] == 1
    assert score["explicit_request_misaccepted"] == ["request"]
