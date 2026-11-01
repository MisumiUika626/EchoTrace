from echotrace.distill.pipeline import nuwa_failure_message


def test_nuwa_failure_message_names_actual_gates_without_claiming_hash_failure():
    failures = [
        {"name": "心智模型数量", "reason": "未通过本地格式检查。"},
        {"name": "心智模型覆盖", "reason": "0 个模型通过三重检验；标准范围 3–7。"},
    ]

    message = nuwa_failure_message(failures)

    assert "心智模型数量" in message
    assert "0 个模型" in message
    assert "Skill 哈希" not in message
    assert "未发布" in message
