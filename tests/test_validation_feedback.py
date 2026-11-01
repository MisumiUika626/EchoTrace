from pydantic import ValidationError

from echotrace.llm.client import validation_error_detail
from echotrace.llm.schemas import NuwaSynthesis


def test_nested_schema_feedback_includes_actionable_reason():
    output = {key: [] for key in (
        "candidates", "heuristics", "expression", "values", "tensions", "lineage", "unknowns"
    )}
    output["values"] = [{"value": "虚构判断", "evidence": ["m000001"],
                         "inferred": True, "confidence": .5, "note": ""}]

    try:
        NuwaSynthesis.model_validate(output)
    except ValidationError as error:
        detail = validation_error_detail(error)
    else:
        raise AssertionError("fixture must be invalid")

    assert "values.0" in detail
    assert "推断必须注明推断依据" in detail
    assert "虚构判断" not in detail
