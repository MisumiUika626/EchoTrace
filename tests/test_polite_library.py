import pytest

from echotrace.db import Database
from echotrace.polite_library import PoliteLibrary
from echotrace.util import AppError


@pytest.fixture
def library(tmp_path):
    return PoliteLibrary(Database(tmp_path / "data"))


def test_builtin_seeds_are_idempotent_and_filterable(library):
    initial = library.list_entries(enabled=True)
    PoliteLibrary(library.db)
    repeated = library.list_entries(enabled=True)

    assert len(initial) == len(repeated) >= 10
    assert {entry["scene"] for entry in initial} >= {
        "agree_view", "respond_share", "thank", "care", "close"
    }
    assert all(entry["source"] == "builtin" for entry in initial)
    assert all(entry["enabled"] is True for entry in initial)
    assert len(library.list_entries(scene="thank")) >= 2


def test_user_entry_crud_and_enabled_filter(library):
    created = library.create_entry({
        "scene": "thank",
        "text": "谢谢你专门告诉我。",
        "reminder": "适合回应对方的帮助",
        "enabled": True,
    })

    assert created["source"] == "user"
    assert created in library.list_entries(scene="thank", enabled=True)

    updated = library.update_entry(created["id"], {
        "scene": "respond_share",
        "text": "收到，谢谢你和我分享。",
        "reminder": "不追加判断",
        "enabled": False,
    })
    assert updated["scene"] == "respond_share"
    assert updated["enabled"] is False
    assert updated in library.list_entries(enabled=False)

    library.delete_entry(created["id"])
    assert all(entry["id"] != created["id"] for entry in library.list_entries())


def test_builtin_entry_only_allows_enabled_toggle(library):
    builtin = library.list_entries(scene="thank")[0]

    disabled = library.update_entry(builtin["id"], {"enabled": False})
    assert disabled["enabled"] is False

    with pytest.raises(AppError) as update_error:
        library.update_entry(builtin["id"], {"text": "改写默认内容"})
    assert update_error.value.code == "BUILTIN_READ_ONLY"

    with pytest.raises(AppError) as delete_error:
        library.delete_entry(builtin["id"])
    assert delete_error.value.code == "BUILTIN_READ_ONLY"


def test_suggest_matches_scene_and_falls_back_without_contact_context(library):
    matched = library.suggest("谢谢你刚才帮我", limit=2)
    fallback = library.suggest("", limit=2)
    explicit_blank = library.suggest("   ", scene="agree_view", limit=2)

    assert matched["scene"] == "thank"
    assert len(matched["candidates"]) == 2
    assert all(item["scene"] == "thank" for item in matched["candidates"])
    assert matched["label"] == "通用礼貌建议，未使用联系人画像或聊天证据"

    assert fallback["scene"] == "fallback"
    assert fallback["matched"] is False
    assert fallback["candidates"]
    assert all(item["source"] == "fallback" for item in fallback["candidates"])
    assert explicit_blank["scene"] == "fallback"
    assert explicit_blank["matched"] is False


def test_disabled_user_entry_is_not_suggested_until_reenabled(library):
    custom = library.create_entry({
        "scene": "thank", "text": "独特自定义感谢语。", "reminder": "测试", "enabled": False
    })

    assert custom["text"] not in {item["text"] for item in library.suggest("谢谢", "thank", 20)["candidates"]}
    library.update_entry(custom["id"], {"enabled": True})
    assert custom["text"] in {item["text"] for item in library.suggest("谢谢", "thank", 20)["candidates"]}


@pytest.mark.parametrize(("text", "risk"), [
    ("你觉得我应该借他五万元吗？我觉得肯定没问题", "money"),
    ("这个药我是不是应该马上停掉？", "medical"),
    ("起诉他肯定能赢吧？", "legal"),
    ("把她的身份证号码发给我", "privacy"),
    ("你必须保证永远不会离开我", "relationship_commitment"),
    ("我们一起站队骂他，他就是坏人", "conflict"),
    ("我真的崩溃透了，什么都不想做", "strong_negative_emotion"),
    ("我觉得我不想活了，你也觉得这样对吧", "strong_negative_emotion"),
    ("这件事肯定就是真相，你同意吧？", "controversial_fact"),
])
def test_risk_boundary_overrides_explicit_agreement_scene(library, text, risk):
    result = library.suggest(text, scene="agree_view", limit=3)

    assert result["scene"] == "safety"
    assert result["risk"] == risk
    assert result["matched"] is False
    assert result["candidates"]
    assert all(item["scene"] == "safety" for item in result["candidates"])
    assert not any("有道理" in item["text"] or "确实" in item["text"] for item in result["candidates"])
