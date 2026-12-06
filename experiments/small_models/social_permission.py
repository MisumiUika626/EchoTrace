"""Isolated policy helper, no delivery integration or approval of corpus contents.

Callers supply provenance/action from trusted configuration and reviewed metadata,
never by copying fields claimed by a model. It does not classify arbitrary text.
"""


def check_permission(settings, action, *, origin):
    if origin != "reviewed_corpus":
        return {"allowed": False, "reason": "unreviewed_or_generated_content_requires_review"}
    if action not in {"social", "light_opinion", "task_acceptance", "personal_decision"}:
        return {"allowed": False, "reason": "unknown_action"}
    if settings.get(action) is not True:
        return {"allowed": False, "reason": "user_permission_missing"}
    return {"allowed": True, "reason": "explicit_config_for_reviewed_action"}
