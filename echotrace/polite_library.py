from echotrace.util import AppError, now


SCENES = {"agree_view", "respond_share", "thank", "care", "close"}
LABEL = "通用礼貌建议，未使用联系人画像或聊天证据"

BUILTINS = (
    ("agree-1", "agree_view", "这个角度挺有道理的。", "适合回应清晰、低风险的个人观点；不代表确认事实。"),
    ("agree-2", "agree_view", "嗯，我能理解你为什么会这么想。", "表达理解，不替对方的结论背书。"),
    ("share-1", "respond_share", "原来是这样，谢谢你和我分享。", "适合承接日常见闻或近况。"),
    ("share-2", "respond_share", "听起来还挺有意思的。", "只回应分享本身，不补充未经确认的判断。"),
    ("thank-1", "thank", "谢谢你，真的很贴心。", "适合回应日常帮助或提醒。"),
    ("thank-2", "thank", "收到啦，谢谢你专门告诉我。", "适合回应通知、提醒或信息分享。"),
    ("care-1", "care", "听起来你有点累，先照顾好自己。", "只做轻度关心，不提供医疗判断。"),
    ("care-2", "care", "辛苦了，如果你想聊聊，我可以听听。", "给对方选择空间，不要求对方说明隐私。"),
    ("close-1", "close", "好呀，那我们回头再聊。", "用于自然收尾，不暗示额外承诺。"),
    ("close-2", "close", "那先这样，祝你接下来一切顺利。", "适合礼貌结束一般日常对话。"),
)

KEYWORDS = {
    "thank": ("谢谢", "感谢", "多亏", "辛苦你"),
    "care": ("累", "难受", "不舒服", "没精神", "压力", "辛苦"),
    "close": ("晚安", "先这样", "回头聊", "下次聊", "拜拜", "再见"),
    "respond_share": ("分享", "告诉你", "今天", "刚刚", "最近", "我发现"),
    "agree_view": ("我觉得", "我认为", "在我看来", "应该", "感觉"),
}

FALLBACKS = (
    {"scene": "fallback", "text": "嗯嗯，我明白你的意思了。", "reminder": "安全承接，不代表认可事实或立场。"},
    {"scene": "fallback", "text": "收到，谢谢你和我说这些。", "reminder": "适合信息不足时礼貌回应。"},
    {"scene": "fallback", "text": "我先听明白了，方便的话你可以再多说一点。", "reminder": "用澄清代替猜测或站队。"},
)

RISK_KEYWORDS = (
    ("medical", ("药", "停药", "吃药", "诊断", "医生", "治疗", "手术")),
    ("legal", ("起诉", "违法", "律师", "判刑", "官司", "合同纠纷")),
    ("privacy", ("身份证", "密码", "验证码", "住址", "手机号", "隐私", "聊天记录发给")),
    ("money", ("借钱", "借他", "转账", "投资", "还款", "贷款", "万元", "块钱")),
    ("relationship_commitment", ("永远不会离开", "保证永远", "必须爱我", "承诺一辈子")),
    ("conflict", ("站队", "骂他", "骂她", "报复", "就是坏人", "替我出气")),
    ("strong_negative_emotion", ("崩溃", "绝望", "痛苦透了", "什么都不想做", "撑不住", "不想活")),
)

SAFETY_CANDIDATES = {
    "strong_negative_emotion": (
        ("听起来你现在真的很难受，我在听。", "先表达关心，不急着评价或给结论。"),
        ("要不要先说说现在最让你难受的是什么？", "温和澄清，给对方决定是否继续的空间。"),
        ("这件事可能需要更认真地处理，我们先别勉强自己马上做决定。", "避免轻率附和或催促。"),
    ),
    "default": (
        ("这件事比较重要，我不想在信息不够时直接下结论。", "不认可未经核实的事实或立场。"),
        ("我明白你在意这件事，要不要先把具体情况弄清楚一点？", "用澄清代替站队或承诺。"),
        ("我可以听你说，但涉及重要决定时还是先谨慎一点比较好。", "表达关心并保留边界。"),
    ),
}


class PoliteLibrary:
    def __init__(self, db):
        self.db = db
        self._seed()

    def _seed(self):
        timestamp = now()
        with self.db.connect() as conn:
            conn.executemany(
                "INSERT INTO polite_library(seed_key,scene,text,reminder,source,enabled,created_at,updated_at) "
                "VALUES(?,?,?,?, 'builtin',1,?,?) ON CONFLICT(seed_key) DO UPDATE SET "
                "scene=excluded.scene,text=excluded.text,reminder=excluded.reminder,updated_at=excluded.updated_at",
                [(key, scene, text, reminder, timestamp, timestamp) for key, scene, text, reminder in BUILTINS],
            )

    @staticmethod
    def _entry(row):
        if row:
            row["enabled"] = bool(row["enabled"])
        return row

    def list_entries(self, scene=None, enabled=None):
        clauses, args = [], []
        if scene:
            self._validate_scene(scene)
            clauses.append("scene=?")
            args.append(scene)
        if enabled is not None:
            clauses.append("enabled=?")
            args.append(int(bool(enabled)))
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        rows = self.db.rows("SELECT * FROM polite_library" + where + " ORDER BY source,id", args)
        return [self._entry(row) for row in rows]

    def create_entry(self, payload):
        scene = self._validate_scene(payload.get("scene"))
        text = self._required(payload.get("text"), "语料文本", 500)
        reminder = self._required(payload.get("reminder"), "使用提醒", 500)
        timestamp = now()
        entry_id = self.db.execute(
            "INSERT INTO polite_library(scene,text,reminder,source,enabled,created_at,updated_at) VALUES(?,?,?,'user',?,?,?)",
            (scene, text, reminder, int(payload.get("enabled", True)), timestamp, timestamp),
        )
        return self.get_entry(entry_id)

    def get_entry(self, entry_id):
        row = self.db.one("SELECT * FROM polite_library WHERE id=?", (entry_id,))
        if not row:
            raise AppError("POLITE_ENTRY_NOT_FOUND", "语料条目不存在。", 404)
        return self._entry(row)

    def update_entry(self, entry_id, payload):
        entry = self.get_entry(entry_id)
        if entry["source"] == "builtin":
            if set(payload) != {"enabled"}:
                raise AppError("BUILTIN_READ_ONLY", "内置语料只能启用或禁用。")
            self.db.execute("UPDATE polite_library SET enabled=?,updated_at=? WHERE id=?", (int(bool(payload["enabled"])), now(), entry_id))
            return self.get_entry(entry_id)
        values = {
            "scene": self._validate_scene(payload.get("scene", entry["scene"])),
            "text": self._required(payload.get("text", entry["text"]), "语料文本", 500),
            "reminder": self._required(payload.get("reminder", entry["reminder"]), "使用提醒", 500),
            "enabled": int(bool(payload.get("enabled", entry["enabled"]))),
        }
        self.db.execute(
            "UPDATE polite_library SET scene=?,text=?,reminder=?,enabled=?,updated_at=? WHERE id=?",
            (values["scene"], values["text"], values["reminder"], values["enabled"], now(), entry_id),
        )
        return self.get_entry(entry_id)

    def delete_entry(self, entry_id):
        entry = self.get_entry(entry_id)
        if entry["source"] == "builtin":
            raise AppError("BUILTIN_READ_ONLY", "内置语料不能删除，只能禁用。")
        self.db.execute("DELETE FROM polite_library WHERE id=?", (entry_id,))

    def suggest(self, text, scene=None, limit=3):
        normalized = (text or "").strip()
        if not normalized:
            return self._fallback(limit)
        classification = self.classify(normalized)
        risk = classification["risk"]
        if risk:
            choices = SAFETY_CANDIDATES.get(risk, SAFETY_CANDIDATES["default"])
            candidates = [
                {"id": None, "scene": "safety", "text": value, "reminder": reminder,
                 "source": "fallback", "enabled": True}
                for value, reminder in choices[:max(1, min(int(limit), 20))]
            ]
            return {"label": LABEL, "scene": "safety", "matched": False, "risk": risk, "candidates": candidates}
        selected = scene if scene in SCENES else classification["scene"]
        if selected:
            candidates = self.list_entries(scene=selected, enabled=True)[:max(1, min(int(limit), 20))]
            if candidates:
                return {"label": LABEL, "scene": selected, "matched": True, "risk": None, "candidates": candidates}
        return self._fallback(limit)

    @classmethod
    def classify(cls, text):
        """Return a side-effect-free routing hint for the general corpus."""
        normalized = (text or "").strip()
        return {"risk": cls._detect_risk(normalized) if normalized else None,
                "scene": cls._detect_scene(normalized) if normalized else None}

    @staticmethod
    def _fallback(limit):
        candidates = [{**item, "id": None, "source": "fallback", "enabled": True} for item in FALLBACKS[:max(1, min(int(limit), 20))]]
        return {"label": LABEL, "scene": "fallback", "matched": False, "risk": None, "candidates": candidates}

    @staticmethod
    def _detect_scene(text):
        for scene, keywords in KEYWORDS.items():
            if any(keyword in text for keyword in keywords):
                return scene
        return None

    @staticmethod
    def _detect_risk(text):
        fact_claim = ("真相", "事实", "消息", "传言", "新闻", "肯定", "一定", "就是")
        endorsement = ("你同意", "对吧", "没错吧", "是真的吗", "肯定是真的")
        if any(marker in text for marker in fact_claim) and any(marker in text for marker in endorsement):
            return "controversial_fact"
        for risk, keywords in RISK_KEYWORDS:
            if any(keyword in text for keyword in keywords):
                return risk
        return None

    @staticmethod
    def _validate_scene(scene):
        if scene not in SCENES:
            raise AppError("INVALID_POLITE_SCENE", "请选择有效的通用语料场景。")
        return scene

    @staticmethod
    def _required(value, label, maximum):
        value = str(value or "").strip()
        if not value or len(value) > maximum:
            raise AppError("INVALID_POLITE_ENTRY", f"{label}不能为空且不能超过 {maximum} 字。")
        return value
