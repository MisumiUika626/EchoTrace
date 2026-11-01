from echotrace.distill.source_text import authored_text


def validate_quotes(output, messages):
    lookup = {m["id"]: m for m in messages}
    for quote in output["quotes"]:
        originals = [authored_text(lookup[mid]) for mid in quote["evidence"] if mid in lookup and lookup[mid]["sender"] == "them"]
        if (len(originals) != len(quote["evidence"]) or not quote["text"].strip()
                or not all(quote["text"] in text for text in originals)):
            raise ValueError("语料必须逐字出自目标人物的原话")
