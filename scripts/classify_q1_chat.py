"""Run the archived Q1 classifier on single messages, without selecting replies."""

import argparse
import asyncio
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from scripts.single_sentence_models import PILOT, load_predictor


CHAT_LABELS = (
    "轻量接话",
    "回应感谢",
    "回应告别",
    "回应积极分享或有趣见闻",
    "回应吐槽或疲劳",
)


async def classify(messages, base_path):
    with redirect_stdout(sys.stderr):
        predict = await load_predictor("Q1", PILOT, base_path)
    for message in messages:
        result = await predict(message)
        code = result["raw"]
        valid = code in "01234567" and len(code) == 1 and not result.get("truncated")
        label = int(code) if valid else None
        chat = label is not None and label < len(CHAT_LABELS)
        print(json.dumps({
            "text": message,
            "raw": code,
            "label": label,
            "chat_category": CHAT_LABELS[label] if chat else None,
            "route": "chat" if chat else "advisor",
        }, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", action="append")
    source.add_argument("--inputs", type=Path, help="JSON object with a cases array")
    parser.add_argument("--qwen-base", type=Path)
    args = parser.parse_args()
    messages = args.text if args.text is not None else json.loads(
        args.inputs.read_text(encoding="utf-8")
    )["cases"]
    if (not isinstance(messages, list) or not messages
            or any(not isinstance(text, str) or not text.strip() for text in messages)):
        parser.error("expected a non-empty list of non-blank messages")
    asyncio.run(classify(messages, args.qwen_base))


if __name__ == "__main__":
    main()
