"""Run or resume this fixed experiment in a separate result directory."""

import argparse
import asyncio
import fcntl
import os
import shutil

from scripts import accept_training_methods as acceptance
from scripts import benchmark_training_methods as methods
from scripts import report_training_methods as report
from scripts.single_sentence_models import ROOT, digest, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("heads", "acceptance", "report", "predict"))
    parser.add_argument("--output", type=lambda v: (ROOT / v).resolve(), default=methods.OUT)
    parser.add_argument("--model", default="C3", choices=("C3", "Tuned"))
    parser.add_argument("--text")
    args = parser.parse_args()
    destination = args.output
    if not destination.is_relative_to(ROOT):
        parser.error("the artifact manifest uses repository-relative paths; choose a directory under the repository")
    source = methods.OUT
    destination.mkdir(parents=True, exist_ok=True)
    expected = read(source / "protocol.json")["files"]
    for filename in ("train.tsv", "replacements.json"):
        original = source / filename
        if digest(original) != expected[str(original.relative_to(ROOT))]:
            raise ValueError("frozen training source changed")
        target = destination / filename
        if target.exists():
            if digest(target) != digest(original):
                raise ValueError("destination training data differs")
        else:
            shutil.copyfile(original, target)
    methods.OUT = acceptance.OUT = report.OUT = destination
    if args.stage == "heads":
        fd = os.open(destination, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(methods.run())
        finally:
            os.close(fd)
    elif args.stage == "acceptance":
        fd = os.open(destination, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(acceptance.run())
        finally:
            os.close(fd)
    elif args.stage == "report":
        report.render()
    else:
        if args.text is None:
            parser.error("predict requires --text")

        async def predict():
            model = read(destination / f"{args.model}-model.json")
            client = await methods.Encoder.verified()
            (vector,) = await client.embed([args.text])
            return methods.classify(model, methods.unit(vector))

        print(asyncio.run(predict()))


if __name__ == "__main__":
    main()
