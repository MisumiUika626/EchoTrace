"""Offline fixed-pair SetFit experiment. Run as python -m scripts.benchmark_setfit."""
import argparse
import asyncio
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer, losses
from setfit import SetFitModel, Trainer, TrainingArguments
from transformers import set_seed

from experiments.small_models.single_sentence import GATES, check_overlap, grade, read_cases
from scripts.benchmark_single_sentence import pin, save
from scripts.benchmark_training_methods import DATA, OUT, classify, contrast_pairs, fit
from scripts.single_sentence_models import ROOT, Encoder, digest, read, unit

RESULT = OUT.parent / "2026-12-05-setfit"
REV = "7999e1d3359715c523056ef9478215996d62a620"
WARMUP = "午饭吃了一碗面。"


def manifest(path):
    return {str(f.relative_to(path)): digest(f) for f in sorted(path.rglob("*")) if f.is_file() and ".cache" not in f.parts}


def body(path):
    model = SentenceTransformer(str(path), device="cpu", local_files_only=True)
    model.max_seq_length = 512
    return model


def encode(model, texts):
    return model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)


def audit(out, base):
    files = [OUT / "train.tsv", OUT / "pairs.json", OUT / "C3-model.json",
             DATA / "dev.tsv", DATA / "acceptance.tsv"]
    expected = read(OUT / "protocol.json")["files"] | read(OUT / "acceptance-lock.json")["fingerprints"]
    for path in files:
        assert digest(path) == expected[str(path.relative_to(ROOT))]
    rows, dev, old, new = map(read_cases, [files[0], files[3], files[4], out / "acceptance.tsv"])
    ids = {r["id"]: r for r in rows}
    assert len(ids) == len(rows) == 128
    pairs = read(files[1])
    assert pairs == contrast_pairs(rows)
    keys = set()
    positive = Counter()
    for p in pairs:
        a, b = ids[p["left"]], ids[p["right"]]
        key = tuple(sorted((a["id"], b["id"])))
        assert key[0] != key[1] and key not in keys
        keys.add(key)
        assert (a["label"], b["label"]) == (p["left_label"], p["right_label"])
        assert p["target"] == int(a["label"] == b["label"])
        if p["target"]:
            positive[a["label"]] += 1
    assert positive == dict.fromkeys(range(8), 16) and len(keys) == 256
    assert Counter(r["label"] for r in new) == dict.fromkeys(range(8), 10)
    assert len({r["id"] for r in new}) == 80 and not {r["id"] for r in new}.intersection(r["id"] for r in rows+dev+old)
    check_overlap(new)
    check_overlap(new, rows + dev + old)
    pin(out / "protocol.json", dict(revision=REV, base=manifest(base), gates=GATES,
        files={str(p.relative_to(ROOT)): digest(p) for p in [*files, out / "acceptance.tsv"]},
        candidates=["A","B","C"], seed=11, batch=16, epochs=2, lr=2e-5, C=1,
        versions={k:version(k) for k in ["setfit","sentence-transformers","torch","transformers","scikit-learn","accelerate","datasets"]}))
    return rows, dev, old, new, pairs


class FixedPairTrainer(Trainer):
    def get_dataset(self, x, y, args, max_pairs=-1):
        return self.fixed_pairs, args.loss(self.model.model_body)


def train(out, base, rows, pairs):
    ids = {r["id"]: r["text"] for r in rows}
    texts = [r["text"] for r in rows]
    for name in ["B","C"]:
        model = body(base)
        if name == "C":
            args = TrainingArguments(output_dir=str(out / "checkpoints"), batch_size=16, num_epochs=2,
                body_learning_rate=2e-5, loss=losses.CosineSimilarityLoss, seed=11, max_length=512,
                save_strategy="no", report_to="none", show_progress_bar=False)
            trainer = FixedPairTrainer(model=SetFitModel(model_body=model), args=args)
            trainer.fixed_pairs = Dataset.from_list([dict(sentence_1=ids[p["left"]], sentence_2=ids[p["right"]],
                                                          label=float(p["target"])) for p in pairs])
            start = perf_counter()
            trainer.train_embeddings(texts, [r["label"] for r in rows])
            steps = trainer.st_trainer.state.global_step
            assert steps == 32
            save(out / "training.json", dict(steps=steps, seconds=perf_counter()-start,
                 history=trainer.st_trainer.state.log_history, device="cpu", threads=torch.get_num_threads()))
            model.save_pretrained(str(out / "encoder-C"), create_model_card=False)
            model = body(out / "encoder-C")
        pin(out / f"{name}-head.json", fit(encode(model, texts), rows, 1))


async def predictor(out, base, name):
    if name == "A":
        client = await Encoder.verified()
        head = read(OUT / "C3-model.json")
        async def predict(text):
            vector, = await client.embed([text])
            return classify(head, unit(vector))
    else:
        model = body(base if name == "B" else out / "encoder-C")
        head = read(out / f"{name}-head.json")
        async def predict(text):
            return classify(head, encode(model, [text])[0])
    return predict


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train","eval","predict","overlap"])
    parser.add_argument("--base", type=Path, default=Path("/tmp/echotrace-bge"))
    parser.add_argument("--out", type=Path, default=RESULT / "final")
    parser.add_argument("--model", choices=["A","B","C"], default="C")
    parser.add_argument("--text")
    opt = parser.parse_args()
    out, base = opt.out, opt.base
    out.mkdir(parents=True, exist_ok=True)
    set_seed(11)
    torch.set_num_threads(4)
    rows, dev, old, new, pairs = audit(out, base)
    if opt.stage == "train":
        train(out, base, rows, pairs)
    elif opt.stage == "overlap":
        model = body(base)
        prior = rows + dev + old
        sims = encode(model,[r["text"] for r in new]) @ encode(model,[r["text"] for r in prior]).T
        save(out / "nearest.json", [dict(id=r["id"], text=r["text"], prior=prior[j]["text"],
             prior_id=prior[j]["id"], cosine=float(sims[i,j])) for i,r in enumerate(new) for j in [np.argmax(sims[i])]])
    elif opt.stage == "predict":
        if not opt.text:
            parser.error("--text required")
        print(await (await predictor(out, base, opt.model))(opt.text))
    else:
        pin(out / "acceptance-lock.json", dict(protocol=digest(out / "protocol.json"),
            encoder_C=manifest(out / "encoder-C"), heads={n:digest(out / f"{n}-head.json") for n in ["B","C"]},
            entry=digest(Path(__file__)), scorer=digest(ROOT / "experiments/small_models/single_sentence.py")))
        for split, cases in [("dev", dev), ("acceptance", new)]:
            for name in ["A","B","C"]:
                predict = await predictor(out, base, name)
                assert (await predict(WARMUP))["predicted"] in range(8)
                preds = []
                for r in cases:
                    start = perf_counter()
                    pred = await predict(r["text"])
                    preds.append({**r, **pred, "ms":1000*(perf_counter()-start)})
                save(out / f"{split}-{name}.json", preds)
                save(out / f"{split}-{name}-metrics.json", grade(preds, split))


if __name__ == "__main__":
    asyncio.run(main())
