"""Score answer quality with the publisher's QASPER v0.3 answer evaluator."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from prepare_qasper_replay import ARCHIVE_HASH
from transformers import AutoTokenizer, GenerationConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != ARCHIVE_HASH:
        raise ValueError("QASPER v0.3 test archive SHA-256 mismatch")
    with tarfile.open(args.archive, "r:gz") as archive:
        with archive.extractfile("qasper-test-v0.3.json") as file:
            data = json.load(file)
        with archive.extractfile("qasper_evaluator.py") as file:
            evaluator = {"__name__": "qasper_publisher_evaluator"}
            exec(compile(file.read(), "qasper_evaluator.py", "exec"), evaluator)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos = GenerationConfig.from_pretrained(args.model, local_files_only=True).eos_token_id
    end_tokens = set(eos if isinstance(eos, list) else [eos])
    gold = evaluator["get_answers_and_evidence"](data, False)
    results = {}
    for run in args.runs:
        predictions = {}
        with run.open(encoding="utf-8") as file:
            for line in file:
                for request in json.loads(line)["requests"]:
                    tokens = request["output"]
                    end = next((i for i, token in enumerate(tokens) if token in end_tokens), len(tokens))
                    if request["id"] in predictions:
                        raise ValueError(f"duplicate prediction ID in {run}")
                    predictions[request["id"]] = {
                        "answer": tokenizer.decode(tokens[:end], skip_special_tokens=True),
                        "evidence": [],
                    }
        if not predictions.keys() <= gold.keys():
            raise ValueError(f"unknown prediction IDs in {run}")
        score = evaluator["evaluate"](
            {id_: references for id_, references in gold.items() if id_ in predictions},
            predictions,
        )
        results[run.stem] = {
            "questions": len(predictions),
            "answer_f1": score["Answer F1"],
            "answer_f1_by_type": score["Answer F1 by type"],
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
