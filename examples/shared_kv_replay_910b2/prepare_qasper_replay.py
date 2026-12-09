"""Build context-first prompts from every original QASPER v0.3 test question."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from transformers import AutoTokenizer

ARCHIVE_HASH = "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != ARCHIVE_HASH:
        raise ValueError("QASPER v0.3 test archive SHA-256 mismatch")
    with tarfile.open(args.archive, "r:gz") as archive, archive.extractfile("qasper-test-v0.3.json") as test_file:
        papers = json.load(test_file)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    question_count = 0
    max_prompt = 0
    coverage = {}
    with args.output.open("w", encoding="utf-8") as output:
        for paper_id, paper in papers.items():
            sections = [
                "\n".join([section["section_name"] or "", *section["paragraphs"]]) for section in paper["full_text"]
            ]
            context = "\n\n".join([paper["title"], paper["abstract"], *sections])
            prefix_text = (
                "Answer the question using only the paper. If the answer is absent, say unanswerable.\n\n"
                f"Paper:\n{context}\n\n"
            )
            prefix = tokenizer.encode(prefix_text, add_special_tokens=False)
            questions = [
                {
                    "id": qa["question_id"],
                    "suffix": tokenizer.encode(f"Question: {qa['question']}\nAnswer:", add_special_tokens=False),
                }
                for qa in paper["qas"]
            ]
            if not questions:
                continue
            question_count += len(questions)
            max_prompt = max(max_prompt, len(prefix) + max(len(q["suffix"]) for q in questions))
            for minimum in (2048, 4096, 8192):
                for batch in (2, 4, 8):
                    label = f"prefix>={minimum}, batch>={batch}"
                    if len(prefix) >= minimum and len(questions) >= batch:
                        coverage[label] = coverage.get(label, 0) + len(questions)
            output.write(json.dumps({"id": paper_id, "prefix": prefix, "questions": questions}) + "\n")
    print(
        json.dumps(
            {
                "papers": len(papers),
                "questions": question_count,
                "max_prompt_tokens": max_prompt,
                "eligible_questions": coverage,
            }
        )
    )


if __name__ == "__main__":
    main()
