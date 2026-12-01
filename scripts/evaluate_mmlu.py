"""Run the lab's zero-shot MMLU evaluation and cache per-question results."""

import argparse
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/mmlu/all/test-00000-of-00001.parquet"
MODELS = (
    "Llama-3.2-3B-Instruct",
    "Qwen2.5-7B-Instruct",
    "Meta-Llama-3.1-8B-Instruct",
    "gemma-3-4b-it",
)
PROMPT = """The following is a multiple choice question about {subject}.
Reply with only the letter of the correct answer: A, B, C, or D.

{question}
A. {a}
B. {b}
C. {c}
D. {d}
Answer:"""
MAX_NEW_TOKENS = 8
ANSWER_PATTERN = re.compile(r"(?:([ABCD])|\(\s*([ABCD])\s*\))\s*[.!?,;:]?")


def parse_answer(raw):
    match = ANSWER_PATTERN.fullmatch(raw.strip())
    return (match[1] or match[2]) if match else None


def evaluate(db, name, rows, source_hash, batch_size, row_ids):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration
    from tqdm import tqdm

    path = ROOT.parent / "models" / name
    files = sorted(path.glob("*.safetensors")) + sorted(path.glob("*.json"))
    config = {
        "source_sha256": source_hash,
        "prompt": PROMPT,
        "parser": ANSWER_PATTERN.pattern,
        "max_new_tokens": MAX_NEW_TOKENS,
        "decoding": "greedy",
        "dtype": "bfloat16",
        "batch_size": batch_size,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model_files": [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files],
    }
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    with db:
        db.execute("INSERT OR IGNORE INTO runs VALUES (?, ?, ?)",
                   (name, run_id, json.dumps(config)))
    completed = {row_id for (row_id,) in db.execute(
        "SELECT row_id FROM answers WHERE model = ? AND run_id = ?", (name, run_id)
    )}
    pending = [i for i in row_ids if i not in completed]
    print(f"{name}: {len(row_ids) - len(pending)}/{len(row_ids)} cached", flush=True)
    if pending:
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model_class = Gemma3ForConditionalGeneration if name == "gemma-3-4b-it" else AutoModelForCausalLM
        model = model_class.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16
        ).to("cuda:0").eval()
        for start in tqdm(range(0, len(pending), batch_size), desc=name, unit="batch"):
            records = []
            indices = pending[start:start + batch_size]
            prompts = []
            for row_id in indices:
                row = rows[row_id]
                a, b, c, d = row["choices"]
                prompt = PROMPT.format(subject=row["subject"], question=row["question"],
                                       a=a, b=b, c=c, d=d)
                prompts.append(tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True,
                ))
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False,
                               return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                output = model.generate(
                    **inputs, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS,
                    pad_token_id=tokenizer.pad_token_id,
                )
            decoded = tokenizer.batch_decode(
                output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
            )
            for row_id, raw in zip(indices, decoded, strict=True):
                answer = parse_answer(raw)
                gold = "ABCD"[rows[row_id]["answer"]]
                records.append((name, run_id, row_id, raw, answer, gold, int(answer == gold)))
            with db:
                db.executemany("INSERT OR IGNORE INTO answers VALUES (?, ?, ?, ?, ?, ?, ?)", records)

    requested = set(row_ids)
    scores = [
        (answer, correct)
        for row_id, answer, correct in db.execute(
            "SELECT row_id, answer, correct FROM answers WHERE model = ? AND run_id = ?",
            (name, run_id),
        )
        if row_id in requested
    ]
    total = len(scores)
    if total != len(row_ids):
        raise RuntimeError(f"{name}: expected {len(row_ids)} answers, found {total}")
    correct = sum(score for _, score in scores)
    invalid = sum(answer is None for answer, _ in scores)
    print(f"{name}: {correct}/{total} correct ({100 * correct / total:.2f}%), "
          f"{invalid} invalid, run_id={run_id}", flush=True)


def selected_rows(budget, rows, source_hash, selection_method="quantile"):
    artifacts = ROOT / "artifacts"
    if selection_method == "quantile":
        manifest = artifacts / "quantile" / "mmlu_quantile.json"
    else:
        manifest = artifacts / "mmlu_facility_location.json"
    selection = json.loads(manifest.read_text(encoding="utf-8"))
    submission = json.loads(
        (manifest.parent / f"selection_{budget}.json").read_text(encoding="utf-8")
    )
    if selection["source_sha256"] != source_hash:
        raise ValueError("Selection was generated from a different Parquet file")
    indices = selection["runs"][str(budget)]["row_indices"]
    if (
        len(indices) != budget
        or any(type(i) is not int or not 0 <= i < len(rows) for i in indices)
        or len(set(indices)) != budget
    ):
        raise ValueError(f"Invalid row indices for budget {budget}")
    questions = [rows[i]["question"] for i in indices]
    if len(set(questions)) != budget or submission != {"budget": budget, "questions": questions}:
        raise ValueError(f"Row indices do not match selection_{budget}.json")
    return indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append",
                        help="Evaluate this model. Repeat to select multiple. Default: all four.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--limit", type=int, help="Evaluate the first N rows (default: 32)")
    target.add_argument("--budget", type=int, choices=(1000, 3000, 5000),
                        help="Evaluate a saved subset")
    parser.add_argument("--selection-method", choices=("quantile", "fl"), default="quantile",
                        help="Subset method for --budget (default: quantile)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--db", type=Path, default=ROOT / "artifacts/mmlu_evaluation.sqlite3")
    args = parser.parse_args()
    limit = args.limit if args.limit is not None else 32
    if not 1 <= limit <= 14042 or args.batch_size < 1:
        parser.error("--limit must be between 1 and 14042 and --batch-size must be positive")

    import pyarrow.parquet as pq
    import torch

    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    rows = pq.read_table(SOURCE, columns=["question", "subject", "choices", "answer"]).to_pylist()
    if len(rows) != 14042:
        raise ValueError(f"Expected 14042 MMLU rows, found {len(rows)}")
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    row_ids = (
        selected_rows(args.budget, rows, source_hash, args.selection_method)
        if args.budget else range(limit)
    )
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.db)) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                model TEXT, run_id TEXT, config TEXT, PRIMARY KEY (model, run_id)
            );
            CREATE TABLE IF NOT EXISTS answers (
                model TEXT, run_id TEXT, row_id INTEGER, raw_output TEXT,
                answer TEXT, gold TEXT, correct INTEGER,
                PRIMARY KEY (model, run_id, row_id)
            );
        """)
        for name in dict.fromkeys(args.model or MODELS):
            evaluate(db, name, rows, source_hash, args.batch_size, row_ids)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
