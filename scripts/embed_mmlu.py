import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

source = Path("data/mmlu/all/test-00000-of-00001.parquet")
rows = load_dataset("parquet", data_files={"test": str(source)}, split="test")
assert len(rows) == 14_042, len(rows)

texts = []
for row in rows:
    choices = row["choices"]
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", choices))
    texts.append(
        f"Subject: {row['subject']}\nQuestion: {row['question']}\n"
        f"{options}\nCorrect answer: {choices[row['answer']]}"
    )

model_path = "/data/shanjinman/models/Qwen3-Embedding-4B"
model = SentenceTransformer(
    model_path,
    device="cuda:0",
    model_kwargs={"dtype": torch.bfloat16},
    local_files_only=True,
)
model.tokenizer.padding_side = "left"
model.max_seq_length = 8192

vectors = model.encode(
    texts, batch_size=8, normalize_embeddings=True, show_progress_bar=True
).astype(np.float32, copy=False)
assert vectors.shape == (14_042, 2560), vectors.shape
assert np.isfinite(vectors).all()

output = Path("artifacts/mmlu_test_embeddings.npy")
output.parent.mkdir(parents=True, exist_ok=True)
np.save(output, vectors)
output.with_suffix(".json").write_text(
    json.dumps(
        {
            "source": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "model_path": model_path,
            "shape": list(vectors.shape),
            "row_order": "source_parquet",
            "input_fields": ["subject", "question", "choices", "correct_answer_text"],
            "max_seq_length": 8192,
            "padding_side": "left",
            "normalized": True,
        },
        indent=2,
    ) + "\n",
    encoding="utf-8",
)
print(f"已保存 {vectors.shape} 到 {output}")