import gc
import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate
from unsloth import FastModel


def run_inference(model, tokenizer, messages, max_new_tokens):
    # format and tokenize
    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,  # signal that it is model's turn
        enable_thinking=False,
        return_dict=False,
    )
    return generate(model, tokenizer, prompt=prompt_ids, max_tokens=max_new_tokens)


if __name__ == "__main__":
    models = [
        ("unsloth/Qwen3-4B", "BASE_MODEL"),
        ("outputs/final_checkpoint", "FINE_TUNED"),
    ]
    max_seq_len = 8192
    max_new_tokens = 2048
    out_dir = Path("outputs/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with open("datasets/eval_prompts.jsonl") as f:
        rows = [json.loads(line) for line in f]
    # Lets you run a few rows
    if len(sys.argv) > 1:
        rows = rows[: int(sys.argv[1])]
    
    # Load and test models sequentially to avoid OOM on my device
    for model_name, label in models:
        model, tokenizer = FastModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_len,
            load_in_4bit=True,
        )
        model.eval()
        
        with open(out_dir / f"{label}.jsonl", "w") as out:
            for i, row in enumerate(rows, 1):
                answer = run_inference(model, tokenizer, row["prompt"], max_new_tokens)
                out.write(json.dumps({"id": row["id"], "answer": answer}) + "\n")
                out.flush
                print(f"{label} {i}/{len(rows)} {row['id']}", flush=True)
            
        # Free VRAM and clear cache before loading next model
        del model, tokenizer
        gc.collect()
        mx.clear_cache()