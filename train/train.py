"""LoRA fine-tune of Gemma 4 E2B. TRAINING PC ONLY.

  python train/train.py --smoke                 # 100 pairs, a few minutes, for the round-trip test
  python train/train.py --rank 16 --epochs 3
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import prompt  # noqa: E402

MODEL = "unsloth/gemma-4-E2B-it"


def read(name):
    return [json.loads(line) for line in (ROOT / "data" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accumulate", type=int, default=4)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--four-bit", action="store_true", help="use if the GPU runs out of memory")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", default=str(ROOT / "train" / "out"))
    a = p.parse_args()

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    model, tokenizer = FastModel.from_pretrained(model_name=MODEL, max_seq_length=a.max_length,
                                                 load_in_4bit=a.four_bit, full_finetuning=False)
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                     finetune_attention_modules=True, finetune_mlp_modules=True,
                                     r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none", random_state=3407)
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")

    def render(x):
        """The prompt exactly as at inference, then the answer and the template's own ending."""
        parts = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in prompt.messages(x["question"])]
        asked = tokenizer.apply_chat_template(parts, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        parts.append({"role": "assistant", "content": [{"type": "text", "text": x["sql"]}]})
        full = tokenizer.apply_chat_template(parts, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        ending = full.rsplit(x["sql"], 1)[1]
        return {"text": (asked + x["sql"] + ending).removeprefix("<bos>")}

    train, val = read("train"), read("val")
    if a.smoke:
        train, val = train[:100], val[:10]
    train_set = Dataset.from_list([render(x) for x in train])
    val_set = Dataset.from_list([render(x) for x in val])
    print("--- one training example ---\n" + train_set[0]["text"][-600:])

    longest = max(len(tokenizer(text=t["text"])["input_ids"]) for t in train_set)
    print(f"longest example: {longest} tokens (limit {a.max_length})")
    if longest > a.max_length:
        raise SystemExit("Raise --max-length: truncated examples lose their answer.")

    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, train_dataset=train_set, eval_dataset=val_set,
        args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
                       gradient_accumulation_steps=a.accumulate, num_train_epochs=1 if a.smoke else a.epochs,
                       learning_rate=a.lr, warmup_steps=5, lr_scheduler_type="linear", weight_decay=0.001,
                       optim="adamw_8bit", eval_strategy="epoch", logging_steps=5, save_strategy="no",
                       seed=3407, report_to="none", output_dir=a.out))
    trainer = train_on_responses_only(trainer, instruction_part="<|turn>user\n", response_part="<|turn>model\n")

    labels = trainer.train_dataset[0]["labels"]
    print("--- the only part the loss sees ---\n" + tokenizer.decode([t for t in labels if t != -100]))
    trainer.train()

    for config in (model.config, getattr(model.config, "text_config", None)):
        if config is not None:
            config.use_cache = True  # use_cache=False gives garbage output on E2B
    out = Path(a.out)
    model.save_pretrained(str(out / "lora"))
    tokenizer.save_pretrained(str(out / "lora"))
    model.save_pretrained_merged(str(out / "merged"), tokenizer, save_method="merged_16bit")
    print(f"saved {out / 'lora'} and {out / 'merged'}")


if __name__ == "__main__":
    main()
