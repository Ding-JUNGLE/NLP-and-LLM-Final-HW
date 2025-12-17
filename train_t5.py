from __future__ import annotations
import argparse
import os
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    set_seed,
)
from sacrebleu.metrics import BLEU

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--valid_jsonl", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--model_name", default="google-t5/t5-base")  # 也可用 t5-small / t5-base
    ap.add_argument("--direction", default="zh2en", choices=["zh2en", "en2zh"])

    ap.add_argument("--max_src_len", type=int, default=128)
    ap.add_argument("--max_tgt_len", type=int, default=128)

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--eval_batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)

    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=200)
    ap.add_argument("--weight_decay", type=float, default=0.01)

    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_beams_eval", type=int, default=4)  # eval时用generate计算BLEU
    return ap.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    data_files = {"train": args.train_jsonl, "validation": args.valid_jsonl}
    ds = load_dataset("json", data_files=data_files)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)

    if args.direction == "zh2en":
        prefix = "translate Chinese to English: "
        src_key, tgt_key = "zh", "en"
    else:
        prefix = "translate English to Chinese: "
        src_key, tgt_key = "en", "zh"

    def preprocess(examples):
        inputs = [prefix + (x or "").strip() for x in examples[src_key]]
        targets = [(x or "").strip() for x in examples[tgt_key]]

        model_inputs = tokenizer(
            inputs,
            max_length=args.max_src_len,
            truncation=True,
        )

        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                targets,
                max_length=args.max_tgt_len,
                truncation=True,
            )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = ds.map(
        preprocess,
        batched=True,
        remove_columns=ds["train"].column_names,
        desc="Tokenizing",
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if args.fp16 else None,
    )

    bleu = BLEU()

    def compute_metrics(eval_pred):
        import numpy as np
        from sacrebleu.metrics import BLEU

        # eval_pred may be an object or a (preds, labels) tuple
        if hasattr(eval_pred, "predictions"):
            preds = eval_pred.predictions
            labels = eval_pred.label_ids
        else:
            preds, labels = eval_pred

        # preds might be a tuple
        if isinstance(preds, tuple):
            preds = preds[0]

        # preds might be logits: [bs, len, vocab]
        if hasattr(preds, "ndim") and preds.ndim == 3:
            preds = np.argmax(preds, axis=-1)

        pad = tokenizer.pad_token_id
        preds = np.where(np.asarray(preds) < 0, pad, np.asarray(preds)).astype(np.int64)
        labels = np.where(np.asarray(labels) < 0, pad, np.asarray(labels)).astype(np.int64)

        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds = [s.strip() for s in decoded_preds]
        decoded_labels = [s.strip() for s in decoded_labels]

        bleu = BLEU().corpus_score(decoded_preds, [decoded_labels]).score
        return {"bleu": bleu}
    import inspect
    _sig = inspect.signature(Seq2SeqTrainingArguments.__init__)
    _kw = dict(
        output_dir=args.save_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        logging_steps=50,
    )

    # evaluation/save strategy (兼容不同 transformers 版本)
    if "evaluation_strategy" in _sig.parameters:
        _kw["evaluation_strategy"] = "epoch"
    elif "eval_strategy" in _sig.parameters:
        _kw["eval_strategy"] = "epoch"

    if "save_strategy" in _sig.parameters:
        _kw["save_strategy"] = "epoch"
    if "save_total_limit" in _sig.parameters:
        _kw["save_total_limit"] = 2

    # best model selection
    if "load_best_model_at_end" in _sig.parameters:
        _kw["load_best_model_at_end"] = True
    if "metric_for_best_model" in _sig.parameters:
        _kw["metric_for_best_model"] = "bleu"
    if "greater_is_better" in _sig.parameters:
        _kw["greater_is_better"] = True

    # generate for eval
    if "predict_with_generate" in _sig.parameters:
        _kw["predict_with_generate"] = True
    if "generation_num_beams" in _sig.parameters:
        _kw["generation_num_beams"] = args.num_beams_eval
    if "generation_max_length" in _sig.parameters:
        _kw["generation_max_length"] = args.max_tgt_len

    # mixed precision / logging
    if "fp16" in _sig.parameters:
        _kw["fp16"] = args.fp16
    if "report_to" in _sig.parameters:
        _kw["report_to"] = "none"

    training_args = Seq2SeqTrainingArguments(**_kw)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(args.save_dir)
    tokenizer.save_pretrained(args.save_dir)
    print("Saved to:", args.save_dir)

if __name__ == "__main__":
    main()
