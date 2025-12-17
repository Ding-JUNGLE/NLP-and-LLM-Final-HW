from __future__ import annotations
import os
import math
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.tokenizer_spm import SpmTokenizer
from src.dataset import ZhEnJsonlDataset
from src.collate import make_collate_fn
from src.models.transformer_custom import TransformerCustomSeq2Seq

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--valid_jsonl", required=True)
    ap.add_argument("--spm_model", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--direction", default="zh2en", choices=["zh2en","en2zh"])
    ap.add_argument("--max_len", type=int, default=128)

    # model
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--enc_layers", type=int, default=4)
    ap.add_argument("--dec_layers", type=int, default=4)
    ap.add_argument("--ffn_dim", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--pos", default="absolute", choices=["absolute","relative"])
    ap.add_argument("--norm", default="layernorm", choices=["layernorm","rmsnorm"])
    ap.add_argument("--max_rel", type=int, default=32)

    # training
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_steps", type=int, default=400)
    ap.add_argument("--clip_grad", type=float, default=1.0)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()

def make_scheduler(optimizer, warmup_steps: int, total_steps: int):
    warmup_steps = max(int(warmup_steps), 0)
    total_steps = max(int(total_steps), 1)
    decay_steps = max(total_steps - warmup_steps, 1)

    def lr_lambda(step: int):
        step = max(step, 1)
        if warmup_steps > 0 and step <= warmup_steps:
            return step / warmup_steps
        t = min(max(step - warmup_steps, 0), decay_steps) / decay_steps
        return 0.1 + 0.9 * (0.5 * (1.0 + math.cos(math.pi * t)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

def run_epoch(model, loader, optimizer, scheduler, criterion, device, clip_grad: float):
    model.train()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        src_ids = batch["src_ids"].to(device)
        tgt_ids = batch["tgt_ids"].to(device)

        tgt_inp = tgt_ids[:, :-1]
        tgt_gold = tgt_ids[:, 1:]

        out = model(src_ids, tgt_inp)
        logits = out.logits

        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_gold.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        if clip_grad and clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        scheduler.step()

        non_pad = (tgt_gold != model.pad_id).sum().item()
        total_loss += loss.item() * non_pad
        total_tokens += non_pad

    return total_loss / max(total_tokens, 1)

@torch.no_grad()
def eval_loss(model, loader, criterion, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        src_ids = batch["src_ids"].to(device)
        tgt_ids = batch["tgt_ids"].to(device)

        tgt_inp = tgt_ids[:, :-1]
        tgt_gold = tgt_ids[:, 1:]

        out = model(src_ids, tgt_inp)
        logits = out.logits
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_gold.reshape(-1))

        non_pad = (tgt_gold != model.pad_id).sum().item()
        total_loss += loss.item() * non_pad
        total_tokens += non_pad

    return total_loss / max(total_tokens, 1)

def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    tok = SpmTokenizer(args.spm_model)
    vocab_size = tok.sp.get_piece_size()

    train_ds = ZhEnJsonlDataset(args.train_jsonl, tok, direction=args.direction, max_len=args.max_len)
    valid_ds = ZhEnJsonlDataset(args.valid_jsonl, tok, direction=args.direction, max_len=args.max_len)

    collate = make_collate_fn(tok)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collate)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate)

    model = TransformerCustomSeq2Seq(
        vocab_size=vocab_size,
        pad_id=tok.pad_id,
        d_model=args.d_model,
        nhead=args.nhead,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        ffn_dim=args.ffn_dim,
        dropout=args.dropout,
        max_len=max(2048, args.max_len + 8),
        pos_type=args.pos,
        norm_type=args.norm,
        max_rel=args.max_rel,
    ).to(args.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98), eps=1e-9)
    total_steps = args.epochs * len(train_loader)
    scheduler = make_scheduler(optimizer, warmup_steps=args.warmup_steps, total_steps=total_steps)

    criterion = nn.CrossEntropyLoss(ignore_index=tok.pad_id, label_smoothing=args.label_smoothing)

    print(f"Train={len(train_ds)} Valid={len(valid_ds)} Vocab={vocab_size} Device={args.device}")
    print(f"CustomTransformer pos={args.pos} norm={args.norm} d_model={args.d_model} head={args.nhead} enc={args.enc_layers} dec={args.dec_layers}")

    best_val = 1e9
    for ep in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, scheduler, criterion, args.device, args.clip_grad)
        va = eval_loss(model, valid_loader, criterion, args.device)
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {ep:02d}: train_loss={tr:.4f} valid_loss={va:.4f} lr={lr_now:.3e}")

        if va < best_val:
            best_val = va
            ckpt = {
                "arch": "transformer_custom",
                "args": vars(args),
                "model_state": model.state_dict(),
                "spm_model": args.spm_model,
            }
            path = os.path.join(args.save_dir, "best.pt")
            torch.save(ckpt, path)
            print(f"  saved: {path}")

if __name__ == "__main__":
    main()
