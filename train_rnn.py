from __future__ import annotations
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.tokenizer_spm import SpmTokenizer
from src.dataset import ZhEnJsonlDataset
from src.collate import make_collate_fn
from src.models.rnn_seq2seq import Encoder, Decoder, Seq2Seq

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--valid_jsonl", required=True)
    ap.add_argument("--spm_model", required=True)
    ap.add_argument("--save_dir", default="mt_zh_en/checkpoints/rnn_baseline")
    ap.add_argument("--direction", default="zh2en", choices=["zh2en","en2zh"])
    ap.add_argument("--max_len", type=int, default=128)

    ap.add_argument("--rnn_type", default="gru", choices=["gru","lstm"])
    ap.add_argument("--attn", default="dot", choices=["dot","general","additive"])
    ap.add_argument("--emb_dim", type=int, default=256)
    ap.add_argument("--hid_dim", type=int, default=512)
    ap.add_argument("--num_layers", type=int, default=2)

    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--teacher_forcing", type=float, default=1.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()

def run_epoch(model, loader, optimizer, criterion, device, teacher_forcing):
    model.train()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        src_ids = batch["src_ids"].to(device)
        src_lens = batch["src_lens"].to(device)
        tgt_ids = batch["tgt_ids"].to(device)

        out = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=teacher_forcing)
        logits = out.logits
        gold = tgt_ids[:, 1:]

        loss = criterion(logits.reshape(-1, logits.size(-1)), gold.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        non_pad = (gold != model.pad_id).sum().item()
        total_loss += loss.item() * non_pad
        total_tokens += non_pad

    return total_loss / max(total_tokens, 1)

@torch.no_grad()
def eval_loss(model, loader, criterion, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        src_ids = batch["src_ids"].to(device)
        src_lens = batch["src_lens"].to(device)
        tgt_ids = batch["tgt_ids"].to(device)

        out = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
        logits = out.logits
        gold = tgt_ids[:, 1:]
        loss = criterion(logits.reshape(-1, logits.size(-1)), gold.reshape(-1))

        non_pad = (gold != model.pad_id).sum().item()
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

    enc = Encoder(vocab_size, args.emb_dim, args.hid_dim, args.num_layers, tok.pad_id, rnn_type=args.rnn_type)
    dec = Decoder(vocab_size, args.emb_dim, args.hid_dim, args.num_layers, tok.pad_id, rnn_type=args.rnn_type, attn_type=args.attn)
    model = Seq2Seq(enc, dec, pad_id=tok.pad_id).to(args.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=tok.pad_id)

    print(f"Train size={len(train_ds)}  Valid size={len(valid_ds)}  Vocab={vocab_size}  Device={args.device}  attn={args.attn}")

    best_val = 1e9
    for ep in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, criterion, args.device, args.teacher_forcing)
        va = eval_loss(model, valid_loader, criterion, args.device)
        print(f"Epoch {ep:02d}: train_loss={tr:.4f}  valid_loss={va:.4f}")

        if va < best_val:
            best_val = va
            ckpt = {
                "args": vars(args),
                "model_state": model.state_dict(),
                "spm_model": args.spm_model,
            }
            path = os.path.join(args.save_dir, "best.pt")
            torch.save(ckpt, path)
            print(f"  saved: {path}")

if __name__ == "__main__":
    main()
