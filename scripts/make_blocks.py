import sys, os, ujson, numpy as np, torch, itertools, argparse
from pathlib import Path
from glob import glob
from transformers import AutoTokenizer, set_seed

def parse_args():
    ap = argparse.ArgumentParser(description="Tokenize cleaned JSONL → fixed-size token block shards")
    ap.add_argument("--in_glob", default="data/clean/*.jsonl",
                    help="Glob for cleaned input files (JSONL with {'text': ...})")
    ap.add_argument("--out_dir", default="data/tokenized/shards",
                    help="Output directory for .pt shards")
    ap.add_argument("--model_name", default="gpt2",
                    help="HF tokenizer model name (e.g., gpt2, gpt2-medium, bert-base-uncased)")
    ap.add_argument("--block_size", type=int, default=1024,
                    help="Number of tokens per fixed block")
    ap.add_argument("--shard_blocks", type=int, default=10_000,
                    help="How many blocks per shard file")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    ap.add_argument("--max_docs", type=int, default=None,
                    help="Optional cap on number of documents to process (for quick tests)")
    ap.add_argument("--truncate", action="store_true",
                    help="If set, truncate per-doc encoding to block_size (not recommended for pretraining)")
    return ap.parse_args()

def iter_texts(paths, max_docs=None):
    count = 0
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    txt = ujson.loads(line)["text"]
                except Exception:
                    continue
                yield txt
                count += 1
                if max_docs and count >= max_docs:
                    return

def write_shard(blocks_accum, shard_idx, out_dir):
    arr = np.asarray(blocks_accum, dtype=np.int32)
    t = torch.from_numpy(arr)
    out_path = Path(out_dir) / f"blocks_{shard_idx:04d}.pt"
    torch.save(t, out_path)
    return out_path, t.size(0)

def main():
    args = parse_args()
    set_seed(args.seed)

    in_files = sorted(glob(args.in_glob))
    if not in_files:
        print(f"No input files found for pattern: {args.in_glob}")
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, model_max_length=10_000_000)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos = tok.eos_token_id

    BLOCK_SIZE = args.block_size
    SHARD_BLOCKS = args.shard_blocks

    buf = []
    blocks_accum = []
    shard_idx = 0
    docs = 0
    tokens = 0
    last_log_docs = 0

    print(f"Tokenizing {len(in_files)} files → {out_dir}")
    print(f"model={args.model_name} block_size={BLOCK_SIZE} shard_blocks={SHARD_BLOCKS}")

    for txt in iter_texts(in_files, args.max_docs):
        if args.truncate:
            ids = tok.encode(txt, truncation=True, max_length=BLOCK_SIZE-1) + [eos]
        else:
            ids = tok.encode(txt) + [eos]

        buf.extend(ids)
        tokens += len(ids)
        docs += 1

        while len(buf) >= BLOCK_SIZE:
            block = buf[:BLOCK_SIZE]
            del buf[:BLOCK_SIZE]
            blocks_accum.append(block)
            if len(blocks_accum) >= SHARD_BLOCKS:
                out_path, n = write_shard(blocks_accum, shard_idx, out_dir)
                shard_idx += 1
                blocks_accum = []
                print(f"[shard {shard_idx:04d}] wrote {n} blocks → {out_path}")

        if docs - last_log_docs >= 5000:
            last_log_docs = docs
            print(f"… processed docs={docs:,}, tokens={tokens:,}, buf={len(buf)}, shards={shard_idx}")

    if blocks_accum:
        out_path, n = write_shard(blocks_accum, shard_idx, out_dir)
        shard_idx += 1
        print(f"[final] wrote {n} blocks → {out_path}")

    print(f"Done. docs={docs:,}, tokens={tokens:,}, total_shards={shard_idx}")

if __name__ == "__main__":
    main()
