from datasets import load_dataset
from pathlib import Path
import ujson

def stream(dataset_name, config_or_split, split, text_key, out_path, max_docs=None):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if config_or_split is None:
        ds = load_dataset(dataset_name, split=split, streaming=True)
    else:
        ds = load_dataset(dataset_name, config_or_split, split=split, streaming=True)

    wrote = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
            txt = None
            for k in (text_key, "text", "content", "article", "body"):
                if k in row and row[k]:
                    txt = row[k]
                    break
            if not txt:
                continue
            f.write(ujson.dumps({"text": txt}) + "\n")
            wrote += 1
            if max_docs and wrote >= max_docs:
                break
    print(f"Wrote {wrote} docs to {out_path}")

if __name__ == "__main__":
    stream("vblagoje/cc_news", None, "train", "text", "data/raw/cc_news.jsonl", max_docs=None)
    stream("wikimedia/wikipedia", "20231101.en", "train", "text", "data/raw/wikipedia.jsonl", max_docs=None)
