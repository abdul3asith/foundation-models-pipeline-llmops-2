import ujson, re, hashlib, unicodedata
from bs4 import BeautifulSoup
from bs4 import XMLParsedAsHTMLWarning
from pathlib import Path
import warnings

def basic_clean(text: str) -> str:
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).lower().strip()
    return text

def clean_file(in_path, out_path, min_words=50):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    kept = 0

    with open(in_path, "r", encoding="utf-8") as f_in, open(out_path, "w", encoding="utf-8") as f_out:
        for line in f_in:
            text = ujson.loads(line)["text"]
            text = basic_clean(text)
            if len(text.split()) < min_words:
                continue
            h = hashlib.sha1(text.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            f_out.write(ujson.dumps({"text": text}) + "\n")
            kept += 1
    print(f"Cleaned {kept} documents saved to {out_path}")

if __name__ == "__main__":
    clean_file("data/raw/cc_news.jsonl", "data/clean/cc_news_clean.jsonl")
    clean_file("data/raw/wikipedia.jsonl", "data/clean/wiki_clean.jsonl")

