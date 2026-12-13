"""Test the model on your own text and see its corrections next to vennify/t5-base-grammar-correction.

    pip install "transformers>=4.40" torch sentencepiece

    python examples/compare.py --text "She don't like going to school on mondays."
    python examples/compare.py --file my_sentences.txt            # one sentence per line
    python examples/compare.py --file emails.csv --column body    # CSV, one text per row
    python examples/compare.py --file essay.txt --split           # long text: split into sentences first
    python examples/compare.py --file my_sentences.txt --out diff.csv --no-baseline

Prints one block per sentence: the source, this model's output and vennify's output.
Lines that a model left unchanged are marked "(no change)". With --out, writes a CSV
(source, this_model, vennify, this_model_changed, vennify_changed).
"""
import argparse, csv, re, sys
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

OURS = "arsentev-ai/t5-alternative-grammar-correction"
BASELINE = "vennify/t5-base-grammar-correction"
SENT_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def load_texts(args):
    if args.text:
        texts = [args.text]
    elif args.file.lower().endswith(".csv"):
        with open(args.file, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        col = args.column or next(iter(rows[0]))
        texts = [r[col] for r in rows]
    else:
        with open(args.file, encoding="utf-8") as f:
            texts = [l.rstrip("\n") for l in f]
    texts = [t.strip() for t in texts if t.strip()]
    if args.split:
        texts = [s for t in texts for s in SENT_END.split(t) if s.strip()]
    return texts


def correct(name, texts, passes, batch_size):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()
    for _ in range(passes):
        out = []
        for i in range(0, len(texts), batch_size):
            b = tok(["grammar: " + t for t in texts[i:i + batch_size]], return_tensors="pt",
                    padding=True, truncation=True, max_length=128).to(device)
            with torch.inference_mode():
                ids = model.generate(**b, num_beams=4, max_length=128)
            out += [t.strip() for t in tok.batch_decode(ids, skip_special_tokens=True)]
        texts = out
    return texts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="a single sentence")
    src.add_argument("--file", help=".txt (one sentence per line) or .csv")
    p.add_argument("--column", help="CSV column with the text (default: first column)")
    p.add_argument("--split", action="store_true", help="split each text into sentences first")
    p.add_argument("--passes", type=int, default=1, help="passes for this model (default 1, see README)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--no-baseline", action="store_true", help="skip vennify")
    p.add_argument("--out", help="write a CSV with all outputs")
    args = p.parse_args()

    texts = load_texts(args)
    ours = correct(OURS, texts, args.passes, args.batch_size)
    # vennify is documented with a single generate call
    base = None if args.no_baseline else correct(BASELINE, texts, 1, args.batch_size)

    changed_ours = changed_base = 0
    rows = []
    for i, src_text in enumerate(texts):
        o = ours[i]
        b = base[i] if base else ""
        changed_ours += o != src_text
        changed_base += bool(base) and b != src_text
        rows.append({"source": src_text, "this_model": o, "vennify": b,
                     "this_model_changed": int(o != src_text), "vennify_changed": int(bool(base) and b != src_text)})
        print(f"[{i + 1}] source      : {src_text}")
        print(f"    this model  : {o}" + ("  (no change)" if o == src_text else ""))
        if base:
            print(f"    vennify     : {b}" + ("  (no change)" if b == src_text else ""))
        print()
    print(f"{len(texts)} sentences. Changed by this model: {changed_ours}"
          + ("" if base is None else f", by vennify: {changed_base}"))
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
