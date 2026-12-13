"""Correct a long text (email, document, ticket) with T5 Grammar Correction.

The model works on one sentence at a time (up to 128 tokens). This script splits the text into
paragraphs and sentences, corrects all sentences in length-sorted batches, and joins them back
with the original paragraph breaks.

    pip install -r requirements.txt

    python examples/correct_long_text.py                         # built-in demo text
    python examples/correct_long_text.py --file letter.txt       # your text, result to stdout
    python examples/correct_long_text.py --file letter.txt --out letter.fixed.txt --passes 3
    cat letter.txt | python examples/correct_long_text.py --file -

Sentences longer than 128 tokens are not truncated: they are left unchanged and counted in the
summary printed to stderr, so no text is ever lost.
"""
import argparse, re, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

NAME = "arsentev-ai/t5-alternative-grammar-correction"
PREFIX = "grammar: "
MAX_TOKENS = 128
# Sentence end: . ! ? followed by whitespace and an upper-case letter, digit or opening quote/bracket.
SENT_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")

DEMO = """Hi Mark, thank you for you quick reply. We has reviewed the contract and their are two points we would like to discuss. The delivery date in section 4 are not realistic for us, because our supplier need at least six weeks.

Could we move the call to thursday? I will send you the updated draft tomorrow morning, after our lawyer check it.

The service restart automatically when the config file change. If the API return 500 error, the client retry three times and then it log the error to the file."""


def split(text):
    """Return paragraphs as lists of sentences. Blank lines separate paragraphs."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [[s for s in SENT_END.split(" ".join(p.split())) if s] for p in paragraphs]


def correct_sentences(sentences, tok, model, passes=1, batch_size=16):
    device = model.device
    fits = [len(tok(PREFIX + s).input_ids) <= MAX_TOKENS for s in sentences]
    todo = [i for i, ok in enumerate(fits) if ok]
    out = list(sentences)
    for _ in range(passes):
        todo.sort(key=lambda i: len(out[i]))  # similar lengths in one batch = less padding
        for k in range(0, len(todo), batch_size):
            idx = todo[k:k + batch_size]
            b = tok([PREFIX + out[i] for i in idx], return_tensors="pt", padding=True).to(device)
            with torch.inference_mode():
                ids = model.generate(**b, num_beams=4, max_length=MAX_TOKENS)
            for i, s in zip(idx, tok.batch_decode(ids, skip_special_tokens=True)):
                out[i] = s.strip()
    return out, fits.count(False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", help="text file to correct ('-' = stdin); default: built-in demo text")
    p.add_argument("--out", help="write the corrected text here instead of stdout")
    p.add_argument("--passes", type=int, default=1, help="1 = default; 3 = fluency mode, about 3x slower")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--revision", default=None, help="pin a Hugging Face commit sha (see README)")
    a = p.parse_args()

    if a.file == "-":
        text = sys.stdin.read()
    elif a.file:
        text = open(a.file, encoding="utf-8").read()
    else:
        text = DEMO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(NAME, revision=a.revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(NAME, revision=a.revision).to(device).eval()

    paragraphs = split(text)
    flat = [s for para in paragraphs for s in para]
    t0 = time.time()
    fixed, too_long = correct_sentences(flat, tok, model, a.passes, a.batch_size)
    elapsed = time.time() - t0

    it = iter(fixed)
    result = "\n\n".join(" ".join(next(it) for _ in para) for para in paragraphs) + "\n"
    if a.out:
        open(a.out, "w", encoding="utf-8").write(result)
    else:
        sys.stdout.write(result)
    changed = sum(x != y for x, y in zip(flat, fixed))
    print(f"\n{len(paragraphs)} paragraphs, {len(flat)} sentences, {changed} changed, "
          f"{too_long} left unchanged (over {MAX_TOKENS} tokens); {elapsed:.1f} s on {device}, passes={a.passes}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
