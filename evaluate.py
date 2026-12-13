"""Reproduce the scores in results.json.

JFLEG test (747 sentences), GLEU:
    Download gleu.py from the official JFLEG repository (https://github.com/keisks/jfleg, eval/gleu.py)
    into this folder, then:
    python evaluate.py jfleg --model arsentev-ai/t5-alternative-grammar-correction --passes 3

CoNLL-2014 test (1,312 sentences), ERRANT F0.5:
    Download the CoNLL-2014 shared task test data (https://www.comp.nus.edu.sg/~nlp/conll14st.html),
    pip install errant && python -m spacy download en_core_web_sm, then:
    python evaluate.py conll --model arsentev-ai/t5-alternative-grammar-correction --passes 3 \
        --m2 conll14st-test-data/noalt/official-2014.combined.m2

Other models: --model vennify/t5-base-grammar-correction | grammarly/coedit-large | Unbabel/gec-t5_small
(each gets its own documented prefix). Add --limit N for a quick smoke test (JFLEG only),
--all-passes to also print the scores after each intermediate pass (pass 1 of a 3-pass run = 1-pass score).
"""
import argparse, os, subprocess, sys, tempfile
import torch
from sacremoses import MosesDetokenizer, MosesTokenizer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

PREFIX = {
    "vennify/t5-base-grammar-correction": "grammar: ",
    "Unbabel/gec-t5_small": "gec: ",
    "grammarly/coedit-large": "Fix grammatical errors in this sentence: ",
}


def correct(model_id, sentences, passes, max_len, batch_size=16):
    """Yield the outputs after each pass (pass 1, pass 2, ...). Batches are sorted by length to cut padding."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(device).eval()
    prefix = PREFIX.get(model_id, "grammar: ")
    cur = list(sentences)
    for _ in range(passes):
        order = sorted(range(len(cur)), key=lambda i: len(cur[i]))
        out = [None] * len(cur)
        for k in range(0, len(order), batch_size):
            idx = order[k:k + batch_size]
            b = tok([prefix + cur[i] for i in idx], return_tensors="pt", padding=True,
                    truncation=True, max_length=max_len).to(device)
            with torch.inference_mode():
                ids = model.generate(**b, max_new_tokens=max_len, num_beams=4)
            for i, x in zip(idx, tok.batch_decode(ids, skip_special_tokens=True)):
                out[i] = x.strip()
        cur = out
        yield cur


def write_lines(d, name, lines):
    path = os.path.join(d, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def jfleg(args):
    from datasets import load_dataset
    from gleu import GLEU  # official JFLEG scorer, see the docstring
    md, mt = MosesDetokenizer("en"), MosesTokenizer("en")
    ds = load_dataset("jhu-clsp/jfleg", split="test")
    rows = list(ds)[:args.limit] if args.limit else list(ds)
    src_tok = [r["sentence"].strip() for r in rows]
    refs = [[c.strip() for c in r["corrections"]] for r in rows]
    d = tempfile.mkdtemp()
    src_p = write_lines(d, "src.txt", src_tok)
    ref_p = [write_lines(d, f"ref{k}.txt", [r[k] for r in refs]) for k in range(min(len(r) for r in refs))]
    for n, hyp in enumerate(correct(args.model, [md.detokenize(s.split()) for s in src_tok], args.passes, 128), 1):
        if n < args.passes and not args.all_passes:
            continue
        hyp_p = write_lines(d, f"hyp{n}.txt", [mt.tokenize(x, escape=False, return_str=True) for x in hyp])
        g = GLEU()
        g.load_sources(src_p)
        g.load_references(ref_p)
        score = float(list(g.run_iterations(num_iterations=200, source=src_p, hypothesis=hyp_p, per_sent=False))[0][0])
        print(f"{args.model}  passes={n}  JFLEG test GLEU = {score:.3f}  (n={len(src_tok)})", flush=True)


def conll(args):
    import spacy
    m2 = args.m2
    src_tok = [l[2:].strip() for l in open(m2) if l.startswith("S ")]
    if args.limit:
        sys.exit("--limit is not supported for CoNLL: ERRANT compares against the full .m2 file")
    md = MosesDetokenizer("en")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    d = tempfile.mkdtemp()
    orig = write_lines(d, "orig.txt", src_tok)
    for n, hyp in enumerate(correct(args.model, [md.detokenize(s.split()) for s in src_tok], args.passes, 192), 1):
        if n < args.passes and not args.all_passes:
            continue
        cor = write_lines(d, f"cor{n}.txt", [" ".join(t.text for t in doc) for doc in nlp.pipe(hyp)])
        out = os.path.join(d, f"hyp{n}.m2")
        subprocess.run(["errant_parallel", "-orig", orig, "-cor", cor, "-out", out], check=True, capture_output=True)
        r = subprocess.run(["errant_compare", "-hyp", out, "-ref", m2], capture_output=True, text=True, check=True).stdout
        print(f"{args.model}  passes={n}  CoNLL-2014 test, ERRANT:")
        print("\n".join(l for l in r.splitlines() if l.strip()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("benchmark", choices=["jfleg", "conll"])
    p.add_argument("--model", default="arsentev-ai/t5-alternative-grammar-correction")
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--m2", default="conll14st-test-data/noalt/official-2014.combined.m2")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--all-passes", action="store_true", help="also score every intermediate pass (e.g. 1 and 3)")
    a = p.parse_args()
    jfleg(a) if a.benchmark == "jfleg" else conll(a)
