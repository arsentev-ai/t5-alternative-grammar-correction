"""Edit safety on the CoNLL-2014 test set:
(a) how often a model changes sentences that both annotators left unchanged,
(b) how often numbers in the source are lost or altered (sentences that contain numbers).

    bash reproduce.sh            # once: creates .venv and downloads conll14st-test-data
    .venv/bin/python edit_safety.py                                   # all four models
    .venv/bin/python edit_safety.py arsentev-ai/t5-alternative-grammar-correction

Writes edit_safety.json (the numbers in the README) and the outputs per model.
"""
import json, re, sys
import torch
from sacremoses import MosesDetokenizer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
M2 = "conll14st-test-data/noalt/official-2014.combined.m2"
PREFIX = {"vennify/t5-base-grammar-correction": "grammar: ", "Unbabel/gec-t5_small": "gec: ",
          "grammarly/coedit-large": "Fix grammatical errors in this sentence: "}
blocks = open(M2).read().strip().split("\n\n")
md = MosesDetokenizer("en")
src, noop = [], []
for b in blocks:
    lines = b.split("\n")
    src.append(md.detokenize(lines[0][2:].split()))
    edits = [l for l in lines[1:] if l.startswith("A ") and "|||noop|||" not in l]
    noop.append(len(edits) == 0)

def run(name, texts, passes, bs=16):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()
    p = PREFIX.get(name, "grammar: ")
    for _ in range(passes):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]
            b = tok([p + texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=192)
            with torch.inference_mode():
                ids = model.generate(**b, num_beams=4, max_new_tokens=192)
            for i, x in zip(idx, tok.batch_decode(ids, skip_special_tokens=True)):
                out[i] = x.strip()
        texts = out
    return texts

norm = lambda s: re.sub(r"\s+", "", s)
nums = lambda s: sorted(re.findall(r"\d+(?:[.,]\d+)*", s))
setups = [("arsentev-ai/t5-alternative-grammar-correction", 1), ("arsentev-ai/t5-alternative-grammar-correction", 3),
          ("vennify/t5-base-grammar-correction", 1), ("Unbabel/gec-t5_small", 1), ("grammarly/coedit-large", 1)]
if len(sys.argv) > 1: setups = [s for s in setups if s[0] in sys.argv[1:]]
idx_num = [i for i, s in enumerate(src) if nums(s)]
res = {"n_sentences": len(src), "n_unchanged_by_annotators": sum(noop), "n_with_numbers": len(idx_num), "models": {}}
keep = sorted(set(i for i in range(len(src)) if noop[i]) | set(idx_num))
res["n_scored_subset"] = len(keep)
for name, passes in setups:
    sub = run(name, [src[i] for i in keep], passes)
    out = dict(zip(keep, sub))
    changed = sum(1 for i in range(len(src)) if noop[i] and norm(out[i]) != norm(src[i]))
    numbad = sum(1 for i in idx_num if nums(out[i]) != nums(src[i]))
    r = {"passes": passes, "changed_correct": changed, "changed_correct_rate": round(changed / sum(noop), 3),
         "numbers_altered": numbad, "numbers_altered_rate": round(numbad / len(idx_num), 3)}
    res["models"][f"{name}|{passes}"] = r
    json.dump({"src": [src[i] for i in keep], "out": sub}, open(f"safety_{name.split('/')[1]}_{passes}.json", "w"))
    print(name, r, flush=True)
json.dump(res, open("edit_safety.json", "w"), indent=1)
print(json.dumps(res, indent=1))
