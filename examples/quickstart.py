"""Correct English grammar with T5 Grammar Correction.

    pip install "transformers>=4.40" torch sentencepiece
    python examples/quickstart.py
"""
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

NAME = "arsentev-ai/t5-alternative-grammar-correction"
tokenizer = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(NAME).eval()


def correct(texts, passes=1, batch_size=16):
    """Correct a list of sentences. passes=3 feeds the output back in for fuller rewrites (see README)."""
    for _ in range(passes):
        out = []
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(["grammar: " + t for t in texts[i:i + batch_size]],
                              return_tensors="pt", padding=True, truncation=True, max_length=128)
            ids = model.generate(**batch, num_beams=4, max_length=128)
            out += [t.strip() for t in tokenizer.batch_decode(ids, skip_special_tokens=True)]
        texts = out
    return texts


if __name__ == "__main__":
    sentences = [
        'This sentences has has bads grammar.',
        'If I would have known, I would of come earlier.',
        'Their going to there house after the meeting finish.',
        'The informations you sent me was very usefull.',
    ]
    for before, after in zip(sentences, correct(sentences)):
        print(f"{before}\n  -> {after}\n")
