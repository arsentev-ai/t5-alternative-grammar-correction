<p align="center">
  <img alt="T5 Grammar Correction by Evgenii Arsentev: open MIT alternative to vennify/t5-base-grammar-correction" src="assets/banner.png" width="100%">
</p>

# T5 Grammar Correction: open MIT alternative to vennify/t5-base-grammar-correction

<p align="center">
  <a href="https://huggingface.co/arsentev-ai/t5-alternative-grammar-correction"><img alt="Hugging Face model" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-t5--alternative--grammar--correction-ffcc4d"></a>
  <a href="https://github.com/arsentev-ai/t5-alternative-grammar-correction"><img alt="GitHub code and evaluation" src="https://img.shields.io/badge/GitHub-code%20%26%20evaluation-24292f?logo=github"></a>
  <a href="https://doi.org/10.5281/zenodo.25154444"><img alt="DOI 10.5281/zenodo.25154444" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25154444-2a78d6"></a>
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2a78d6">
  <img alt="Commercial use allowed" src="https://img.shields.io/badge/commercial%20use-allowed-1baf7a">
  <img alt="CoNLL-2014 F0.5 0.506" src="https://img.shields.io/badge/CoNLL--2014%20F0.5-0.506-59636e">
  <img alt="783M parameters" src="https://img.shields.io/badge/parameters-783M-59636e">
</p>

This model generates a revised version of English text with fewer grammatical errors. It accepts the same `grammar: ` prefix as [vennify/t5-base-grammar-correction](https://huggingface.co/vennify/t5-base-grammar-correction), so it replaces it without code changes. It is licensed MIT and may be used commercially; vennify (CC BY-NC-SA 4.0) and [CoEdIT-large](https://huggingface.co/grammarly/coedit-large) (CC BY-NC 4.0) may not.

On the CoNLL-2014 test set, which none of the compared models was trained on, it scores 0.506 ERRANT F0.5 against 0.495 for vennify and 0.480 for CoEdIT-large.

| Before | After |
|---|---|
| This sentences has has bads grammar. | This sentence has bad grammar. |
| If I would have known, I would of come earlier. | If I had known, I would have come earlier. |
| Their going to there house after the meeting finish. | They are going to their house after the meeting finishes. |
| The informations you sent me was very usefull. | The information you sent me was very useful. |
| I have went to London last year and it was very interesting experience. | I went to London last year, and it was a very interesting experience. |
| She don't like going to school on mondays. | She doesn't like going to school on Mondays. |

## Usage

```
pip install "transformers>=4.40" torch sentencepiece
```

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

name = "arsentev-ai/t5-alternative-grammar-correction"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name)

def correct(text, passes=3):
    # Add the prefix "grammar: " before each input; the output is fed back in for 3 passes
    for _ in range(passes):
        inputs = tokenizer("grammar: " + text, return_tensors="pt", truncation=True, max_length=128)
        output = model.generate(**inputs, num_beams=4, max_length=128)
        text = tokenizer.decode(output[0], skip_special_tokens=True)
    return text

print(correct("This sentences has has bads grammar."))  # This sentence has bad grammar.
```

Code written for vennify with [Happy Transformer](https://github.com/EricFillion/happy-transformer) works after changing the model name:

```python
from happytransformer import HappyTextToText, TTSettings

happy_tt = HappyTextToText("T5", "arsentev-ai/t5-alternative-grammar-correction")
args = TTSettings(num_beams=4, min_length=1, max_length=128)

# Add the prefix "grammar: " before each input
result = happy_tt.generate_text("grammar: This sentences has has bads grammar.", args=args)
print(result.text)
```

One pass is a single `generate` call. The scores below use 3 passes; see Limitations for what one pass gives.

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-results-dark.svg">
    <img alt="CoNLL-2014 F0.5: this model 0.506, Unbabel gec-t5_small 0.540, vennify 0.495, CoEdIT-large 0.480. JFLEG GLEU: this model 0.595, Unbabel 0.591, vennify 0.660 (trained on JFLEG), CoEdIT-large 0.587." src="assets/chart-results-light.svg" width="100%">
  </picture>
</p>

| Model | License | Commercial use | Parameters | CoNLL-2014 test, ERRANT F0.5 | JFLEG test, GLEU |
|---|---|---|---|---|---|
| **This model** | MIT | yes | 783M | **0.506** | **0.595** |
| [vennify/t5-base-grammar-correction](https://huggingface.co/vennify/t5-base-grammar-correction) | CC BY-NC-SA 4.0 | no | 223M | 0.495 | 0.660\* |
| [grammarly/coedit-large](https://huggingface.co/grammarly/coedit-large) | CC BY-NC 4.0 | no | 783M | 0.480 | 0.587 |
| [Unbabel/gec-t5_small](https://huggingface.co/Unbabel/gec-t5_small) | Apache-2.0 | yes | 61M | 0.540 | 0.591 |

\* vennify was trained on JFLEG, so its JFLEG score is not a held-out result. On CoNLL-2014, which none of the four models was trained on, this model scores higher than vennify and CoEdIT-large. Unbabel gec-t5_small, also open and 13 times smaller, scores higher on CoNLL-2014.

CoNLL-2014: 1,312 sentences of the official test set, scored with ERRANT against the combined reference. JFLEG: 747 sentences of the test set, GLEU as in the official JFLEG scorer. Each model was run with its own documented prefix and 4-beam search. All scores in the table are from the final model; for how often JFLEG test was looked at, see Limitations.

## How it was trained and evaluated

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-process-dark.svg">
    <img alt="Process: 1 a teacher model writes corrections, 2 the student trains in rounds, 3 a held-out exam after each round picks the best round, stopping after two rounds without gain, 4 final test on CoNLL-2014 and JFLEG." src="assets/chart-process-light.svg" width="100%">
  </picture>
</p>

- **Distillation from a teacher.** A larger language model wrote corrected versions of learner-style English sentences; synthetic grammatical-error pairs were added. The student is [google/flan-t5-large](https://huggingface.co/google/flan-t5-large).
- **Rounds with an exam.** Training ran in rounds. After each round the model was scored on a held-out split that it never trained on.
- **Best round wins.** The round with the best exam score was kept; training stopped after two rounds without improvement. The number of passes (3) was chosen on JFLEG validation before any test score was computed.
- **Final test on public sets.** CoNLL-2014 and JFLEG were used only for scoring, never for training.

Training data includes sentence edits derived from C4_200M (CC BY 4.0).

## Limitations

- **Not smaller or faster than CoEdIT-large.** Both have 783M parameters, and 3 passes take about three times as long as one. On CPU, CoEdIT-large takes about 1.3 s per sentence per pass.
- **Unbabel/gec-t5_small is stronger on CoNLL-2014** (0.540 vs 0.506) with 13 times fewer parameters, and close on JFLEG. This model is an open alternative to vennify and CoEdIT, not the strongest open grammar model.
- **JFLEG test was looked at twice** during development (after the third training round and after the final fine-tuning), so its score is not a fully clean first look. CoNLL-2014 was scored once.
- **One pass vs three.** With one pass the model scores 0.513 on CoNLL-2014 (higher) and 0.543 on JFLEG validation (lower). The 3-pass setting was chosen on JFLEG validation in advance and was not changed after seeing test scores.
- **English only**, sentence-level input up to 128 tokens. Longer text should be split into sentences.
- Like any correction model, it can change meaning or miss errors. Review corrections where accuracy matters.

## Files

- [`examples/quickstart.py`](examples/quickstart.py): correct a batch of sentences.
- [`evaluate.py`](evaluate.py): reproduce the CoNLL-2014 and JFLEG scores for this model and the three others.
- [`results.json`](results.json): all numbers from this page.

## License

MIT, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The base model [google/flan-t5-large](https://huggingface.co/google/flan-t5-large) is Apache-2.0. This model is independent and is not affiliated with or endorsed by the authors of vennify, CoEdIT or Unbabel gec-t5.

## Citation

```bibtex
@software{arsentev_2026_t5_alternative_grammar_correction,
  author  = {Arsentev, Evgenii},
  title   = {T5 Grammar Correction: an open MIT-licensed alternative to vennify/t5-base-grammar-correction},
  year    = {2026},
  doi     = {10.5281/zenodo.25154444},
  url     = {https://huggingface.co/arsentev-ai/t5-alternative-grammar-correction}
}
```

## Author

Evgenii Arsentev, researcher and developer of open-source AI tools. More models: [huggingface.co/arsentev-ai](https://huggingface.co/arsentev-ai) · code: [github.com/arsentev-ai](https://github.com/arsentev-ai) · [arsentev.ai](https://arsentev.ai)
