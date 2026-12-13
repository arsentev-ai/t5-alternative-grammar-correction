<p align="center">
  <img alt="T5 Grammar Correction by Evgenii Arsentev: MIT-licensed drop-in replacement for vennify/t5-base-grammar-correction" src="assets/banner.png" width="100%">
</p>

# T5 Grammar Correction: MIT-licensed drop-in replacement for vennify/t5-base-grammar-correction and CoEdIT

<p align="center">
  <a href="https://huggingface.co/arsentev-ai/t5-alternative-grammar-correction"><img alt="Hugging Face model" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-t5--alternative--grammar--correction-ffcc4d"></a>
  <a href="https://github.com/arsentev-ai/t5-alternative-grammar-correction"><img alt="GitHub code and evaluation" src="https://img.shields.io/badge/GitHub-code%20%26%20evaluation-24292f?logo=github"></a>
  <a href="https://doi.org/10.5281/zenodo.25154444"><img alt="DOI 10.5281/zenodo.25154444" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25154444-2a78d6"></a>
  <img alt="Version 1.0.1" src="https://img.shields.io/badge/version-1.0.1-59636e">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2a78d6">
  <img alt="Commercial use allowed" src="https://img.shields.io/badge/commercial%20use-allowed-1baf7a">
  <img alt="Weights: safetensors" src="https://img.shields.io/badge/weights-safetensors-59636e">
  <img alt="CoNLL-2014 F0.5 0.506" src="https://img.shields.io/badge/CoNLL--2014%20F0.5-0.506-59636e">
  <img alt="JFLEG GLEU 0.595" src="https://img.shields.io/badge/JFLEG%20GLEU-0.595-59636e">
  <img alt="783M parameters" src="https://img.shields.io/badge/parameters-783M-59636e">
</p>

**T5 Grammar Correction is an open English grammar-correction model (Flan-T5-large, 783M parameters) under the MIT license that replaces vennify/t5-base-grammar-correction and grammarly/coedit-large in commercial products, which their non-commercial licenses do not allow.**

- **Commercial use allowed.** MIT license. [vennify/t5-base-grammar-correction](https://huggingface.co/vennify/t5-base-grammar-correction) is CC BY-NC-SA 4.0 and [grammarly/coedit-large](https://huggingface.co/grammarly/coedit-large) is CC BY-NC 4.0: neither may be used in a paid product.
- **Higher accuracy than vennify and CoEdIT on CoNLL-2014**, the standard benchmark none of the compared models was trained on: 0.506 ERRANT F0.5 against 0.495 (vennify) and 0.480 (CoEdIT-large).
- **Highest JFLEG score among the compared models not trained on JFLEG:** 0.595 GLEU against 0.591 (Unbabel gec-t5_small) and 0.587 (CoEdIT-large).
- **Drop-in replacement for vennify:** the same `grammar: ` prefix and the same Transformers / Happy Transformer code. Change the model name and nothing else.
- **Self-hosted and auditable:** safetensors weights, runs on CPU or GPU, your text never leaves your servers. Evaluation is reproducible with [one command](#reproduce-in-one-command).

| Model | License | Commercial use | CoNLL-2014 F0.5 | JFLEG GLEU | Size |
|---|---|---|---|---|---|
| **This model** | MIT | **yes** | **0.506** | **0.595** | 783M |
| [vennify/t5-base-grammar-correction](https://huggingface.co/vennify/t5-base-grammar-correction) | CC BY-NC-SA 4.0 | no | 0.495 | 0.660\* | 223M |
| [grammarly/coedit-large](https://huggingface.co/grammarly/coedit-large) | CC BY-NC 4.0 | no | 0.480 | 0.587 | 783M |
| [Unbabel/gec-t5_small](https://huggingface.co/Unbabel/gec-t5_small) | Apache-2.0 | yes | 0.540 | 0.591 | 61M |

\* vennify was trained on JFLEG, so its JFLEG score is not a held-out result. All scores were computed by us with the same scoring code for every model on the full test sets; this model's scores are confirmed by a fresh run of [`reproduce.sh`](#reproduce-in-one-command). Details in [Results](#results).

| Before | After |
|---|---|
| This sentences has has bads grammar. | This sentence has bad grammar. |
| If I would have known, I would of come earlier. | If I had known, I would have come earlier. |
| Their going to there house after the meeting finish. | They are going to their house after the meeting finishes. |
| The informations you sent me was very usefull. | The information you sent me was very useful. |
| I have went to London last year and it was very interesting experience. | I went to London last year, and it was a very interesting experience. |
| She don't like going to school on mondays. | She doesn't like going to school on Mondays. |

## Quick start

```
pip install "transformers>=4.40" torch sentencepiece
```

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

name = "arsentev-ai/t5-alternative-grammar-correction"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name)

def correct(text, passes=1):
    # Add the prefix "grammar: " before each input. passes=3 feeds the output back in (see "One pass or three").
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

The model works on one sentence at a time (up to 128 tokens). For paragraphs and documents, split into sentences, correct them in a batch and join them back; [`examples/quickstart.py`](examples/quickstart.py) shows batching and [`examples/compare.py --split`](examples/compare.py) shows splitting.

## Which model should I pick

| Your situation | Pick | Why |
|---|---|---|
| You use vennify/t5-base-grammar-correction and need commercial rights | **This model** | Same `grammar: ` prefix and code; MIT; higher CoNLL-2014 score (0.513 with 1 pass, 0.506 with 3, vs 0.495) |
| You use grammarly/coedit-large and need commercial rights | **This model** | Same size (783M); MIT; higher on CoNLL-2014 (0.506 vs 0.480) and JFLEG (0.595 vs 0.587). Replace the CoEdIT instruction with `grammar: ` |
| You want fluent, native-sounding rewrites, not only minimal fixes | **This model, 3 passes** | Highest JFLEG score among the compared models not trained on JFLEG |
| You need the smallest memory footprint (edge devices, very small servers) | [Unbabel/gec-t5_small](https://huggingface.co/Unbabel/gec-t5_small) | 61M parameters, Apache-2.0, 0.540 on CoNLL-2014; uses its own `gec: ` prefix, so it is not a drop-in replacement for vennify |
| Text is not in English | None of these | All four models are English-only |

### One pass or three

The model can run once, or feed its output back in for more passes.

| Setting | CoNLL-2014 F0.5 | JFLEG test GLEU | CPU time per sentence, batch of 20 |
|---|---|---|---|
| **1 pass (recommended default)** | **0.513** | 0.583 | 0.30 s |
| 3 passes | 0.506 | **0.595** | 0.87 s |

**Recommendation: use 1 pass by default.** It is about three times faster, scores higher on CoNLL-2014 (minimal, precise corrections) and matches how vennify is called (a single `generate`). Use 3 passes when you want fuller, more fluent rewrites: it scores higher on JFLEG, which rewards native-sounding text. The 3-pass setting was chosen on JFLEG validation before any test score was computed, which is why the headline numbers (0.506 / 0.595) use 3 passes.

## Requirements and speed

| | Value | Source |
|---|---|---|
| Parameters | 783M | model config |
| Weights, FP32 (as published) | 3.13 GB (3,132,668,808 bytes, `model.safetensors`) | file size |
| Weights, FP16 / BF16 | about 1.57 GB | calculated, 2 bytes per parameter |
| Peak RAM, CPU inference in FP32 | 3.9 GB | measured, process peak |
| CPU, 1 pass, one sentence at a time | 0.94 s per sentence | measured |
| CPU, 1 pass, batch of 20 sentences | 5.95 s per batch (0.30 s per sentence) | measured |
| CPU, 3 passes, one sentence at a time | 2.37 s per sentence | measured |
| CPU, 3 passes, batch of 20 sentences | 17.5 s per batch (0.87 s per sentence) | measured |

Measured on 20 learner-English sentences, Intel Core i5-13500 (14 PyTorch threads), PyTorch 2.15 CPU, Transformers 5.27, float32, `num_beams=4`. Batching cuts CPU time per sentence about 3 times. On this CPU, bfloat16 gave the same outputs on all 20 sentences but was slower in batches, so use float32 on CPU; half precision is for GPUs. A GPU is not required. SHA-256 of `model.safetensors`: `401a740ff9be5dde1aa4fa0b50a81b07ad78c5526b92d1b28d254123e87e157a`.

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-results-dark.svg">
    <img alt="CoNLL-2014 F0.5: this model 0.506, Unbabel gec-t5_small 0.540, vennify 0.495, CoEdIT-large 0.480. JFLEG GLEU: this model 0.595, Unbabel 0.591, vennify 0.660 (trained on JFLEG), CoEdIT-large 0.587." src="assets/chart-results-light.svg" width="100%">
  </picture>
</p>

| Model | License | Commercial use | Parameters | CoNLL-2014 test, ERRANT F0.5 | JFLEG test, GLEU |
|---|---|---|---|---|---|
| **This model** (3 passes) | MIT | yes | 783M | **0.506** | **0.595** |
| **This model** (1 pass) | MIT | yes | 783M | 0.513 | 0.583 |
| [vennify/t5-base-grammar-correction](https://huggingface.co/vennify/t5-base-grammar-correction) | CC BY-NC-SA 4.0 | no | 223M | 0.495 | 0.660\* |
| [grammarly/coedit-large](https://huggingface.co/grammarly/coedit-large) | CC BY-NC 4.0 | no | 783M | 0.480 | 0.587 |
| [Unbabel/gec-t5_small](https://huggingface.co/Unbabel/gec-t5_small) | Apache-2.0 | yes | 61M | 0.540 | 0.591 |

\* vennify was trained on JFLEG, so its JFLEG score is not a held-out result.

- **CoNLL-2014:** all 1,312 sentences of the official test set, scored with ERRANT against the combined reference of both annotators.
- **JFLEG:** all 748 sentences of the jhu-clsp/jfleg test split, GLEU computed by the official JFLEG scorer.
- **Same conditions for every model:** each model was run by the same script with its own documented prefix and 4-beam search. The scores of the other models were computed by us with the same scoring code, not copied from their papers, which use other scorers; numbers in the papers are not directly comparable.
- **Training data never included the test sets:** CoNLL-2014 and JFLEG were used only for scoring.
- All numbers on this page are in [`results.json`](results.json).

### Edit safety: changes to text that was already correct

A model that "fixes" correct text costs reviewer time. We measured this on the 136 CoNLL-2014 test sentences that both human annotators left unchanged, and checked whether numbers survive on the 15 test sentences that contain numbers. Each model was run with its documented prefix, 1 pass, 4 beams; the script is [`edit_safety.py`](edit_safety.py).

| Model | Changed an already-correct sentence | Numbers kept |
|---|---|---|
| **This model** (1 pass; 3 passes give the same) | 22 of 136 (16%) | 14 of 15 |
| vennify/t5-base-grammar-correction | 11 of 136 (8%) | 13 of 15 |
| grammarly/coedit-large | 26 of 136 (19%) | 15 of 15 |
| Unbabel/gec-t5_small | 8 of 136 (6%) | 13 of 15 |

Most of this model's edits on these sentences are style choices rather than errors: a serial comma ("police stations, and so on"), a comma before "and" between clauses, or a period added after a heading. A few change wording (for example, dropping "definitely"). If your text contains headings or must keep its exact wording, keep them out of the model or review the diff; [`examples/compare.py --out`](examples/compare.py) writes a CSV of every change.

## Reproduce in one command

```
git clone https://github.com/arsentev-ai/t5-alternative-grammar-correction
cd t5-alternative-grammar-correction
bash reproduce.sh
```

[`reproduce.sh`](reproduce.sh) creates a virtual environment with the pinned versions from [`requirements-eval.txt`](requirements-eval.txt) (Python 3.12, PyTorch 2.15, Transformers 5.27.1, ERRANT 3.0.2, spaCy 3.8), downloads the official JFLEG scorer and the CoNLL-2014 test data, and scores the model after each of the 3 passes, so one run gives both the 1-pass and the 3-pass numbers. A CUDA GPU is used automatically if present; on CPU alone the run took about 1 hour for JFLEG and 2 hours for CoNLL-2014 (7 threads). Expected output, from a fresh run of this script on the published weights:

```
arsentev-ai/t5-alternative-grammar-correction  passes=1  JFLEG test GLEU = 0.583  (n=748)
arsentev-ai/t5-alternative-grammar-correction  passes=2  JFLEG test GLEU = 0.594  (n=748)
arsentev-ai/t5-alternative-grammar-correction  passes=3  JFLEG test GLEU = 0.595  (n=748)
arsentev-ai/t5-alternative-grammar-correction  passes=1  CoNLL-2014 test, ERRANT:
=========== Span-Based Correction ============
TP	FP	FN	Prec	Rec	F0.5
1192	1037	1512	0.5348	0.4408	0.5129
==============================================
arsentev-ai/t5-alternative-grammar-correction  passes=2  CoNLL-2014 test, ERRANT:
=========== Span-Based Correction ============
TP	FP	FN	Prec	Rec	F0.5
1213	1098	1509	0.5249	0.4456	0.5069
==============================================
arsentev-ai/t5-alternative-grammar-correction  passes=3  CoNLL-2014 test, ERRANT:
=========== Span-Based Correction ============
TP	FP	FN	Prec	Rec	F0.5
1215	1106	1507	0.5235	0.4464	0.506
==============================================
```

Other settings: `PASSES=1 bash reproduce.sh`, or another model: `MODEL=vennify/t5-base-grammar-correction PASSES=1 bash reproduce.sh` (also `grammarly/coedit-large`, `Unbabel/gec-t5_small`; each gets its own prefix).

## Test on your own data

[`examples/compare.py`](examples/compare.py) runs this model and vennify side by side on your text and shows what each one changed:

```
python examples/compare.py --text "She don't like going to school on mondays."
python examples/compare.py --file my_sentences.txt                 # one sentence per line
python examples/compare.py --file tickets.csv --column body --split --out diff.csv
```

Example: a CSV with two rows, `--column body --split`:

```
[1] source      : She don't like going to school on mondays.
    this model  : She doesn't like going to school on Mondays.
    vennify     : She doesn't like going to school on Mondays.

[2] source      : Their going to there house after the meeting finish.
    this model  : They are going to their house after the meeting finishes.
    vennify     : Their going to their house after the meeting finishes.

[3] source      : The report was sent on 12 March to 3 clients.
    this model  : The report was sent on 12 March to 3 clients.  (no change)
    vennify     : The report was sent on 12 March to 3 clients.  (no change)

3 sentences. Changed by this model: 2, by vennify: 2
```

`--split` splits paragraphs into sentences, `--out` writes a CSV (source, this model, vennify, changed flags) for review, `--no-baseline` skips vennify, `--passes 3` uses three passes.

## Data and licenses

| Component | Source | License | Used for |
|---|---|---|---|
| Base model | [google/flan-t5-large](https://huggingface.co/google/flan-t5-large) | Apache-2.0 | starting weights |
| Synthetic error pairs | sentence edits derived from [C4_200M](https://github.com/google-research-datasets/C4_200M-synthetic-dataset-for-grammatical-error-correction) | edits CC BY 4.0, underlying C4 text ODC-By | training |
| Corrected learner-style sentences | written from scratch by a larger language model (teacher); no third-party text | generated for this model | training |
| Held-out exam split | 5% of the training pairs, never trained on | as above | choosing the best training round |
| CoNLL-2014 test, JFLEG test | public benchmarks | their own terms | evaluation only, never training |
| This model | weights, code, model card | **MIT** | you |

The weights are released under MIT; the Apache-2.0 notice of the base model is kept in [`NOTICE`](NOTICE). **The training recipe is not published:** training code, hyperparameters and the teacher prompts are not part of this release. Evaluation is fully published and reproducible.

## How it was trained and evaluated

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-process-dark.svg">
    <img alt="Process: 1 a teacher model writes corrections, 2 the student trains in rounds, 3 a held-out exam after each round picks the best round, stopping after two rounds without gain, 4 final test on CoNLL-2014 and JFLEG." src="assets/chart-process-light.svg" width="100%">
  </picture>
</p>

- **Distillation from a teacher.** A larger language model wrote corrected versions of learner-style English sentences; synthetic grammatical-error pairs from C4_200M were added. The student is google/flan-t5-large.
- **Rounds with an exam.** Training ran in rounds. After each round the model was scored on a held-out split it never trained on.
- **Best round wins.** The round with the best exam score was kept; training stopped after two rounds without improvement. The number of passes was chosen on JFLEG validation before any test score was computed.
- **Final test on public sets.** CoNLL-2014 and JFLEG were used only for scoring.

## Files

- [`examples/quickstart.py`](examples/quickstart.py): correct a batch of sentences.
- [`examples/compare.py`](examples/compare.py): your text, this model next to vennify.
- [`reproduce.sh`](reproduce.sh), [`evaluate.py`](evaluate.py), [`requirements-eval.txt`](requirements-eval.txt): reproduce the CoNLL-2014 and JFLEG scores for this model and the three others.
- [`edit_safety.py`](edit_safety.py): edit-safety check on already-correct sentences.
- [`results.json`](results.json): all numbers from this page.
- [`CHANGELOG.md`](CHANGELOG.md), [`CITATION.cff`](CITATION.cff).

## Contributing and reporting issues

Found a wrong correction or a bug? [Open an issue](https://github.com/arsentev-ai/t5-alternative-grammar-correction/issues/new/choose): there are templates for **wrong correction** (input, output, expected output) and **bug report**. Wrong-correction reports are collected for the next version. Pull requests for the evaluation and example scripts are welcome. Changes between versions are listed in [`CHANGELOG.md`](CHANGELOG.md).

## Limitations

- **English only**, one sentence at a time, up to 128 tokens; context across sentences is not used.
- **Unbabel/gec-t5_small scores higher on CoNLL-2014** (0.540) with 13 times fewer parameters; it uses a different prefix and is not a drop-in replacement for vennify.
- **Same size as CoEdIT-large** (783M) and larger than vennify (223M), so it needs more memory and time per sentence than vennify; 3 passes take about three times as long as one.
- **JFLEG test was looked at twice** during development (after the third training round and after the final fine-tuning), so its score is not a fully clean first look. CoNLL-2014 was scored once during development. The 1-pass JFLEG score and the reproduction run on this page were computed after release, on the unchanged weights.
- **It edits more than vennify on text that is already correct** (16% vs 8% of such sentences in our check), mostly punctuation style; see [Edit safety](#edit-safety-changes-to-text-that-was-already-correct). Like any correction model, it can occasionally change meaning or miss errors. Review corrections where accuracy matters.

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
