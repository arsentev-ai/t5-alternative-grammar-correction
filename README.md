<p align="center">
  <img alt="T5 Grammar Correction by Evgenii Arsentev: MIT-licensed drop-in replacement for vennify/t5-base-grammar-correction" src="assets/banner.png" width="100%">
</p>

# T5 Grammar Correction: MIT-licensed drop-in replacement for vennify/t5-base-grammar-correction and CoEdIT

<p align="center">
  <a href="https://huggingface.co/arsentev-ai/t5-alternative-grammar-correction"><img alt="Hugging Face model" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-t5--alternative--grammar--correction-ffcc4d"></a>
  <a href="https://github.com/arsentev-ai/t5-alternative-grammar-correction"><img alt="GitHub code and evaluation" src="https://img.shields.io/badge/GitHub-code%20%26%20evaluation-24292f?logo=github"></a>
  <a href="https://doi.org/10.5281/zenodo.25154444"><img alt="DOI 10.5281/zenodo.25154444" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25154444-2a78d6"></a>
  <a href="CHANGELOG.md"><img alt="Version 1.0.2" src="https://img.shields.io/badge/version-1.0.2-59636e"></a>
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2a78d6">
  <img alt="Commercial use allowed" src="https://img.shields.io/badge/commercial%20use-allowed-1baf7a">
  <img alt="Weights: safetensors" src="https://img.shields.io/badge/weights-safetensors-59636e">
  <img alt="CoNLL-2014 F0.5 0.513 (1 pass)" src="https://img.shields.io/badge/CoNLL--2014%20F0.5-0.513%20(1%20pass)-59636e">
  <img alt="783M parameters" src="https://img.shields.io/badge/parameters-783M-59636e">
  <a href="#reproduce-in-one-command"><img alt="Reproducible evaluation" src="https://img.shields.io/badge/eval-reproducible%20in%20one%20command-1baf7a"></a>
  <img alt="transformers 5.27.1, torch 2.15.0" src="https://img.shields.io/badge/tested%20with-transformers%205.27.1%20%7C%20torch%202.15.0-59636e">
</p>

## TL;DR

- **What:** English grammatical error correction, one sentence in, corrected sentence out. Flan-T5-large fine-tune, **783M parameters**.
- **License:** **MIT**, commercial use allowed. The models it replaces, vennify/t5-base-grammar-correction (CC BY-NC-SA 4.0) and grammarly/coedit-large (CC BY-NC 4.0), are non-commercial.
- **Drop-in for vennify:** same `grammar: ` prefix, same Transformers / Happy Transformer code. Change the model name, nothing else.
- **Accuracy:** **0.513 ERRANT F0.5 on CoNLL-2014** with the default single pass, vs 0.495 for vennify and 0.480 for CoEdIT-large, all scored by the same script. Reproducible with [one command](#reproduce-in-one-command).
- **Footprint:** weights 3.13 GB in FP32 (as published), about 1.57 GB in FP16 / BF16; 3.9 GB peak RAM on CPU; 0.30 s per sentence on a desktop CPU in batches of 20. No GPU needed.

**Default: 1 pass** (one `generate` call, like vennify). **Fluency mode: 3 passes** (output fed back in twice): fuller, more native-sounding rewrites, highest JFLEG score (0.595), about 3x the time.

| Before | After |
|---|---|
| This sentences has has bads grammar. | This sentence has bad grammar. |
| If I would have known, I would of come earlier. | If I had known, I would have come earlier. |
| Their going to there house after the meeting finish. | They are going to their house after the meeting finishes. |
| The informations you sent me was very usefull. | The information you sent me was very useful. |
| She don't like going to school on mondays. | She doesn't like going to school on Mondays. |
| We has reviewed the contract and their are two points we would like to discuss. | We have reviewed the contract, and there are two points we would like to discuss. |
| The service restart automatically when the config file change. | The service restarts automatically when the config file changes. |

## Quick start

```
pip install torch==2.15.0 transformers==5.27.1 sentencepiece==0.2.3    # tested versions, full pin list in requirements.txt
```

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

name = "arsentev-ai/t5-alternative-grammar-correction"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name)

def correct(text, passes=1):
    # Prefix "grammar: " before each input. passes=1 is the default; passes=3 is fluency mode (~3x time).
    for _ in range(passes):
        inputs = tokenizer("grammar: " + text, return_tensors="pt", truncation=True, max_length=128)
        output = model.generate(**inputs, num_beams=4, max_length=128)
        text = tokenizer.decode(output[0], skip_special_tokens=True)
    return text

print(correct("This sentences has has bads grammar."))  # This sentence has bad grammar.
```

**Pin the exact weights** for production, so an update on the Hub never changes your outputs silently:

```python
REV = "7a64af874fe362b886ca242a6f0390421704d73d"  # Hugging Face commit with the 1.0.x weights
tokenizer = AutoTokenizer.from_pretrained(name, revision=REV)
model = AutoModelForSeq2SeqLM.from_pretrained(name, revision=REV)
```

The weights have not changed since 1.0.0 (SHA-256 of `model.safetensors`: `401a740ff9be5dde1aa4fa0b50a81b07ad78c5526b92d1b28d254123e87e157a`); every Hub commit since then changed only the model card.

Code written for vennify with [Happy Transformer](https://github.com/EricFillion/happy-transformer) works after changing the model name:

```python
from happytransformer import HappyTextToText, TTSettings

happy_tt = HappyTextToText("T5", "arsentev-ai/t5-alternative-grammar-correction")
args = TTSettings(num_beams=4, min_length=1, max_length=128)
result = happy_tt.generate_text("grammar: This sentences has has bads grammar.", args=args)
print(result.text)
```

### Long texts: emails, documents, tickets

The model corrects one sentence at a time (up to 128 tokens). [`examples/correct_long_text.py`](examples/correct_long_text.py) splits a text into paragraphs and sentences, corrects all sentences in length-sorted batches and joins them back with the original paragraph breaks. Sentences over 128 tokens are left unchanged instead of being cut, so no text is lost.

```
python examples/correct_long_text.py                                  # built-in demo text
python examples/correct_long_text.py --file letter.txt --out fixed.txt
python examples/correct_long_text.py --file letter.txt --passes 3     # fluency mode
```

Output of the built-in demo (a business email and a technical note, 1 pass):

```
Hi Mark, thank you for your quick reply. We have reviewed the contract, and there are two points we would
like to discuss. The delivery date in section 4 is not realistic for us, because our supplier needs at
least six weeks.

Could we move the call to Thursday? I will send you the updated draft tomorrow morning, after our lawyer
checks it.

The service restarts automatically when the config file changes. If the API returns a 500 error, the
client retry three times, and then it logs the error to the file.

3 paragraphs, 7 sentences, 7 changed, 0 left unchanged (over 128 tokens)
```

Note the miss in the last sentence: "the client retry" was not corrected to "retries". Review corrections where accuracy matters.

## Which model should I pick

All numbers below were computed by us with the same script for every model ([Results](#results)).

| | **This model** | [Unbabel/gec-t5_small](https://huggingface.co/Unbabel/gec-t5_small) | [vennify/t5-base-grammar-correction](https://huggingface.co/vennify/t5-base-grammar-correction) | [grammarly/coedit-large](https://huggingface.co/grammarly/coedit-large) | General-purpose LLM |
|---|---|---|---|---|---|
| License | **MIT** | Apache-2.0 | CC BY-NC-SA 4.0 (no commercial use) | CC BY-NC 4.0 (no commercial use) | varies |
| Parameters | 783M | **61M** | 223M | 783M | billions, or an external API |
| CoNLL-2014 F0.5 | 0.513 (1 pass) | **0.540** | 0.495 | 0.480 | not measured here |
| JFLEG GLEU | **0.595** (3 passes), 0.583 (1 pass) | 0.591 | 0.660\* | 0.587 | not measured here |
| Prefix | `grammar: ` | `gec: ` | `grammar: ` | instruction text | prompt |
| Drop-in for vennify code | **yes** | no (other prefix) | n/a | no | no |
| Runs offline on CPU | yes | yes | yes | yes | usually not |

\* vennify was trained on JFLEG, so its JFLEG score is not a held-out result.

- **Pick this model** to replace vennify or CoEdIT in a commercial product without changing code, or when you want fluent rewrites (3 passes) from a self-hosted MIT model.
- **Pick Unbabel/gec-t5_small** when memory is the main constraint: it is 13 times smaller and scores higher on CoNLL-2014, but needs its own `gec: ` prefix.
- **Pick an LLM** when you want style, tone or whole-document rewriting rather than grammar correction, and can pay for the compute or the API.

### One pass or three

| Setting | CoNLL-2014 F0.5 | JFLEG test GLEU | CPU time per sentence, batch of 20 |
|---|---|---|---|
| **1 pass (default)** | **0.513** | 0.583 | 0.30 s |
| 3 passes (fluency mode) | 0.506 | **0.595** | 0.87 s |

1 pass is about three times faster, scores higher on CoNLL-2014 (minimal, precise corrections) and matches how vennify is called. 3 passes give fuller rewrites and score higher on JFLEG, which rewards native-sounding text. The 3-pass setting was fixed on JFLEG validation before any test score was computed; the 1-pass scores were computed after release on the unchanged weights.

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

Measured on 20 learner-English sentences, Intel Core i5-13500 (14 PyTorch threads), PyTorch 2.15 CPU, Transformers 5.27, float32, `num_beams=4`. Batching cuts CPU time per sentence about 3 times. On this CPU, bfloat16 gave the same outputs on all 20 sentences but was slower in batches, so use float32 on CPU; half precision is for GPUs. GPU speed was not measured.

## Edit safety

How often a model touches text it should leave alone, measured with [`edit_safety.py`](edit_safety.py) on the CoNLL-2014 test set: the 136 sentences both annotators left unchanged, and the 15 sentences that contain numbers.

| Model | Correct sentences changed (lower is better) | Sentences with a number lost or altered (lower is better) |
|---|---|---|
| **This model, 1 pass** | 22 of 136 (16.2%) | **1 of 15** (6.7%) |
| **This model, 3 passes** | 22 of 136 (16.2%) | **1 of 15** (6.7%) |
| vennify/t5-base-grammar-correction | 11 of 136 (8.1%) | 2 of 15 (13.3%) |
| Unbabel/gec-t5_small | **8 of 136** (5.9%) | 2 of 15 (13.3%) |
| grammarly/coedit-large | 26 of 136 (19.1%) | **0 of 15** (0%) |

This model keeps numbers more reliably than vennify and Unbabel, and changes fewer correct sentences than CoEdIT-large; it touches more correct sentences than vennify and Unbabel, mostly style (commas, final periods). The samples are small, so treat these as indicative. Where accuracy matters (legal, medical, financial text), show corrections as suggestions rather than applying them automatically.

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-results-dark.svg">
    <img alt="CoNLL-2014 F0.5: this model 0.506 (3 passes), Unbabel gec-t5_small 0.540, vennify 0.495, CoEdIT-large 0.480. JFLEG GLEU: this model 0.595, Unbabel 0.591, vennify 0.660 (trained on JFLEG), CoEdIT-large 0.587." src="assets/chart-results-light.svg" width="100%">
  </picture>
</p>

| Model | License | Commercial use | Parameters | CoNLL-2014 test, ERRANT F0.5 | JFLEG test, GLEU |
|---|---|---|---|---|---|
| **This model, 1 pass (default)** | MIT | yes | 783M | **0.513** | 0.583 |
| **This model, 3 passes (fluency mode)** | MIT | yes | 783M | 0.506 | **0.595** |
| [vennify/t5-base-grammar-correction](https://huggingface.co/vennify/t5-base-grammar-correction) | CC BY-NC-SA 4.0 | no | 223M | 0.495 | 0.660\* |
| [grammarly/coedit-large](https://huggingface.co/grammarly/coedit-large) | CC BY-NC 4.0 | no | 783M | 0.480 | 0.587 |
| [Unbabel/gec-t5_small](https://huggingface.co/Unbabel/gec-t5_small) | Apache-2.0 | yes | 61M | 0.540 | 0.591 |

\* vennify was trained on JFLEG, so its JFLEG score is not a held-out result. The chart shows the 3-pass setting.

- **CoNLL-2014:** all 1,312 sentences of the official test set, ERRANT against the combined reference of both annotators. This is the main comparison: none of the compared models was trained on it.
- **JFLEG:** all 748 sentences of the jhu-clsp/jfleg test split, official JFLEG GLEU scorer.
- **Same conditions for every model:** same script, each model with its own documented prefix, 4-beam search. Other models were scored by us, not copied from their papers (which use other scorers).
- **Test sets were never used for training.**
- All numbers are in [`results.json`](results.json).

## Reproduce in one command

```
git clone https://github.com/arsentev-ai/t5-alternative-grammar-correction
cd t5-alternative-grammar-correction
bash reproduce.sh
```

[`reproduce.sh`](reproduce.sh) creates a virtual environment with the pinned versions from [`requirements-eval.txt`](requirements-eval.txt) (Python 3.12, PyTorch 2.15, Transformers 5.27.1, ERRANT 3.0.2, spaCy 3.8), downloads the official JFLEG scorer and the CoNLL-2014 test data, and scores the model after each of 3 passes, so one run gives both the 1-pass and the 3-pass numbers. A CUDA GPU is used automatically if present; on CPU alone the run took about 1 hour for JFLEG and 2 hours for CoNLL-2014 (7 threads). Expected output, from a fresh run on the published weights:

```
arsentev-ai/t5-alternative-grammar-correction  passes=1  JFLEG test GLEU = 0.583  (n=748)
arsentev-ai/t5-alternative-grammar-correction  passes=2  JFLEG test GLEU = 0.594  (n=748)
arsentev-ai/t5-alternative-grammar-correction  passes=3  JFLEG test GLEU = 0.595  (n=748)
arsentev-ai/t5-alternative-grammar-correction  passes=1  CoNLL-2014 test, ERRANT:
TP	FP	FN	Prec	Rec	F0.5
1192	1037	1512	0.5348	0.4408	0.5129
arsentev-ai/t5-alternative-grammar-correction  passes=2  CoNLL-2014 test, ERRANT:
TP	FP	FN	Prec	Rec	F0.5
1213	1098	1509	0.5249	0.4456	0.5069
arsentev-ai/t5-alternative-grammar-correction  passes=3  CoNLL-2014 test, ERRANT:
TP	FP	FN	Prec	Rec	F0.5
1215	1106	1507	0.5235	0.4464	0.506
```

(ERRANT's `====` banner lines are omitted here.) Other settings: `PASSES=1 bash reproduce.sh`, or another model: `MODEL=vennify/t5-base-grammar-correction PASSES=1 bash reproduce.sh` (also `grammarly/coedit-large`, `Unbabel/gec-t5_small`; each gets its own prefix). Maximum length: 128 tokens in the examples and for JFLEG; 192 tokens for CoNLL-2014 and `edit_safety.py`, because some CoNLL-2014 sentences are longer.

## Test on your own data

[`examples/compare.py`](examples/compare.py) runs this model and vennify side by side on your text and shows what each one changed:

```
python examples/compare.py --text "She don't like going to school on mondays."
python examples/compare.py --file my_sentences.txt                 # one sentence per line
python examples/compare.py --file tickets.csv --column body --split --out diff.csv
```

```
[2] source      : Their going to there house after the meeting finish.
    this model  : They are going to their house after the meeting finishes.
    vennify     : Their going to their house after the meeting finishes.
```

`--split` splits paragraphs into sentences, `--out` writes a CSV (source, this model, vennify, changed flags), `--no-baseline` skips vennify, `--passes 3` uses fluency mode.

## Data and licenses

| Component | Source | License | Used for |
|---|---|---|---|
| Base model | [google/flan-t5-large](https://huggingface.co/google/flan-t5-large) | Apache-2.0 | starting weights |
| Synthetic error pairs | sentence edits derived from [C4_200M](https://github.com/google-research-datasets/C4_200M-synthetic-dataset-for-grammatical-error-correction) | edits CC BY 4.0, underlying C4 text ODC-By | training |
| Corrected learner-style sentences | written from scratch by a larger language model (teacher); no third-party text | generated for this model | training |
| Held-out exam split | 5% of the training pairs, never trained on | as above | choosing the best training round |
| CoNLL-2014 test, JFLEG test | public benchmarks | their own terms | evaluation only, never training |
| This model | weights, code, model card | **MIT** | you |

The weights are released under MIT; the Apache-2.0 notice of the base model is kept in [`NOTICE`](NOTICE).

**What is not published:** the training code, hyperparameters, the teacher prompts, the generated training set and the name of the teacher model are not part of this release. Training is therefore not reproducible from this repository; evaluation is fully published and reproducible.

**How it was trained:** a larger language model (the teacher) wrote corrected versions of learner-style English sentences; synthetic error pairs from C4_200M were added; google/flan-t5-large was fine-tuned on them in rounds. After each round the model was scored on the held-out exam split; the best round was kept and training stopped after two rounds without improvement. CoNLL-2014 and JFLEG were used only for scoring.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-process-dark.svg">
    <img alt="Process: 1 a teacher model writes corrections, 2 the student trains in rounds, 3 a held-out exam after each round picks the best round, stopping after two rounds without gain, 4 final test on CoNLL-2014 and JFLEG." src="assets/chart-process-light.svg" width="100%">
  </picture>
</p>

## Files

- [`examples/quickstart.py`](examples/quickstart.py): correct a batch of sentences.
- [`examples/correct_long_text.py`](examples/correct_long_text.py): correct a whole text (split, batch, rejoin).
- [`examples/compare.py`](examples/compare.py): your text, this model next to vennify.
- [`reproduce.sh`](reproduce.sh), [`evaluate.py`](evaluate.py), [`requirements-eval.txt`](requirements-eval.txt): reproduce the CoNLL-2014 and JFLEG scores for this model and the three others.
- [`edit_safety.py`](edit_safety.py): changes to already-correct sentences and to numbers.
- [`results.json`](results.json): all numbers from this page.
- [`requirements.txt`](requirements.txt): pinned inference dependencies.
- [`CHANGELOG.md`](CHANGELOG.md), [`CITATION.cff`](CITATION.cff), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md).

## Support and contributing

- **Wrong correction?** [Open a wrong-correction issue](https://github.com/arsentev-ai/t5-alternative-grammar-correction/issues/new?template=wrong_correction.yml) (input, output, expected). These are collected for the next model version.
- **Bug?** [Bug report](https://github.com/arsentev-ai/t5-alternative-grammar-correction/issues/new?template=bug_report.yml).
- **Vulnerability?** Report privately, see [`SECURITY.md`](SECURITY.md).
- Pull requests for evaluation, examples and docs are welcome, see [`CONTRIBUTING.md`](CONTRIBUTING.md). Versions follow SemVer; every release is tagged and listed in [`CHANGELOG.md`](CHANGELOG.md).

## Independent results - send yours

No independent reproductions have been reported yet. If you run [`reproduce.sh`](#reproduce-in-one-command), [`edit_safety.py`](edit_safety.py) or the model on your own data, please share the numbers, matching or not, with the [independent reproduction / eval report](https://github.com/arsentev-ai/t5-alternative-grammar-correction/issues/new?template=reproduction.yml) template. Confirmed reports will be listed here with a link.

## Limitations

- English only; one sentence at a time, up to 128 tokens; no context across sentences.
- Unbabel/gec-t5_small scores higher on CoNLL-2014 (0.540) with 13 times fewer parameters (different prefix, not a drop-in for vennify).
- 3.5 times the parameters of vennify (783M vs 223M): more memory and time per sentence; fluency mode (3 passes) takes about 3x longer than 1 pass.
- JFLEG test was looked at twice during development, so its score is not a fully clean first look; CoNLL-2014 (scored once during development) is the main comparison.
- Changes 16% of already-correct sentences (mostly punctuation); can occasionally change meaning or miss errors. Training is not reproducible from this repository.

## License

MIT, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The base model [google/flan-t5-large](https://huggingface.co/google/flan-t5-large) is Apache-2.0. This model is independent and is not affiliated with or endorsed by the authors of vennify, CoEdIT or Unbabel gec-t5.

## Citation

```bibtex
@software{arsentev_2026_t5_alternative_grammar_correction,
  author  = {Arsentev, Evgenii},
  title   = {T5 Grammar Correction: an open MIT-licensed alternative to vennify/t5-base-grammar-correction},
  year    = {2026},
  version = {1.0.2},
  doi     = {10.5281/zenodo.25154444},
  url     = {https://huggingface.co/arsentev-ai/t5-alternative-grammar-correction}
}
```

## Author

Evgenii Arsentev ([ORCID 0000-0002-9120-7298](https://orcid.org/0000-0002-9120-7298)), researcher and developer of open-source AI tools. More models: [huggingface.co/arsentev-ai](https://huggingface.co/arsentev-ai) · code: [github.com/arsentev-ai](https://github.com/arsentev-ai) · [arsentev.ai](https://arsentev.ai)
