# Changelog

All notable changes to this project are listed here. Versions follow [Semantic Versioning](https://semver.org/).
The model weights are unchanged since 1.0.0 (SHA-256 of `model.safetensors`:
`401a740ff9be5dde1aa4fa0b50a81b07ad78c5526b92d1b28d254123e87e157a`).

## [1.0.2] - 2026-12-14

Documentation and tooling only; the weights are unchanged.

### Added
- `examples/correct_long_text.py`: correct a whole text (split into sentences, batch, rejoin with paragraph breaks); sentences over 128 tokens are left unchanged instead of truncated.
- `SECURITY.md` (private vulnerability reporting), `CONTRIBUTING.md`.
- Issue template "Independent reproduction / eval report" and an "Independent results" section in the README.
- Edit-safety numbers for vennify, Unbabel gec-t5_small and CoEdIT-large, measured with `edit_safety.py` (README and `results.json`).
- README: TL;DR, comparison table "this model vs Unbabel gec-t5_small vs vennify vs CoEdIT vs an LLM", edit-safety table, Hugging Face revision pin example, statement of what is not published (training code, data, teacher).

### Changed
- 1 pass is the default everywhere in the README and the model card (headline CoNLL-2014 F0.5 0.513); 3 passes are presented as fluency mode (about 3x the time).
- `requirements.txt` pins the exact inference versions (torch 2.15.0, transformers 5.27.1, tokenizers 0.23.3, safetensors 0.8.0, sentencepiece 0.2.3, huggingface_hub 2.7.0).

### Fixed
- `evaluate.py` docstring: JFLEG test has 748 sentences (was 747).

## [1.0.1] - 2026-12-13

### Added
- `reproduce.sh` and `requirements-eval.txt`: reproduce the CoNLL-2014 and JFLEG scores in one command with pinned package versions, with the expected output in the README.
- `examples/compare.py`: run the model on your own text or CSV and see its corrections next to vennify/t5-base-grammar-correction.
- Measured CPU speed and memory, weight sizes for FP32 and FP16.
- `edit_safety.py`: share of already-correct sentences the model changes (16%, mostly commas and final periods).
- One-pass scores and a recommendation: 1 pass by default, 3 passes for fuller rewrites.
- "Which model should I pick", "Data and licenses", "Contributing and reporting issues" sections.
- Issue templates for wrong corrections and bugs.

### Changed
- `examples/quickstart.py` and the README snippet default to 1 pass.
- `evaluate.py`: `--all-passes` prints the score after every pass; batches are sorted by length (faster on CPU).

### Fixed
- `evaluate.py`: temporary files for the JFLEG scorer are now closed before scoring (the scorer could fail with "Bad file descriptor").

## [1.0.0] - 2026-12-13

### Added
- First release: weights on Hugging Face, evaluation script, results on CoNLL-2014 and JFLEG, Zenodo DOI 10.5281/zenodo.25154444.
