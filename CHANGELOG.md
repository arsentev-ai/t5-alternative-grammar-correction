# Changelog

All notable changes to this project are listed here. Versions follow [Semantic Versioning](https://semver.org/).
The model weights are unchanged since 1.0.0 (SHA-256 of `model.safetensors`:
`401a740ff9be5dde1aa4fa0b50a81b07ad78c5526b92d1b28d254123e87e157a`).

## [1.0.1] - 2026-12-13

### Added
- `reproduce.sh` and `requirements-eval.txt`: reproduce the CoNLL-2014 and JFLEG scores in one command with pinned package versions, with the expected output in the README.
- `examples/compare.py`: run the model on your own text or CSV and see its corrections next to vennify/t5-base-grammar-correction.
- Measured CPU speed and memory, weight sizes for FP32 and FP16.
- `edit_safety.py` and its results: edits on already-correct sentences and altered numbers, for this model and the three compared models.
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
