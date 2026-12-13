# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 1.0.x (current weights, SHA-256 `401a740f…e157a`) | yes |

## What is in scope

- The evaluation and example scripts in this repository (`evaluate.py`, `edit_safety.py`, `reproduce.sh`, `examples/`).
- The published weights: tampering, a mismatch with the SHA-256 in [`CHANGELOG.md`](CHANGELOG.md), or a file on Hugging Face that is not `safetensors`.
- Model behaviour with a security impact, for example an output that changes numbers, names or negations in a way that could mislead a reader of an automatically corrected document.

The weights are in `safetensors` format, which does not execute code when loaded. No `trust_remote_code` is needed.

## How to report

Please do **not** open a public issue for a vulnerability. Use GitHub private vulnerability reporting:
[Security → Report a vulnerability](https://github.com/arsentev-ai/t5-alternative-grammar-correction/security/advisories/new).

Include what you ran, what happened and, if possible, a minimal input. Reports are handled privately until a fix is out. Fixes are released as a new patch version and listed in [`CHANGELOG.md`](CHANGELOG.md).

Ordinary wrong corrections are not security issues: please report them with the
[wrong correction](https://github.com/arsentev-ai/t5-alternative-grammar-correction/issues/new?template=wrong_correction.yml) template.
