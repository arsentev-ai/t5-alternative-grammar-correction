# Contributing

Thank you for helping. The most useful contributions, in order:

1. **Independent results.** Ran [`reproduce.sh`](reproduce.sh), [`edit_safety.py`](edit_safety.py) or the model on your own data?
   Open an [independent reproduction / eval report](https://github.com/arsentev-ai/t5-alternative-grammar-correction/issues/new?template=reproduction.yml).
   Matching and non-matching numbers are both welcome; confirmed reports are listed in the README under "Independent results".
2. **Wrong corrections.** Use the [wrong correction](https://github.com/arsentev-ai/t5-alternative-grammar-correction/issues/new?template=wrong_correction.yml) template:
   input, model output, expected output, settings. These are collected for the next model version.
3. **Bugs** in loading, inference or the scripts: [bug report](https://github.com/arsentev-ai/t5-alternative-grammar-correction/issues/new?template=bug_report.yml).
4. **Pull requests** for the evaluation and example scripts, documentation and new integrations.

## Pull requests

- Keep changes small and focused; one topic per PR.
- If a change affects a reported number, include the command and its full output.
- Do not change the pinned versions in `requirements*.txt` without re-running what they pin.
- Run the script you changed at least once (`python examples/correct_long_text.py` is a quick end-to-end check).
- Share only text you are allowed to share publicly.

## Scope

The training code and training data are not part of this repository (see "Data and licenses" in the README),
so pull requests can cover evaluation, examples and documentation, not training.

## Versioning

[Semantic Versioning](https://semver.org/): new weights = minor or major version; documentation and tooling only = patch version.
Every release has a tag, a GitHub release and an entry in [`CHANGELOG.md`](CHANGELOG.md).

## Security

See [`SECURITY.md`](SECURITY.md). Please report vulnerabilities privately, not in public issues.
