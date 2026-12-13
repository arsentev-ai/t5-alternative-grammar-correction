#!/usr/bin/env bash
# Reproduce the CoNLL-2014 and JFLEG scores of this model in one command.
#
#   bash reproduce.sh                       # this model: prints the 1-pass and 3-pass scores
#   PASSES=1 bash reproduce.sh              # one pass
#   MODEL=vennify/t5-base-grammar-correction PASSES=1 bash reproduce.sh
#
# Creates .venv, installs the pinned versions from requirements-eval.txt, downloads the
# official JFLEG scorer and the CoNLL-2014 test data, then runs evaluate.py.
# Runs on CPU or a CUDA GPU (picked automatically).
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${MODEL:-arsentev-ai/t5-alternative-grammar-correction}"
PASSES="${PASSES:-3}"

if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu || .venv/bin/pip install -q torch==2.15.0
  .venv/bin/pip install -q -r requirements-eval.txt
  .venv/bin/python -m spacy download en_core_web_sm -q
fi
[ -f gleu.py ] || curl -sSLO https://raw.githubusercontent.com/keisks/jfleg/master/eval/gleu.py
[ -d conll14st-test-data ] || curl -sSL https://www.comp.nus.edu.sg/~nlp/conll14st/conll14st-test-data.tar.gz | tar xz

PATH="$PWD/.venv/bin:$PATH"
python evaluate.py jfleg --model "$MODEL" --passes "$PASSES" --all-passes
python evaluate.py conll --model "$MODEL" --passes "$PASSES" --all-passes --m2 conll14st-test-data/noalt/official-2014.combined.m2
