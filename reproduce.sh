#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mode="${1:---full}"
case "$mode" in
  --full|--check) ;;
  *) echo "Usage: bash reproduce.sh [--full|--check]" >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then echo "Supply only --full or --check." >&2; exit 2; fi

uv_bin="${UV_BIN:-uv}"
commit=b1cc294487a95f3a588add1e3524ee690c7100e5
upstream_url=https://github.com/Larsvanderlaan/rl-eval-kit.git
repro_path=submissions/irl/experiments/conference_genpqr/repro
upstream="${GENPQR_AUTHOR_REPO:-$PWD/upstream}"
venv="${GENPQR_VENV:-$PWD/.venv}"
python="$venv/bin/python"

if [[ ! -e "$upstream/.git" ]]; then
  git -c http.sslVerify=true -c core.autocrlf=false clone --no-checkout --filter=blob:none "$upstream_url" "$upstream"
  git -C "$upstream" -c http.sslVerify=true -c core.autocrlf=false checkout --detach "$commit"
fi
if [[ "$(git -C "$upstream" rev-parse HEAD)" != "$commit" ]]; then
  echo "Expected the pinned upstream commit $commit in $upstream." >&2
  exit 1
fi

if [[ ! -x "$python" ]]; then
  "$uv_bin" venv --python 3.10.14 "$venv"
fi
"$uv_bin" pip sync --python "$python" \
  --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match requirements.lock
"$python" -m py_compile run_experiment1.py summarize_results.py verify_release.py

if [[ "$mode" == --check ]]; then
  "$python" verify_release.py
  "$python" run_experiment1.py --help
  (cd "$upstream"; OMP_NUM_THREADS=1 "$python" -m pytest "$repro_path/tests/test_data_fusion.py" -q)
  exit
fi

out="${GENPQR_OUTPUT:-reproduced}"
mkdir -p "$out"
"$python" -u run_experiment1.py --output "$out/checkpoints" --jobs "${GENPQR_JOBS:-4}" \
  2>&1 | tee -a "$out/run.log"
"$python" summarize_results.py --checkpoints "$out/checkpoints" --destination "$out" \
  2>&1 | tee -a "$out/run.log"
