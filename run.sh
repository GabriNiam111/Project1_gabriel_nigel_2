#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

WIN_PYTHON="/mnt/c/Users/Gabriel Niam/AppData/Local/Programs/Python/Python313/python.exe"
if [ -x "$WIN_PYTHON" ]; then
  PYTHON_BIN="$WIN_PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "Error: Neither python3 nor python was found in PATH." >&2
  exit 1
fi

MODE="${1:-all}"

run_python_script() {
  local script_rel="$1"
  if [[ "$PYTHON_BIN" == *.exe ]] && command -v wslpath >/dev/null 2>&1 && command -v powershell.exe >/dev/null 2>&1; then
    local win_python script_win
    win_python="$(wslpath -w "$PYTHON_BIN")"
    script_win="$(wslpath -w "$SCRIPT_DIR/$script_rel")"
    powershell.exe -NoProfile -Command "& '$win_python' '$script_win'"
  elif command -v python3 >/dev/null 2>&1; then
    python3 "$script_rel"
  elif command -v python >/dev/null 2>&1; then
    python "$script_rel"
  else
    echo "Error: No working Python interpreter found." >&2
    exit 1
  fi
}

run_cleaner() {
  echo "[1/4] Running data cleaning and feature engineering..."
  run_python_script src/maindatacleaner.py
}

run_rf() {
  echo "[2/4] Running Random Forest model..."
  run_python_script src/GabrielRandomForest.py
}

run_hgb() {
  echo "[3/4] Running HistGradientBoosting model..."
  run_python_script src/GabrielHistGradientBoostingClassifier.py
}

run_logreg() {
  echo "[4/4] Running Logistic Regression model..."
  run_python_script src/GabrielLogisticRegression.py
}

case "$MODE" in
  all)
    run_cleaner
    run_rf
    run_hgb
    run_logreg
    ;;
  clean)
    run_cleaner
    ;;
  rf)
    run_rf
    ;;
  hgb)
    run_hgb
    ;;
  logreg)
    run_logreg
    ;;
  *)
    echo "Usage: $0 {all|clean|rf|hgb|logreg}" >&2
    exit 1
    ;;
esac

echo "Pipeline finished successfully (mode: $MODE)."