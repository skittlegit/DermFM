#!/usr/bin/env bash
# The final model `dermfm` (DECISIONS.md, sections 5, 10, 12 and 17): train its three seeds, average
# them on the validation sets, score every test-only set once per seed and for the average (the
# ledger records each look), and write its metrics. Detached, it survives closing the terminal:
#   PY=.venv/Scripts/python bash scripts/train_base.sh
# Safe to re-run: finished seeds are skipped, a stopped seed resumes from its last.pt, and the test
# scoring runs only while the average has no test predictions yet.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
EXP=dermfm
RUN=runs/$EXP
LOGS=$RUN/logs
VAL="val milk10k_val midas_val ddi_val derm1m_val"
EXT="ext_hiba ext_mednode ext_mcrsl ext_derm7pt ext_asan ext_isic2019"
FINAL="ddi_hold dermacon_test dermacon_other midas_test milk10k_test derm1m_test $EXT"
mkdir -p "$LOGS"
for s in 0 1 2; do
  if [ -f "$RUN/s$s/summary.json" ]; then echo "[$(date +%H:%M)] $EXP seed $s already done"; continue; fi
  echo "[$(date +%H:%M)] train $EXP seed $s"
  $PY -m skincancer.train --config configs/$EXP.yaml --seed "$s" > "$LOGS/s$s.log" 2>&1     || { echo "  FAILED: see $LOGS/s$s.log"; exit 1; }
  echo "[$(date +%H:%M)] $EXP seed $s done: $(tail -n 1 "$LOGS/s$s.log")"
done
$PY -m skincancer.derive ensemble --exp $EXP --splits test ak_side $VAL > "$LOGS/derive.log" 2>&1   || { echo "  ensemble FAILED: see $LOGS/derive.log"; exit 1; }
if [ ! -f "$RUN/avg/preds/midas_test.csv" ]; then
  for s in 0 1 2; do
    $PY -m skincancer.predict --run $RUN/s$s --splits $FINAL --final >> "$LOGS/final.log" 2>&1       || { echo "  predict s$s FAILED: see $LOGS/final.log"; exit 1; }
  done
  $PY -m skincancer.derive ensemble --exp $EXP --splits $FINAL --final >> "$LOGS/final.log" 2>&1     || { echo "  test ensemble FAILED: see $LOGS/final.log"; exit 1; }
fi
$PY -m skincancer.evaluate --exp $EXP > "$LOGS/evaluate.log" 2>&1 || { echo "  evaluate FAILED"; exit 1; }
echo "[$(date +%H:%M)] $EXP trained and scored on every test set (results/$EXP/metrics.csv)"
