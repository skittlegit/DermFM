#!/usr/bin/env bash
# Step 1 for an idea: train its seeds, average them, and compare with the current checkpoint
# on the validation sets only. Test-only sets are never touched here (scripts/step2.sh does that,
# once an idea has passed step 1).
#   PY=.venv/Scripts/python bash scripts/run_idea.sh b            # configs/panderm-idea-b.yaml
#   REF=panderm-c1 PY=python bash scripts/run_idea.sh b   # against a later checkpoint
#   EXP=skinnet-labels REF=none bash scripts/run_idea.sh -   # a model named by its config, not compared
# Safe to re-run: seeds with a finished summary.json are skipped.
set -uo pipefail
PY=${PY:-python}
LETTER=${1:?usage: run_idea.sh <letter>}
EXP=${EXP:-panderm-idea-$LETTER}   # configs/<EXP>.yaml
CFG=configs/$EXP.yaml
REF=${REF:-panderm}
SEEDS=${SEEDS:-"0 1 2"}
VAL=${VAL:-"val milk10k_val midas_val ddi_val derm1m_val"}   # the step 1 sets (DECISIONS.md, sections 8 and 10)
RUN=runs/$EXP   # skincancer/paths.py
LOGS=$RUN/logs
mkdir -p "$LOGS"
export PYTHONUNBUFFERED=1
PAUSE=runs/queue.pause   # while this file exists, the idea waits before training; delete it to carry on
if [ -f "$PAUSE" ]; then
  echo "[$(date +%H:%M)] paused before $EXP (delete $PAUSE to carry on)"
  while [ -f "$PAUSE" ]; do sleep 30; done
  echo "[$(date +%H:%M)] resumed: $EXP"
fi

for s in $SEEDS; do
  if [ -f "$RUN/s$s/summary.json" ]; then echo "[$(date +%H:%M)] $EXP seed $s already done"; continue; fi
  echo "[$(date +%H:%M)] train $EXP seed $s"
  $PY -m skincancer.train --config "$CFG" --seed "$s" > "$LOGS/s$s.log" 2>&1 \
    || { echo "  FAILED: see $LOGS/s$s.log"; exit 1; }
  echo "[$(date +%H:%M)] $EXP seed $s done: $(tail -n 1 "$LOGS/s$s.log")"
done
$PY -m skincancer.derive ensemble --exp "$EXP" --splits test ak_side $VAL > "$LOGS/derive.log" 2>&1
if [ "$REF" = none ]; then echo "[$(date +%H:%M)] $EXP trained and averaged (no reference)"; exit 0; fi
$PY -m skincancer.compare --a "$REF" --b "$EXP" --splits $VAL | tee "$LOGS/compare_val.log"
echo "[$(date +%H:%M)] $EXP step 1 done"
