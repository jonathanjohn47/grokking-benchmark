set -uo pipefail

ROOT="$(pwd)"
REPORT="$ROOT/verification_audit_$(date +%Y%m%d_%H%M%S).txt"

echo "GROKKING BENCHMARK — VERIFICATION AUDIT" | tee "$REPORT"
echo "Project: $ROOT" | tee -a "$REPORT"
echo "Date: $(date)" | tee -a "$REPORT"

section() {
  printf "\n\n========== %s ==========\n" "$1" | tee -a "$REPORT"
}

section "1. NANDA TRANSFORMER FIDELITY"

find 06_Code -type f \( -name "*.py" -o -name "*.yaml" -o -name "*.yml" \) ! -path "*/__pycache__/*" -print 2>/dev/null | tee -a "$REPORT"

grep -RniE "nanda|transformer_lens|d_model|n_layers|n_heads|d_mlp|weight_decay|learning_rate|lr:" 06_Code/configs 06_Code/src 06_Code/scripts 2>/dev/null | head -250 | tee -a "$REPORT"

section "2. PREDICTOR INTEGRATION"

find 06_Code/src/predictors 06_Code/scripts -type f -name "*.py" ! -path "*/__pycache__/*" -print 2>/dev/null | tee -a "$REPORT"

grep -RniE "load_checkpoint|load_model|model\.|checkpoint|Nanda|nanda_unified" 06_Code/src/predictors 06_Code/scripts 2>/dev/null | head -300 | tee -a "$REPORT"

section "3. SCORER AND CONTROL TESTS"

find 06_Code -type f \( -iname "*test*.py" -o -iname "*scor*.py" -o -iname "*control*.py" \) ! -path "*/__pycache__/*" -print 2>/dev/null | tee -a "$REPORT"

(
  cd 06_Code
  python -m pytest -q
) 2>&1 | tee -a "$REPORT"

section "4. SYNTHETIC VALIDATION"

grep -RniE "synthetic|positive.control|negative.control|false.positive|known.lead|known_signal" 06_Code/tests 06_Code/scripts 06_Code/src 2>/dev/null | head -300 | tee -a "$REPORT"

section "5. RRENT EXPERIMENT OUTPUT INVENTORY"

find 08_Experiments/results -type f \( -name "*.json" -o -name "*.csv" \) ! -path "*/archive/*" -print 2>/dev/null | tee -a "$REPORT"

section "6. REPOSITORY STATUS"

git status --short 2>&1 | tee -a "$REPORT"
git rev-parse HEAD 2>&1 | tee -a "$REPORT"

printf "\nAUDIT COMPLETE. Report: %s\n" "$REPORT"
