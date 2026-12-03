#!/usr/bin/env bash
set -euo pipefail

# Opt-in installer for the ClinicalPrism local pre-push offline regression gate.
# Never modifies .git/hooks unless explicitly executed by the developer.

HOOK_PATH="$(git rev-parse --git-path hooks/pre-push)"
HOOK_DIR="$(dirname "$HOOK_PATH")"
mkdir -p "$HOOK_DIR"

if [ -e "$HOOK_PATH" ] || [ -L "$HOOK_PATH" ]; then
  BACKUP_PATH="${HOOK_PATH}.bak.$(date +%Y%m%d%H%M%S)"
  cp -P "$HOOK_PATH" "$BACKUP_PATH"
  rm -f "$HOOK_PATH"
  echo "Backed up and replaced existing pre-push hook -> $BACKUP_PATH"
fi

cat > "$HOOK_PATH" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

echo "[ClinicalPrism] Running permanent offline pre-merge regression gate..."
uv run --offline python -m eval_lab.cli regression-gate --profile offline --output .cache/eval_lab/pre_push_gate_report.json
EOF

chmod +x "$HOOK_PATH"
echo "Installed ClinicalPrism pre-push regression gate -> $HOOK_PATH"
