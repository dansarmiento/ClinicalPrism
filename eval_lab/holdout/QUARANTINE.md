# Holdout Quarantine Policy

`eval_lab/holdout/` is **STRICTLY QUARANTINED** from:
- Search, grep, and workspace indexing (`.ignore`, `.rgignore`).
- Agent prompt context, few-shot exemplars, and terminology tuning.
- Cross-imports from `eval_lab/dev/`, `engine/`, `data_platform/`, or `desktop_ui/`.

Benchmark JSON/YAML definitions added in Milestone M6 remain version-controlled in Git
(not `.gitignore`d) to ensure reproducible, auditable evaluation runs.
