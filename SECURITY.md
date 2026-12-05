# Security Policy

## Scope & Zero-PHI / Non-Clinical Boundary

ClinicalPrism is a portfolio engineering and research system built exclusively over **100% synthetic patient records** generated with Synthea v3.3.0 (`seed=42`, Massachusetts, 11,804 patients).

- **Zero Real PHI/PII**: No protected health information or real patient data is included in this repository, and none is permitted in deployments or issue reports.
- **Not a Medical Device**: ClinicalPrism is not a medical device, has not been clinically validated for patient care, and must not be used for clinical diagnosis, prognosis, or treatment decisions.

---

## Defense-in-Depth Architecture Controls

ClinicalPrism enforces multiple independent security and safety layers across database access, SQL generation, statistical reporting, ablation sandboxing, and the local web UI:

1. **PostgreSQL 4-Schema Isolation & Least-Privilege Roles** ([`manifests/postgres_readonly_role.sql`](manifests/postgres_readonly_role.sql))
   - Four isolated schemas (`synthea_raw`, `vocab`, `omop_cdm`, `analytics_mart`) with `REVOKE ALL FROM PUBLIC`.
   - The production engine executes queries strictly under `clinicalprism_ro` (`NOSUPERUSER`, `NOCREATEDB`, `NOCREATEROLE`, `NOINHERIT`, `NOREPLICATION`), restricted to `USAGE` + `SELECT` on `analytics_mart` and `vocab` only (`REVOKE ALL` on `synthea_raw`, `omop_cdm`, and `public`).
   - Session guardrails enforce `default_transaction_read_only = on`, `statement_timeout = '15s'`, `lock_timeout = '5s'`, `work_mem = '32MB'`, and `search_path = analytics_mart, vocab`.
   - A separate opt-in role `clinicalprism_ablation1_ro` grants `SELECT` on `omop_cdm` solely for M6 Ablation #1 Arm A benchmarks while keeping `synthea_raw` and `public` completely locked out.

2. **4-Layer SQL Safety Gate & Bounded Retries** ([`engine/orchestrator/safety_gate.py`](engine/orchestrator/safety_gate.py))
   - **Layer 1 & 2 (Pre-Parse + `sqlglot` AST Allowlist)**: Rejects multi-statement queries, DDL/DML/utility commands (`INSERT`, `UPDATE`, `DELETE`, `COPY`, `CREATE`, `DROP`, `DO`, `CALL`, `SET`, `GRANT`, etc.), forbidden schemas (`synthea_raw`, `pg_catalog`, `information_schema`, `pg_temp`, `public`), XML/catalog/side-channel exfiltration functions (`pg_*`, `lo_*`, `dblink*`, `to_reg*`, `*_to_xml`, `query_to_xml`, `xpath`, `set_config`, `current_setting`, `has_*_privilege`, `generate_series`), and `::reg*` OID casts (`regclass`, `regproc`, `regrole`, etc.), while enforcing `NULLIF` division-by-zero guards and strict `analytics_mart`/`vocab` table allowlists.
   - **Layer 3 (`EXPLAIN (FORMAT JSON)` Cost & Scan Gate)**: Blocks unbounded `Seq Scan`s on large clinical event tables and rejects queries exceeding calibrated PostgreSQL cost ceilings pre-execution.
   - **Layer 4 (Bounded Execution & Sanity)**: Caps reflective SQL repair at a maximum of 3 attempts and enforces read-only execution receipts (`C6`).

3. **Zero `eval`/`exec` in Production & Sandboxed Ablation Isolation** ([`eval_lab/arms.py`](eval_lab/arms.py), [`eval_lab/plotly_shim.py`](eval_lab/plotly_shim.py))
   - Production modules (`engine/analytics/` and `engine/presentation/`) contain zero `eval` or `exec` calls and are verified by static AST hygiene tests (`tests/architecture/`).
   - M6 Ablation #4 Arm A (untrusted Plotly Python codegen baseline) runs strictly inside an isolated `python -I -S` subprocess with AST import/attribute allowlisting (`plotly`, `plotly.graph_objects`, `plotly.express`, `json`, `math` only).

4. **Localhost-Only UI, CSP, SRI & Path Containment** ([`desktop_ui/server.py`](desktop_ui/server.py), [`scripts/stage_plotly_js.py`](scripts/stage_plotly_js.py), [`desktop_ui/static/app.js`](desktop_ui/static/app.js))
   - The local HTTP server refuses non-loopback bind addresses (`127.0.0.1`, `localhost`, `::1` only) and enforces a 256 KiB JSON request body limit.
   - Every HTTP response sends `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`, and a strict `Content-Security-Policy` (`default-src 'self'; script-src 'self' https://cdn.plot.ly; object-src 'none'; base-uri 'self'; frame-ancestors 'none'`).
   - Plotly.js v2.35.2 is pinned by SHA-256 (`6d21266ce1bd7d9e5ab4e115989c70c20de0382fd973a8f26ab58619eba4d603`) when staged locally via `scripts/stage_plotly_js.py`, and verified with Subresource Integrity (`sha384-cCVCZkAjYNxaYKbM8lsArLznDF/SvMFr1jcZrvOpSTCa0W40ZAdLzHCEulnUa5i7`) when falling back to CDN.
   - The frontend uses zero `innerHTML` sinks, and static/artifact file serving enforces canonical `Path.resolve().is_relative_to(...)` symlink and path-traversal containment.

5. **Export & Credential Hygiene** ([`desktop_ui/exporters.py`](desktop_ui/exporters.py), [`scripts/launch.sh`](scripts/launch.sh), [`engine/orchestrator/local_llm.py`](engine/orchestrator/local_llm.py))
   - CSV and OOXML `.xlsx` exporters strip C0/illegal XML control characters, sanitize download filenames to a strict ASCII allowlist, and neutralize spreadsheet formula-injection triggers (`=`, `+`, `-`, `@`, leading `\t`/`\r`) on string cells.
   - Credentials are never persisted to config or logs (`api_key` uses `repr=False`); `scripts/launch.sh` strips `\r`/`\n` and escapes quotes/backslashes before passing bearer headers to `curl` via stdin (`--config -`).

---

## Supported Versions

| Version / Branch | Supported |
| :--- | :---: |
| `main` | ✓ |
| Prior milestone branches / tags | ✗ |

---

## Reporting a Vulnerability

Please report security vulnerabilities privately through GitHub's **Private Vulnerability Reporting** workflow:

1. Navigate to the repository's **Security → Advisories → Report a vulnerability** page on GitHub.
2. Include clear reproduction steps, affected files or commit SHA, potential impact, and any suggested remediation.
3. **Never** include real patient records, real PHI, or live credentials in a vulnerability report.
