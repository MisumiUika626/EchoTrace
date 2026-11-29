# Distillation contract implementation

Scope: update Nuwa quality classification and evidence routing without relaxing coverage, role, citation, fingerprint, or canonical file gates. Use the supplied QQ JSON only for local parsing and dry-run checks; do not send it to a provider without explicit confirmation.

1. Add failing tests for sparse but evidence-valid profiles, missing known-test sources, semantic contradiction, and preview/complete status. Keep previous successful manifests untouched.
2. Split Nuwa checks into blocking correctness versus advisory richness; update schema, prompts, run status, and canonical validation consistently. Only a validated contradiction or structural/evidence failure blocks formal publication. Uncertain semantic checks produce a review status.
3. Add bounded stage evidence reconciliation: track authorized, research, synthesis and Skill IDs; send directly cited known-test source messages to synthesis; classify omissions and stop after bounded repair.
4. Update manifest and UI status wording without presenting preview or review candidates as complete. Preserve existing API and CLI contracts where possible.
5. Run focused and shared regression suites plus front-end build. Parse supplied QQ JSON locally, verify identity and full dry-run without networking or writing a Skill. Report exact validation scope and remaining real-provider authorization gate.
