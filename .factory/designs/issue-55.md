# Issue #55: memory worker and v3 lanes after a restore

## Decisions
- The harness works around the Vellum bug (the worker keeps the moved-aside databases open)
  instead of waiting for a Vellum fix. It does this through public CLI commands:
  `assistant memory worker stop` (failure ignored, since the worker may already be down), then
  `start` once `status` reports the old process gone (`stop` only sends SIGTERM, and `start`
  while it lives is a no-op). This lives inside `VellumInstance.restore`, so every restore gets it: the clean bundle
  and cached snapshots alike.
- `assistant memory v3 rebuild-index` runs after the overlay in stage B. The daemon caches its v3
  lanes, so the questions must not be answered from lanes built before the restore or the
  overlay. A failure is ignored, because instances without memory v3 have nothing to rebuild.
- Qdrant isolation across personas is unchanged and still documented ("One persona per
  instance").
