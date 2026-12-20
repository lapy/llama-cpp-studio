# NInfer-All catalog snapshot

- Upstream repository: <https://github.com/iamwavecut/ninfer-all>
- Upstream commit: `30d5c900cb3663d665ff5e10b824300837c0aaa6`
- Upstream release at snapshot: `2026-12-19.10`
- Sources copied verbatim: `scripts/model-catalog.txt` and `configs/*.ini`
- Upstream license: Apache-2.0

The definition's `catalog.manifests.ninfer_all` points at this directory and
declares the snapshot's `source_repo`, `source_revision`, and `homepage`. The
catalog provider reads this directory only; it never mirrors upstream at
runtime, and installed manifest models report that upstream updates are not
tracked automatically.

## Refreshing the snapshot

1. Fetch the upstream repo and pick the commit to adopt.
2. Copy `scripts/model-catalog.txt` and `configs/*.ini` verbatim into this
   directory, replacing the previous files.
3. Update `source_revision` (and `homepage`/`source_repo` if the project moved)
   in `catalog.manifests.ninfer_all` inside
   `backend/engines/definitions/ninfer_all.yaml`, and the commit/release values
   in this file.
4. Run `python -m pytest backend/tests/test_ninfer_all_integration.py -q`. The
   provider parses every row and checks each referenced config file exists;
   malformed or duplicate rows fail the test.
5. Review the diff: catalog rows pin artifact size and SHA-256, so a republished
   upstream file with changed content fails download verification rather than
   being silently accepted. New model/adapter rows require no code change;
   rows whose `needs` reference missing keys become unavailable items.
