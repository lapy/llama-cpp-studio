"""Generic one-shot media jobs: manifests, command building, supervision and API.

Generic runner mechanics live in the owning engine's YAML ``one_shot_jobs``
declaration; task kinds, presets, bindings, parameters and progress rules live in
data-only media model catalog profiles, and flags are confirmed by CLI help
scanned from the installed binary. Nothing in this package may branch on an
engine ID.
"""
