"""Generic one-shot media jobs: manifests, command building, supervision and API.

Engine specifics live in the owning engine's YAML ``one_shot_jobs`` declaration and
in the CLI help scanned from the installed binary. Nothing in this package may
branch on an engine ID.
"""
