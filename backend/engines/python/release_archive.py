"""Generic GitHub release-archive host for definition-driven native engines.

Unlike the manifest-based Unsloth host, this host selects one archive family
from the definition's ``release_assets`` declarative policy:

``asset_pattern``
    A filename wildcard for the first (or only) archive part.
``checksum_pattern``
    The checksum manifest asset name, with ``{stem}`` substituted from the
    archive name without its archive extension or numeric part suffix.
``archive_format``
    ``tar.zst`` / ``tar.gz`` (the archive is extracted by the shared
    ``archive.extract_tar`` primitive, which also understands zstd).

The host only resolves release metadata and publishes plan outputs.  Download,
verification, joining split parts and extraction are declared by the engine's
YAML ``release`` recipe and executed by the generic recipe runner.
"""

from __future__ import annotations

import fnmatch
import os
import re
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlparse

import httpx

from backend.engines.python.native import GenericNativeInstaller


GITHUB_ACCEPT = "application/vnd.github+json"
GITHUB_TIMEOUT = 30.0
_GITHUB_API = "https://api.github.com"


def _headers() -> Dict[str, str]:
    headers = {"Accept": GITHUB_ACCEPT, "User-Agent": "llama-cpp-studio"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


async def fetch_github_release(repository: str, tag: Optional[str] = None) -> Dict[str, Any]:
    """Return one GitHub release payload (latest non-draft when ``tag`` is None)."""
    base = f"{_GITHUB_API}/repos/{repository}/releases"
    async with httpx.AsyncClient(timeout=GITHUB_TIMEOUT, follow_redirects=True) as client:
        if tag:
            candidates = [str(tag)]
            if not str(tag).startswith("v"):
                candidates.append(f"v{tag}")
            last_error: Optional[Exception] = None
            for candidate in candidates:
                response = await client.get(f"{base}/tags/{candidate}", headers=_headers())
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict) and payload.get("tag_name"):
                    return payload
                last_error = RuntimeError(f"Release {candidate!r} has no tag_name")
            raise RuntimeError(f"Release {tag!r} was not found for {repository}") from last_error
        response = await client.get(base, headers=_headers(), params={"per_page": 30})
        response.raise_for_status()
        listing = response.json() or []
    if not isinstance(listing, list):
        raise RuntimeError(f"Unexpected release listing for {repository}")
    for release in listing:
        if isinstance(release, dict) and release.get("tag_name") and not release.get("draft"):
            return release
    raise RuntimeError(f"No published releases were found for {repository}")


async def latest_release_tag(repository: str) -> str:
    release = await fetch_github_release(repository)
    return str(release.get("tag_name") or "").strip()


async def _fetch_text(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise RuntimeError("Refusing download from a non-HTTP URL")
    async with httpx.AsyncClient(timeout=GITHUB_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(url, headers=_headers())
        response.raise_for_status()
        return response.text


def _checksum_manifest(text: str) -> Dict[str, str]:
    digests: Dict[str, str] = {}
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        digest = parts[0].strip().lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            continue
        name = parts[-1].lstrip("*").strip()
        digests[name] = digest
        digests.setdefault(os.path.basename(name), digest)
    return digests


def _checksum_for(digests: Mapping[str, str], asset_name: str) -> Optional[str]:
    return digests.get(asset_name) or digests.get(os.path.basename(asset_name))


def validate_archive_policy(policy: Mapping[str, Any]) -> Dict[str, str]:
    """Return the archive-mode keys or raise a descriptive RuntimeError."""
    out = {
        key: str((policy or {}).get(key) or "").strip()
        for key in ("repository", "asset_pattern", "checksum_pattern", "archive_format")
    }
    missing = [key for key, value in out.items() if not value]
    if missing:
        raise RuntimeError(
            "release_archive host requires release_assets fields: " + ", ".join(missing)
        )
    if out["archive_format"] not in {"tar.zst", "tar.gz", "tgz"}:
        raise RuntimeError(
            f"release_archive host does not support archive_format {out['archive_format']!r}"
        )
    return out


def _derive_stem(first_name: str, archive_format: str) -> str:
    """Archive stem (base name without extension or numeric part suffix)."""
    extension = "." + archive_format
    if re.search(r"\.\d{3}$", first_name):
        if not first_name.endswith(extension + ".001"):
            raise RuntimeError(
                f"First split archive part {first_name!r} is not the expected .001 volume"
            )
        return first_name[: -len(extension) - 4]
    if not first_name.endswith(extension):
        raise RuntimeError(
            f"Release asset {first_name!r} does not match archive_format {archive_format!r}"
        )
    return first_name[: -len(extension)]


def build_release_archive_plan(
    release: Mapping[str, Any],
    policy: Mapping[str, Any],
    install_dir: str,
    checksum_text: str,
) -> Dict[str, Any]:
    """Pure plan builder: select asset family, checksum entries and part paths."""
    policy_values = validate_archive_policy(policy)
    if not str(install_dir or "").strip():
        raise RuntimeError("release archive plan requires an install directory")
    tag = str(release.get("tag_name") or "").strip()
    if not tag:
        raise RuntimeError("release archive metadata has no tag_name")
    assets = [asset for asset in (release.get("assets") or []) if isinstance(asset, Mapping)]
    asset_pattern = policy_values["asset_pattern"]
    matching = sorted(
        (
            asset
            for asset in assets
            if fnmatch.fnmatchcase(str(asset.get("name") or ""), asset_pattern)
        ),
        key=lambda asset: str(asset.get("name") or ""),
    )
    if not matching:
        names = ", ".join(sorted(str(a.get("name") or "") for a in assets)) or "(none)"
        raise RuntimeError(
            f"Release {tag!r} has no asset matching {asset_pattern!r}; assets: {names}"
        )
    first = matching[0]
    first_name = str(first.get("name") or "")
    archive_format = policy_values["archive_format"]
    stem = _derive_stem(first_name, archive_format)
    part_was_split = bool(re.search(r"\.\d{3}$", first_name))
    if part_was_split:
        part_prefix = first_name[:-3]  # keeps the trailing dot before the part number
        part_assets = sorted(
            (
                asset
                for asset in assets
                if re.fullmatch(re.escape(part_prefix) + r"\d{3}", str(asset.get("name") or ""))
            ),
            key=lambda asset: str(asset.get("name") or ""),
        )
        expected = [f"{part_prefix}{index:03d}" for index in range(1, len(part_assets) + 1)]
        actual = [str(asset.get("name") or "") for asset in part_assets]
        if actual != expected:
            raise RuntimeError(f"Release {tag!r} archive parts are not contiguous: {actual}")
        archive_name = stem + "." + archive_format
    else:
        archive_name = first_name
        part_assets = list(matching)
        # A non-split pattern must identify one archive; otherwise refuse the
        # ambiguity instead of arbitrarily choosing a CUDA build.
        if len({str(asset.get("name")) for asset in part_assets}) != 1:
            raise RuntimeError(
                f"Release {tag!r} asset pattern {asset_pattern!r} matches multiple archives"
            )

    if (
        not archive_name
        or archive_name in {".", ".."}
        or "/" in archive_name
        or "\\" in archive_name
        or os.path.basename(archive_name) != archive_name
    ):
        raise RuntimeError(f"Unsafe archive asset name {archive_name!r}")
    checksum_name = policy_values["checksum_pattern"].format(stem=stem)
    checksum_asset = next(
        (asset for asset in assets if str(asset.get("name") or "") == checksum_name), None
    )
    if checksum_asset is None:
        raise RuntimeError(f"Release {tag!r} does not contain checksum asset {checksum_name!r}")
    checksum_digests = _checksum_manifest(checksum_text)
    parts: List[Dict[str, Any]] = []
    for asset in part_assets:
        name = str(asset.get("name") or "")
        if not name or "/" in name or "\\" in name or os.path.basename(name) != name:
            raise RuntimeError(f"Unsafe archive part name {name!r}")
        url = str(asset.get("browser_download_url") or "")
        if not url:
            raise RuntimeError(f"Release asset {name!r} has no download URL")
        digest = _checksum_for(checksum_digests, name)
        if not digest:
            raise RuntimeError(f"Checksum manifest {checksum_name!r} has no entry for {name!r}")
        parts.append(
            {
                "name": name,
                "url": url,
                "sha256": digest,
                "size": int(asset.get("size") or 0),
                "path": os.path.join(str(install_dir), ".downloads", name),
            }
        )
    archive_path = os.path.join(str(install_dir), archive_name)
    return {
        "tag": tag,
        "html_url": str(release.get("html_url") or ""),
        "asset_pattern": asset_pattern,
        "asset_name": first_name,
        "archive_name": archive_name,
        "archive_format": archive_format,
        "archive_path": archive_path,
        "checksum_name": checksum_name,
        "checksum_url": str(checksum_asset.get("browser_download_url") or ""),
        "stem": stem,
        "parts": parts,
    }


class ReleaseArchiveInstaller(GenericNativeInstaller):
    """Native host for pattern-selected GitHub release archives."""

    def __init__(self, definition, *, install_root: Optional[str] = None, log_path=None) -> None:
        super().__init__(definition, install_root=install_root, log_path=log_path)
        self._policy = dict(definition.release_assets or ())

    def _extra_plan_handlers(self) -> Dict[str, Any]:
        return {
            "prereqs.resolve_release_assets": self._resolve_release_assets,
        }

    async def _resolve_release_assets(self, step, requirements, context):
        requested = (
            str(
                context.get("input.requested_version") or context.get("input.tag_name") or ""
            ).strip()
            or None
        )
        policy = validate_archive_policy(self._policy)
        await self._update_progress_task(8, f"Resolving {self.label} release")
        release = await fetch_github_release(policy["repository"], requested)
        # Select the checksum manifest before any archive download starts: the
        # first archive part's stem parameterizes the checksum asset name.
        candidates = [a for a in (release.get("assets") or []) if isinstance(a, Mapping)]
        matched = sorted(
            str(a.get("name") or "")
            for a in candidates
            if fnmatch.fnmatchcase(str(a.get("name") or ""), policy["asset_pattern"])
        )
        if not matched:
            raise RuntimeError(f"Release {release.get('tag_name')!r} has no archive asset")
        checksum_name = policy["checksum_pattern"].format(
            stem=_derive_stem(matched[0], policy["archive_format"])
        )
        checksum_asset = next(
            (a for a in candidates if str(a.get("name") or "") == checksum_name), None
        )
        if checksum_asset is None:
            raise RuntimeError(
                f"Release {release.get('tag_name')!r} has no checksum asset {checksum_name!r}"
            )
        checksum_text = await _fetch_text(str(checksum_asset.get("browser_download_url") or ""))
        install_dir = str(context.get("input.install_dir") or "")
        plan = build_release_archive_plan(release, self._policy, install_dir, checksum_text)
        return {
            "release_plan": plan,
            "archive_path": plan["archive_path"],
            "release_tag": plan["tag"],
            "archive_download_label": f"Downloading {self.label} {plan['tag']}",
        }

    async def latest_published_tag(self) -> Optional[str]:
        return await latest_release_tag(validate_archive_policy(self._policy)["repository"])

    async def install_release(
        self,
        version: Optional[str] = None,
        force_reinstall: bool = False,
        *,
        reuse_dir: Optional[str] = None,
        existing_version: Optional[str] = None,
        extra_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        requested = str(version or "").strip() or None
        if requested is None and not existing_version and not reuse_dir:
            requested = await self.latest_published_tag()
        context = dict(extra_context or {})
        context.setdefault("input.tag_name", requested or "")
        return await super().install_release(
            requested,
            force_reinstall=force_reinstall,
            reuse_dir=reuse_dir,
            existing_version=existing_version,
            extra_context=context,
        )

    async def install_from_source(self, *args, **kwargs):
        if "source" not in dict(self._definition.recipes):
            raise RuntimeError(f"{self.label} installs from published release archives only")
        return await super().install_from_source(*args, **kwargs)
