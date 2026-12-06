"""Audio.cpp latest-release canary checks (no external network).

The canary script is loaded by path because its filename is hyphenated. These
tests cover asset selection, digest/size verification, probe classification,
release-page fallback parsing, and the strict OpenAPI-only contract audit.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CANARY_PATH = ROOT / "scripts" / "audio-cpp-canary.py"


def _load_canary():
    spec = importlib.util.spec_from_file_location("audio_cpp_canary", CANARY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


canary = _load_canary()


def _abi_cli_script(required: str = "2.43") -> bytes:
    message = (
        "./audiocpp_cli: /lib/x86_64-linux-gnu/libm.so.6: "
        f"version `GLIBC_{required}' not found (required by ./audiocpp_cli)"
    )
    return (f"#!/bin/sh\ncat >&2 <<'CANARY_ABI'\n{message}\nCANARY_ABI\nexit 1\n").encode()


def _release(
    *,
    tag: str,
    url: str,
    digest: str,
    size: int,
    name: str = "audio-v-test-bin-ubuntu-x64-cpu-portable.tar.gz",
    include_cuda: bool = True,
) -> dict:
    assets = []
    if include_cuda:
        assets.append(
            {
                "name": "audio-v-test-bin-ubuntu-x64-cuda12.8-colab.tar.gz",
                "browser_download_url": url + "?cuda",
                "size": 10,
                "digest": None,
            }
        )
    assets.append(
        {
            "name": name,
            "browser_download_url": url,
            "size": size,
            "digest": f"sha256:{digest}",
        }
    )
    return {
        "tag": tag,
        "name": tag,
        "html_url": f"https://example.invalid/releases/tag/{tag}",
        "published_at": None,
        "prerelease": False,
        "assets": assets,
        "source": "test",
    }


class TestAssetSelection:
    def test_selects_cpu_portable_prebuilt(self):
        release = _release(
            tag="v-test",
            url="https://example.invalid/cpu.tar.gz",
            digest="a" * 64,
            size=10,
        )
        asset, reason = canary.select_cpu_asset(release)
        assert asset["name"] == "audio-v-test-bin-ubuntu-x64-cpu-portable.tar.gz"
        assert "cpu-portable" in reason

    def test_asset_override_selects_exact_name(self):
        release = _release(
            tag="v-test",
            url="https://example.invalid/cpu.tar.gz",
            digest="a" * 64,
            size=10,
        )
        asset, reason = canary.select_cpu_asset(
            release, asset_name="audio-v-test-bin-ubuntu-x64-cuda12.8-colab.tar.gz"
        )
        assert asset["name"].endswith("cuda12.8-colab.tar.gz")
        assert "override" in reason

    def test_unknown_asset_override_names_the_missing_asset(self):
        release = _release(
            tag="v-test",
            url="https://example.invalid/cpu.tar.gz",
            digest="a" * 64,
            size=10,
        )
        with pytest.raises(canary.CanaryFailure) as excinfo:
            canary.select_cpu_asset(release, asset_name="audio-missing.tar.gz")
        assert excinfo.value.kind == "download_integrity"
        assert "audio-missing.tar.gz" in str(excinfo.value)

    def test_release_without_linux_cpu_asset_fails(self):
        release = {
            "tag": "v-test",
            "assets": [
                {
                    "name": "audio-v-test-bin-macos-arm64-metal.tar.gz",
                    "browser_download_url": "https://example.invalid/macos.tar.gz",
                }
            ],
        }
        with pytest.raises(canary.CanaryFailure) as excinfo:
            canary.select_cpu_asset(release)
        assert excinfo.value.kind == "download_integrity"
        assert "no Linux x64 CPU prebuilt" in str(excinfo.value)


class TestAssetIntegrity:
    def test_digest_match_and_missing_digest(self, tmp_path):
        asset_path = tmp_path / "asset.bin"
        asset_path.write_bytes(b"payload")
        actual = hashlib.sha256(b"payload").hexdigest()

        digest, warning = canary.verify_asset_digest(
            str(asset_path), {"name": "a", "digest": f"sha256:{actual.upper()}"}
        )
        assert digest == actual
        assert warning == ""

        digest, warning = canary.verify_asset_digest(str(asset_path), {"name": "a"})
        assert digest == actual
        assert "no published digest" in warning

    def test_digest_mismatch_is_download_integrity(self, tmp_path):
        asset_path = tmp_path / "asset.bin"
        asset_path.write_bytes(b"payload")
        with pytest.raises(canary.CanaryFailure) as excinfo:
            canary.verify_asset_digest(
                str(asset_path), {"name": "a", "digest": "sha256:" + "b" * 64}
            )
        assert excinfo.value.kind == "download_integrity"
        assert "mismatch" in str(excinfo.value)

    def test_unsupported_digest_algorithm_is_download_integrity(self, tmp_path):
        asset_path = tmp_path / "asset.bin"
        asset_path.write_bytes(b"payload")
        with pytest.raises(canary.CanaryFailure) as excinfo:
            canary.verify_asset_digest(
                str(asset_path), {"name": "a", "digest": "sha512:" + "a" * 64}
            )
        assert excinfo.value.kind == "download_integrity"

    def test_declared_size_mismatch_is_download_integrity(self, tmp_path):
        asset_path = tmp_path / "asset.bin"
        asset_path.write_bytes(b"payload")
        with pytest.raises(canary.CanaryFailure) as excinfo:
            canary.verify_asset_size(str(asset_path), {"name": "a", "size": 3})
        assert excinfo.value.kind == "download_integrity"
        assert "size mismatch" in str(excinfo.value)

    def test_download_refuses_non_http_url(self, tmp_path):
        with pytest.raises(canary.CanaryFailure) as excinfo:
            canary.download_asset("file:///etc/passwd", str(tmp_path / "asset.bin"), timeout=5.0)
        assert excinfo.value.kind == "download_integrity"
        assert "non-HTTP" in str(excinfo.value)


class TestProbeClassification:
    def _run_script(self, path: Path, body: bytes) -> "canary.ProbeResult":
        path.write_bytes(body)
        path.chmod(0o755)
        return canary.run_cli_probe(str(path), cwd=str(path.parent), timeout=20.0)

    def test_glibc_loader_error_is_abi_unsupported(self, tmp_path):
        probe = self._run_script(tmp_path / "audiocpp_cli", _abi_cli_script())
        failure = canary.classify_probe_failure(
            probe, cli_path=str(tmp_path / "audiocpp_cli"), host_glibc="2.39"
        )
        assert failure is not None
        assert failure.kind == "abi_unsupported"
        assert failure.details["required_glibc"] == "2.43"
        assert failure.details["host_glibc"] == "2.39"
        assert "GLIBC_2.43" in failure.message
        assert "2.39" in failure.message

    def test_missing_elf_interpreter_is_abi_unsupported(self, tmp_path):
        cli = tmp_path / "audiocpp_cli"
        probe = self._run_script(cli, b"#!/nonexistent/interpreter\n")
        failure = canary.classify_probe_failure(probe, cli_path=str(cli), host_glibc="2.39")
        assert failure is not None
        assert failure.kind == "abi_unsupported"
        assert failure.details["host_glibc"] == "2.39"

    def test_non_abi_exit_is_probe_error(self, tmp_path):
        cli = tmp_path / "audiocpp_cli"
        probe = self._run_script(cli, b"#!/bin/sh\necho boom >&2\nexit 3\n")
        failure = canary.classify_probe_failure(probe, cli_path=str(cli), host_glibc="2.39")
        assert failure is not None
        assert failure.kind == "probe_error"
        assert "exited 3" in failure.message

    def test_no_output_is_probe_error(self, tmp_path):
        cli = tmp_path / "audiocpp_cli"
        probe = self._run_script(cli, b"#!/bin/sh\nexit 0\n")
        failure = canary.classify_probe_failure(probe, cli_path=str(cli), host_glibc="2.39")
        assert failure is not None
        assert failure.kind == "probe_error"


class TestReleasePageFallback:
    def test_parse_release_assets_html_pairs_each_digest(self):
        html = """
        <ul>
          <li><a href="/0xShug0/audio.cpp/releases/download/v9/cpu-portable.tar.gz">cpu</a>
            <span>sha256:{first}</span></li>
          <li><a href="/0xShug0/audio.cpp/releases/download/v9/cuda.tar.gz">cuda</a>
            <span>sha256:{second}</span></li>
        </ul>
        """.format(first="a" * 64, second="b" * 64)
        assets = canary.parse_release_assets_html(html)
        assert [asset["name"] for asset in assets] == ["cpu-portable.tar.gz", "cuda.tar.gz"]
        assert assets[0]["digest"] == "sha256:" + "a" * 64
        assert assets[1]["digest"] == "sha256:" + "b" * 64
        assert assets[0]["browser_download_url"].endswith(
            "/releases/download/v9/cpu-portable.tar.gz"
        )


LOADER_PAYLOAD = {
    "schema_version": 1,
    "loaders": [
        {
            "family": "omnivoice",
            "tasks": [{"id": "tts", "modes": ["offline"]}],
            "api_endpoints": ["/v1/audio/speech"],
        },
        {
            "family": "qwen3_asr",
            "tasks": [{"id": "asr", "modes": ["offline"]}],
            "api_endpoints": ["/v1/audio/transcriptions"],
        },
    ],
}


def _contract_document() -> dict:
    """Minimal OpenAPI 3.1 release contract with the generic task route."""
    return {
        "openapi": "3.1.0",
        "info": {"title": "audio.cpp server", "version": "0.9.8"},
        "paths": {
            "/health": {"get": {"operationId": "get_v1_health"}},
            "/v1/audio/speech": {"post": {"operationId": "post_v1_audio_speech"}},
            "/v1/audio/transcriptions": {"post": {"operationId": "post_v1_audio_transcriptions"}},
            "/v1/tasks/run": {
                "post": {
                    "operationId": "post_v1_tasks_run",
                    "requestBody": {"content": {"application/json": {}}},
                    "responses": {"200": {"content": {"application/json": {}}}},
                }
            },
        },
    }


def _capabilities() -> dict:
    _, capabilities = canary.parse_loaders_payload(LOADER_PAYLOAD)
    return capabilities


def _check(audit: dict, check_id: str) -> dict:
    return next(check for check in audit["checks"] if check.id == check_id)


class TestContractAudit:
    def test_composes_strict_v1_from_the_openapi_document(self):
        audit = canary.audit_contract(_capabilities(), _contract_document(), version="v0.9.8")

        composition = _check(audit, "contract_composition")
        assert composition.status == "passed", composition.message
        assert "audio-cpp.studio-contract/v1" in composition.message
        assert audit["descriptor"]["schema"] == "audio-cpp.studio-contract/v1"
        assert audit["descriptor"]["operation_source"] == "upstream"
        assert audit["descriptor"]["execution"] == "generic"
        assert audit["counts"]["operations"] == 4
        assert _check(audit, "required_operations").status == "passed"
        assert _check(audit, "advertised_endpoints").status == "passed"
        assert audit["endpoints"]["unresolved"] == []
        assert all(check.status == "passed" for check in audit["checks"])

    def test_requires_an_openapi_contract(self):
        audit = canary.audit_contract(_capabilities(), None, version="v0.9.5")

        composition = _check(audit, "contract_composition")
        assert composition.status == "failed"
        assert composition.failure == "contract_drift"
        assert "OpenAPI 3.1" in composition.message
        assert "v0.9.8+" in composition.message
        assert audit["descriptor"] == {}
        assert audit["counts"]["operations"] == 0

    def test_rejects_a_document_without_the_generic_task_route(self):
        document = _contract_document()
        del document["paths"]["/v1/tasks/run"]

        audit = canary.audit_contract(_capabilities(), document, version="v0.9.8")

        composition = _check(audit, "contract_composition")
        assert composition.status == "failed"
        assert "POST /v1/tasks/run" in composition.message

    def test_rejects_a_legacy_custom_operations_document(self):
        audit = canary.audit_contract(
            _capabilities(),
            {"operations": [{"id": "speech", "native_path": "/v1/audio/speech"}]},
            version="v0.9.8",
        )

        assert _check(audit, "contract_composition").status == "failed"
        assert "OpenAPI 3.1" in _check(audit, "contract_composition").message

    def test_unresolved_advertised_endpoint_is_reported_by_exact_name(self):
        payload = {
            "schema_version": 1,
            "loaders": [
                {
                    "family": "future_family",
                    "tasks": [{"id": "tts"}],
                    "api_endpoints": ["/v1/future/route"],
                }
            ],
        }
        _, capabilities = canary.parse_loaders_payload(payload)

        audit = canary.audit_contract(capabilities, _contract_document(), version="v0.9.8")

        endpoint_check = _check(audit, "advertised_endpoints")
        assert endpoint_check.status == "failed"
        assert endpoint_check.failure == "contract_drift"
        assert "/v1/future/route" in endpoint_check.message
        assert audit["endpoints"]["unresolved"] == [
            {"family": "future_family", "endpoint": "/v1/future/route"}
        ]


class TestContractSource:
    def test_load_contract_document_reads_json(self, tmp_path):
        path = tmp_path / "contract.json"
        path.write_text(json.dumps(_contract_document()), encoding="utf-8")

        assert canary.load_contract_document(str(path)) == _contract_document()

    def test_load_contract_document_rejects_unusable_files(self, tmp_path):
        missing = tmp_path / "missing.json"
        with pytest.raises(canary.CanaryFailure) as excinfo:
            canary.load_contract_document(str(missing))
        assert excinfo.value.kind == "contract_drift"

        broken = tmp_path / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        with pytest.raises(canary.CanaryFailure) as excinfo:
            canary.load_contract_document(str(broken))
        assert excinfo.value.kind == "contract_drift"

    def test_resolve_contract_prefers_an_explicit_file(self, tmp_path):
        path = tmp_path / "contract.json"
        path.write_text(json.dumps(_contract_document()), encoding="utf-8")
        options = canary.CanaryOptions(tag="v0.9.8", contract=str(path))

        assert canary.resolve_contract(options, "v0.9.8", str(tmp_path)) == _contract_document()

    def test_resolve_contract_reads_the_archive_contract_when_present(self, tmp_path):
        target = tmp_path / "app" / "server" / "server_contract.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(_contract_document()), encoding="utf-8")
        options = canary.CanaryOptions(tag="v0.9.8")

        assert canary.resolve_contract(options, "v0.9.8", str(tmp_path)) == _contract_document()

    def test_parse_args_accepts_contract_path(self):
        options = canary.parse_args(["--contract", "/tmp/server_contract.json"])
        assert options.contract == "/tmp/server_contract.json"
