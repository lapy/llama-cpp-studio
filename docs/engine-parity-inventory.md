# Engine behavior parity inventory

Derived by `scripts/parity-inventory.py`; regenerate and commit with any
behavior migration. Inputs to the parity checklist for
`docs/config-driven-engine-refactoring-plan.md` (Phase 1). See the JSON twin
for machine consumption.

- Engines: 14
- `/api` routes: 144
- Scanner kinds dispatched: audio_cpp, llama_help
- Shadow definitions loaded: 14

## Hardcoded engine-ID literals (outside `backend/engines/` homes)

The plan's Phase-1 checklist must consume every row: each file is a site
the definition-driven code path must reach. Counts include both spellings
where a specialized id nests in a family id (`sglang_v100` also matches
`sglang`; `onecat` ids also match `vllm`).

| Engine | Out-of-home literals | Files | Top files |
| --- | --- | --- | --- |
| `1cat_vllm` | 54 | 9 | `frontend/src/stores/engines.venv.test.js` (18), `frontend/src/test-fixtures/taskFixtures.js` (12), `frontend/src/stores/engines.js` (8), `frontend/src/engines/registry.js` (5) |
| `1catrt` | 2 | 1 | `scripts/parity-inventory.py` (2) |
| `audio_cpp` | 119 | 34 | `frontend/src/stores/engines.venv.test.js` (14), `frontend/src/views/ModelConfig.audioProfiles.test.js` (11), `frontend/src/components/audio/AudioModelConfig.test.js` (9), `frontend/src/stores/engines.test.js` (7) |
| `ik_llama` | 66 | 18 | `frontend/src/stores/engines.venv.test.js` (20), `frontend/src/engines/registry.js` (8), `scripts/parity-inventory.py` (5), `backend/proxy/commands.py` (4) |
| `llama_cpp` | 147 | 37 | `frontend/src/components/system/VersionTable.test.js` (20), `frontend/src/stores/engines.test.js` (20), `frontend/src/stores/engines.venv.test.js` (15), `frontend/src/views/ModelConfig.test.js` (15) |
| `lmdeploy` | 68 | 17 | `frontend/src/stores/engines.venv.test.js` (12), `frontend/src/test-fixtures/taskFixtures.js` (12), `frontend/src/stores/engines.js` (9), `frontend/src/engines/registry.js` (7) |
| `maya` | 0 | 0 |  |
| `ninfer_all` | 6 | 2 | `frontend/src/utils/catalogDownloads.test.js` (4), `scripts/parity-inventory.py` (2) |
| `revolta` | 0 | 0 |  |
| `sglang` | 53 | 14 | `frontend/src/stores/engines.venv.test.js` (15), `frontend/src/engines/registry.js` (13), `frontend/src/stores/engines.js` (8), `scripts/parity-inventory.py` (5) |
| `sglang_sxm2` | 0 | 0 |  |
| `sglang_v100` | 42 | 8 | `frontend/src/stores/engines.venv.test.js` (20), `frontend/src/stores/engines.test.js` (6), `scripts/parity-inventory.py` (5), `frontend/src/engines/registry.js` (4) |
| `unsloth_llama` | 37 | 9 | `frontend/src/stores/engines.venv.test.js` (16), `frontend/src/engines/registry.js` (7), `frontend/src/stores/engines.js` (3), `frontend/src/test-fixtures/taskFixtures.js` (3) |
| `vllm` | 64 | 14 | `frontend/src/stores/engines.venv.test.js` (19), `frontend/src/engines/registry.js` (11), `frontend/src/composables/engineReadiness.test.js` (10), `frontend/src/stores/engines.test.js` (6) |

## Per-engine operation endpoints

Current route surface per lifecycle operation; the generic adapter must
reproduce each endpoint family (or explicitly type a response-shape
difference) before its legacy router can retire.

| Engine | install | source | retry | sync | updates | activate | delete | status | logs | cancel | scan | other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1cat_vllm` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `1catrt` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `audio_cpp` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `ik_llama` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `llama_cpp` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `lmdeploy` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `maya` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `ninfer_all` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `revolta` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `sglang` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `sglang_sxm2` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `sglang_v100` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `unsloth_llama` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `vllm` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Response-shape divergences (adapter unification inputs)

The plan requires these shapes unified or explicitly typed per surface
before legacy routers retire; today they differ per engine.

| Engine | update-check | status | install | contract |
| --- | --- | --- | --- | --- |
| `1cat_vllm` | — | — | — | — |
| `1catrt` | — | — | — | — |
| `audio_cpp` | — | — | — | — |
| `ik_llama` | — | — | — | — |
| `llama_cpp` | — | — | — | — |
| `lmdeploy` | — | — | — | — |
| `maya` | — | — | — | — |
| `ninfer_all` | — | — | — | — |
| `revolta` | — | — | — | — |
| `sglang` | — | — | — | — |
| `sglang_sxm2` | — | — | — | — |
| `sglang_v100` | — | — | — | — |
| `unsloth_llama` | — | — | — | — |
| `vllm` | — | — | — | — |

## Install/build default surfaces

Persisted defaults each engine must keep producing after migration
(full values in the JSON twin; keys listed here).

| Engine | Default source | Keys |
| --- | --- | --- |
| `1cat_vllm` | `backend/venv_install_settings.py:default_install_settings` | `release_version`, `source_branch`, `source_repo` |
| `1catrt` | `definition settings_defaults + lifecycle` | `release_version`, `source_branch`, `source_repo` |
| `audio_cpp` | `backend/engines/audio_cpp/build_options.py:default_build_settings` | `build_settings`, `source_ref_default` |
| `ik_llama` | `backend/engines/llama_cpp/build_options.py:default_build_settings (shared llama-server family)` | `accelerate`, `all_warnings`, `amx_bf16`, `amx_int8`, `amx_tile`, `avx`, `avx2`, `avx512`, `avx512_bf16`, `avx512_vbmi`, `avx512_vnni`, `avx_vnni`, `backend_dir`, `backend_dl`, `blas`, `blas_vendor`, `bmi2`, `build_app`, `build_common`, `build_examples`, `build_mtmd`, `build_server`, `build_tests`, `build_tools`, `build_type`, `build_ui`, `ccache`, `cflags`, `cpu`, `cpu_all_variants`, `cpu_arm_arch`, `cpu_hbm`, `cpu_kleidiai`, `cpu_powerpc_cputype`, `cpu_repack`, `cuda`, `cuda_architectures`, `cuda_compression_mode`, `cuda_dmmv_x`, `cuda_f16`, `cuda_fa`, `cuda_fa_quants`, `cuda_force_cublas`, `cuda_force_dmmv`, `cuda_force_mmq`, `cuda_fusion`, `cuda_graphs`, `cuda_iqk_force_bf16`, `cuda_kquants_iter`, `cuda_min_batch_offload`, `cuda_mmv_y`, `cuda_nccl`, `cuda_no_peer_copy`, `cuda_no_vmm`, `cuda_peer_max_batch_size`, `cuda_toolkit`, `custom_cmake_args`, `cxxflags`, `expert_chunking`, `f16c`, `fatal_warnings`, `flash_attention`, `fma`, `gprof`, `install_tests`, `install_tools`, `iqk_fa_all_quants`, `iqk_flash_attention`, `iqk_mul_mat`, `lasx`, `llamafile`, `llguidance`, `lsx`, `lto`, `max_contexts`, `native`, `nccl`, `openmp`, `openmp_fetch`, `openssl`, `rv_zfh`, `rv_zicbop`, `rv_zihintpause`, `rv_zvfbfwma`, `rv_zvfh`, `rvv`, `sanitize_address`, `sanitize_thread`, `sanitize_undefined`, `sched_max_copies`, `sched_no_realloc`, `sse42`, `static`, `subprocess`, `sve`, `use_prebuilt_ui`, `vxe`, `xtheadvector` |
| `llama_cpp` | `backend/engines/llama_cpp/build_options.py:default_build_settings (shared llama-server family)` | `accelerate`, `all_warnings`, `amx_bf16`, `amx_int8`, `amx_tile`, `avx`, `avx2`, `avx512`, `avx512_bf16`, `avx512_vbmi`, `avx512_vnni`, `avx_vnni`, `backend_dir`, `backend_dl`, `blas`, `blas_vendor`, `bmi2`, `build_app`, `build_common`, `build_examples`, `build_mtmd`, `build_server`, `build_tests`, `build_tools`, `build_type`, `build_ui`, `ccache`, `cflags`, `cpu`, `cpu_all_variants`, `cpu_arm_arch`, `cpu_hbm`, `cpu_kleidiai`, `cpu_powerpc_cputype`, `cpu_repack`, `cuda`, `cuda_architectures`, `cuda_compression_mode`, `cuda_dmmv_x`, `cuda_f16`, `cuda_fa`, `cuda_fa_quants`, `cuda_force_cublas`, `cuda_force_dmmv`, `cuda_force_mmq`, `cuda_fusion`, `cuda_graphs`, `cuda_iqk_force_bf16`, `cuda_kquants_iter`, `cuda_min_batch_offload`, `cuda_mmv_y`, `cuda_nccl`, `cuda_no_peer_copy`, `cuda_no_vmm`, `cuda_peer_max_batch_size`, `cuda_toolkit`, `custom_cmake_args`, `cxxflags`, `expert_chunking`, `f16c`, `fatal_warnings`, `flash_attention`, `fma`, `gprof`, `install_tests`, `install_tools`, `iqk_fa_all_quants`, `iqk_flash_attention`, `iqk_mul_mat`, `lasx`, `llamafile`, `llguidance`, `lsx`, `lto`, `max_contexts`, `native`, `nccl`, `openmp`, `openmp_fetch`, `openssl`, `rv_zfh`, `rv_zicbop`, `rv_zihintpause`, `rv_zvfbfwma`, `rv_zvfh`, `rvv`, `sanitize_address`, `sanitize_thread`, `sanitize_undefined`, `sched_max_copies`, `sched_no_realloc`, `sse42`, `static`, `subprocess`, `sve`, `use_prebuilt_ui`, `vxe`, `xtheadvector` |
| `lmdeploy` | `backend/venv_install_settings.py:default_install_settings` | `compat_sm70`, `compat_torch_index_url`, `compat_torch_spec`, `pip_version`, `source_branch`, `source_repo` |
| `maya` | `backend/venv_install_settings.py:default_install_settings` | `maya_setup_args`, `source_branch`, `source_repo` |
| `ninfer_all` | `definition settings_defaults + lifecycle` | `release_version`, `source_branch`, `source_repo` |
| `revolta` | `backend/venv_install_settings.py:default_install_settings` | `release_version`, `source_branch`, `source_repo` |
| `sglang` | `backend/venv_install_settings.py:default_install_settings` | `pip_version`, `source_branch`, `source_repo` |
| `sglang_sxm2` | `backend/venv_install_settings.py:default_install_settings` | `source_branch`, `source_repo` |
| `sglang_v100` | `backend/venv_install_settings.py:default_install_settings` | `source_branch`, `source_repo` |
| `unsloth_llama` | `—` | prebuilt installs have no persisted settings surface |
| `vllm` | `backend/venv_install_settings.py:default_install_settings` | `pip_version`, `source_branch`, `source_repo` |

## Route inventory

| Path | Methods → success schema | Attributed engines |
| --- | --- | --- |
| `/api/access` | GET → unknown | — |
| `/api/benchmarks/run` | POST → BenchmarkResponse | — |
| `/api/benchmarks/{model_id}` | GET → BenchmarkResponse[] | — |
| `/api/config-backup` | GET → unknown | — |
| `/api/config-backup/apply` | POST → BackupApplyResponse | — |
| `/api/config-backup/preview` | POST → BackupPreviewResponse | — |
| `/api/config-backup/reconcile` | POST → BackupReconcileResponse | — |
| `/api/config-history` | GET → HistoryEntryResponse[] | — |
| `/api/config-history/{entry_id}` | GET → HistoryDiffResponse | — |
| `/api/config-history/{entry_id}/restore` | POST → HistoryRestoreResponse | — |
| `/api/cuda/activate` | POST → unknown | — |
| `/api/cuda/cancel` | POST → unknown | — |
| `/api/cuda/cleanup` | POST → unknown | — |
| `/api/cuda/install` | POST → unknown | — |
| `/api/cuda/logs` | GET → unknown | — |
| `/api/cuda/status` | GET → unknown | — |
| `/api/cuda/uninstall` | POST → unknown | — |
| `/api/diagnostics/bundle` | GET → unknown | — |
| `/api/engine-versions` | GET → unknown | — |
| `/api/engines` | GET → unknown | — |
| `/api/engines/{engine_id}/audio/contract` | GET → object | — |
| `/api/engines/{engine_id}/build-capabilities` | GET → object | — |
| `/api/engines/{engine_id}/build-options` | GET → object | — |
| `/api/engines/{engine_id}/build-settings` | GET → object, PUT → object | — |
| `/api/engines/{engine_id}/cancel` | POST → CancelAccepted | — |
| `/api/engines/{engine_id}/check-updates` | GET → object | — |
| `/api/engines/{engine_id}/install` | POST → InstallAccepted | — |
| `/api/engines/{engine_id}/install-source` | POST → InstallAccepted | — |
| `/api/engines/{engine_id}/logs` | GET → object | — |
| `/api/engines/{engine_id}/remove` | POST → InstallAccepted | — |
| `/api/engines/{engine_id}/scan-params` | POST → object | — |
| `/api/engines/{engine_id}/settings/schema` | GET → object | — |
| `/api/engines/{engine_id}/status` | GET → VenvEngineStatus | — |
| `/api/engines/{engine_id}/versions` | GET → object[] | — |
| `/api/engines/{engine_id}/versions/{version_id}` | DELETE → object | — |
| `/api/engines/{engine_id}/versions/{version_id}/activate` | POST → object | — |
| `/api/engines/{engine_id}/versions/{version_id}/build-config` | PUT → object | — |
| `/api/engines/{engine_id}/versions/{version_id}/retry` | POST → object | — |
| `/api/engines/{engine_id}/versions/{version_id}/sync` | POST → object | — |
| `/api/engines/{engine_id}/versions/{version_id}/verify` | GET → object | — |
| `/api/events` | GET → unknown | — |
| `/api/gpu-info` | GET → unknown | — |
| `/api/gpu-list` | GET → unknown | — |
| `/api/inference/keys` | GET → unknown, POST → unknown | — |
| `/api/inference/keys/{key_id}` | DELETE → empty, PATCH → unknown | — |
| `/api/inference/keys/{key_id}/rotate` | POST → unknown | — |
| `/api/live` | GET → unknown | — |
| `/api/media/artifacts/{job_id}` | GET → unknown, HEAD → unknown | — |
| `/api/media/assets` | POST → MediaAssetResponse | — |
| `/api/media/assets/{asset_id}` | GET → unknown | — |
| `/api/media/audio-results` | GET → AudioResultListResponse, POST → AudioResultResponse | — |
| `/api/media/audio-results/{audio_id}` | DELETE → empty, GET → AudioResultResponse | — |
| `/api/media/audio-results/{audio_id}/audio` | GET → unknown, HEAD → unknown | — |
| `/api/media/jobs` | GET → MediaJobListResponse, POST → MediaJobResponse | — |
| `/api/media/jobs/{job_id}` | DELETE → empty, GET → MediaJobResponse | — |
| `/api/media/jobs/{job_id}/cancel` | POST → MediaJobResponse | — |
| `/api/media/jobs/{job_id}/events` | GET → unknown | — |
| `/api/media/presets` | GET → MediaPresetsResponse | — |
| `/api/metrics` | GET → string | — |
| `/api/model-catalog/import` | POST → unknown | — |
| `/api/model-catalog/install` | POST → unknown | — |
| `/api/model-catalog/search` | POST → unknown | — |
| `/api/model-catalog/tasks/{task_id}/cancel` | POST → unknown | — |
| `/api/model-config-templates` | GET → object[], POST → object | — |
| `/api/model-config-templates/{template_id}` | DELETE → object, PUT → object | — |
| `/api/models` | GET → unknown | — |
| `/api/models/delete-group` | POST → unknown | — |
| `/api/models/download` | POST → unknown | — |
| `/api/models/downloads/cancel` | POST → unknown | — |
| `/api/models/gguf/download-bundle` | POST → unknown | — |
| `/api/models/huggingface-token` | GET → unknown, POST → unknown | — |
| `/api/models/param-registry` | GET → unknown | — |
| `/api/models/quantization-sizes` | POST → unknown | — |
| `/api/models/safetensors` | DELETE → unknown, GET → unknown | — |
| `/api/models/safetensors/download-bundle` | POST → unknown | — |
| `/api/models/search` | POST → unknown | — |
| `/api/models/search/{model_id}/file-sizes` | GET → unknown | — |
| `/api/models/{model_id}` | DELETE → unknown | — |
| `/api/models/{model_id}/companions` | GET → unknown | — |
| `/api/models/{model_id}/config` | GET → unknown, PUT → unknown | — |
| `/api/models/{model_id}/config/apply-template` | POST → unknown | — |
| `/api/models/{model_id}/config/save-template` | POST → unknown | — |
| `/api/models/{model_id}/connect-test` | POST → unknown | — |
| `/api/models/{model_id}/dflash` | POST → unknown | — |
| `/api/models/{model_id}/dspark` | POST → unknown | — |
| `/api/models/{model_id}/mtp` | POST → unknown | — |
| `/api/models/{model_id}/preview-command` | POST → unknown | — |
| `/api/models/{model_id}/projector` | POST → unknown | — |
| `/api/models/{model_id}/reference-audio` | GET → unknown, POST → unknown | — |
| `/api/models/{model_id}/reference-audio/{filename}` | DELETE → unknown | — |
| `/api/models/{model_id}/refresh` | POST → unknown | — |
| `/api/models/{model_id}/runtime/apply` | POST → unknown | — |
| `/api/models/{model_id}/runtime/apply/{operation_id}` | GET → unknown | — |
| `/api/models/{model_id}/runtime/apply/{operation_id}/cancel` | POST → unknown | — |
| `/api/models/{model_id}/saved-command` | GET → unknown | — |
| `/api/models/{model_id}/start` | POST → unknown | — |
| `/api/models/{model_id}/stop` | POST → unknown | — |
| `/api/operations/attention` | GET → OperationAttentionResponse | — |
| `/api/operations/reconcile` | POST → unknown | — |
| `/api/operations/recovery` | GET → unknown | — |
| `/api/operations/tasks/{task_id}/logs` | GET → unknown | — |
| `/api/proxy` | GET → unknown | — |
| `/api/proxy/lifecycle/{action}` | POST → unknown | — |
| `/api/proxy/models/{model_id}/instance` | DELETE → unknown | — |
| `/api/proxy/models/{model_id}/logs` | DELETE → empty, GET → unknown | — |
| `/api/proxy/models/{model_id}/logs/stream` | GET → unknown | — |
| `/api/proxy/models/{model_id}/preload` | POST → unknown | — |
| `/api/proxy/models/{model_id}/reload` | POST → unknown | — |
| `/api/proxy/models/{model_id}/unload` | POST → unknown | — |
| `/api/proxy/requests` | GET → unknown | — |
| `/api/proxy/requests/{request_id}/replay` | POST → unknown | — |
| `/api/proxy/settings` | PUT → unknown | — |
| `/api/proxy/stats/reset` | POST → unknown | — |
| `/api/proxy/vram` | GET → unknown | — |
| `/api/ready` | GET → unknown | — |
| `/api/runtime/apply-launch` | POST → unknown | — |
| `/api/runtime/pending` | GET → unknown | — |
| `/api/runtime/stale` | GET → unknown | — |
| `/api/session` | POST → unknown | — |
| `/api/settings/inference` | GET → unknown, PUT → unknown | — |
| `/api/status` | GET → unknown | — |
| `/api/storage/cleanup/apply` | POST → unknown | — |
| `/api/storage/cleanup/preview` | POST → unknown | — |
| `/api/storage/inventory` | GET → unknown | — |
| `/api/system-stats` | GET → unknown | — |
| `/api/tasks/dismiss` | POST → unknown | — |
| `/api/tasks/dismiss-finished` | POST → unknown | — |
| `/v1/audio/alignments` | POST → unknown | — |
| `/v1/audio/speech` | POST → unknown | — |
| `/v1/audio/transcriptions` | POST → unknown | — |
| `/v1/audio/transcriptions/details` | POST → unknown | — |
| `/v1/audio/{rest}` | DELETE → unknown, GET → unknown, HEAD → unknown, OPTIONS → unknown, PATCH → unknown, POST → unknown, PUT → unknown | — |
| `/v1/batches/transcriptions` | POST → unknown | — |
| `/v1/images/generations` | POST → unknown | — |
| `/v1/tasks/batch` | POST → unknown | — |
| `/v1/tasks/run` | POST → unknown | — |
| `/v1/tasks/stream` | POST → unknown | — |
| `/v1/tasks/unload_all_models` | POST → unknown | — |
| `/v1/tasks/unload_models` | POST → unknown | — |
| `/v1/videos` | GET → unknown, POST → unknown | — |
| `/v1/videos/generations` | POST → unknown | — |
| `/v1/videos/{video_id}` | DELETE → unknown, GET → unknown | — |
| `/v1/videos/{video_id}/cancel` | POST → unknown | — |
| `/v1/videos/{video_id}/content` | GET → unknown, HEAD → unknown | — |
