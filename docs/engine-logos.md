# Engine brand marks

Engine cards and engine pickers use each project's own mark where the upstream
project publishes one. The files are imported from
`frontend/src/assets/engine-logos/`, so Vite fingerprints them into the hashed
`/assets` bundle that the production server already serves. The UI does not
call third-party image hosts at runtime. Marks identify the respective
projects; all trademarks remain the property of their owners. Engines without
a published mark keep a neutral monogram or icon fallback.

| Engine(s)                           | Local asset      | Upstream source                                                                                                                                                         | Local treatment                                                                |
| ----------------------------------- | ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| llama.cpp                           | `llama-mark.svg` | [ggml-org/llama.cpp — ui/lib/ui/static/favicon.svg](https://github.com/ggml-org/llama.cpp/blob/master/ui/lib/ui/static/favicon.svg)                                     | Unmodified; inverted by CSS in the dark theme so the black mark stays legible. |
| ik_llama.cpp                        | `ik-mark.svg`    | [ikawrakow/ik_llama.cpp — examples/server/public_llamacpp/favicon.svg](https://github.com/ikawrakow/ik_llama.cpp/blob/main/examples/server/public_llamacpp/favicon.svg) | Unmodified.                                                                    |
| Unsloth llama.cpp                   | `sloth-mark.png` | [unslothai/unsloth — studio/frontend/public/circle-logo-small.png](https://github.com/unslothai/unsloth/blob/main/studio/frontend/public/circle-logo-small.png)         | Icon-only upstream variant, unmodified.                                        |
| LMDeploy                            | `lmd-mark.svg`   | [InternLM/lmdeploy — docs/en/_static/image/lmdeploy-logo.svg](https://github.com/InternLM/lmdeploy/blob/main/docs/en/_static/image/lmdeploy-logo.svg)                   | Cropped to the symbol portion of the upstream wordmark with a viewBox.         |
| SGLang and its V100 / SXM2 variants | `sg-mark.svg`    | [sgl-project/sglang — assets/logo_square.svg](https://github.com/sgl-project/sglang/blob/main/assets/logo_square.svg)                                                   | Unmodified.                                                                    |
| vLLM                                | `ve-mark.png`    | [vllm-project/vllm — docs/assets/logos/vllm-logo-only-light.png](https://github.com/vllm-project/vllm/blob/main/docs/assets/logos/vllm-logo-only-light.png)             | Cropped to the mark; near-white background made transparent for the dark UI.   |
| 1Cat-vLLM                           | `cat-mark.png`   | [1CatAI/1CatRT — assets/1cat-vllm-logo.png](https://github.com/1CatAI/1CatRT/blob/main/assets/1cat-vllm-logo.png)                                                       | Cropped to the symbol above the wordmark.                                      |
| 1CatRT                              | `catrt-mark.png` | [1CatAI/1CatRT — assets/1cat-llm-logo.png](https://github.com/1CatAI/1CatRT/blob/main/assets/1cat-llm-logo.png)                                                         | Cropped to the `1CAT` mark portion of the upstream banner.                     |
| Project Maya                        | `mx-mark.png`    | [mw00/project-maya — serve/web/icon-192.png](https://github.com/mw00/project-maya/blob/main/serve/web/icon-192.png)                                                     | Unmodified app icon.                                                           |
| NInfer-All                          | `nif-mark.svg`   | [iamwavecut/ninfer-all — site/logo.svg](https://github.com/iamwavecut/ninfer-all/blob/master/site/logo.svg)                                                             | Unmodified.                                                                    |
| ReVolta                             | `cat-mark.png`   | [Leonccaa/ReVolta — assets/1cat-vllm-logo.png](https://github.com/Leonccaa/ReVolta/blob/main/assets/1cat-vllm-logo.png)                                                 | Upstream repo's bundled mark; shares the asset with its 1Cat-vLLM sibling.     |
| audio.cpp                           | —                | No published brand mark found in the upstream [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp) repository.                                                     | Existing audio monogram fallback remains.                                      |

The asset list is presentation data in `frontend/src/engines/registry.js`. Known
server-described families map to their upstream mark through their presentation
kind; unknown generic engines keep the neutral PrimeIcon fallback.
