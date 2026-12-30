# Third-party notices

## Source and runtime dependencies

- [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) — MIT, Copyright (c) 2026 The transcribe.cpp authors. The pinned revision is recorded in [sources.json](sources.json). The changes under patches/ cover Metal decoding, alignment, the Core ML encoders and pipelined inference. See the [upstream license](https://github.com/handy-computer/transcribe.cpp/blob/main/LICENSE) and [third-party notices](https://github.com/handy-computer/transcribe.cpp/blob/main/THIRD-PARTY-LICENSES.md).
- [ggml](https://github.com/ggml-org/ggml) — MIT, Copyright (c) 2023–2026 The ggml authors. The pinned checkout contains ggml/LICENSE.
- [libevent](https://libevent.org/) — BSD 3-Clause and component-specific notices. See the [license and copyright attributions](https://github.com/libevent/libevent/blob/master/LICENSE). The build uses the locally installed library.
- The browser interface shares design elements with koe-tts. Copyright (c) 2026 koe-tts contributors, MIT.

The MIT permission and warranty terms in [LICENSE](LICENSE) also apply to the MIT components above under their respective copyright notices.

## Model weights

Model files are distributed separately. The GGUF URLs, revisions and SHA-256 digests are in [sources.json](sources.json).

- [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) by Cohere Labs, Q8_0 GGUF conversion by handy-computer. [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
- [Streaming Sortformer 4spk v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) by NVIDIA, F16 GGUF conversion by handy-computer. [NVIDIA Open Model License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
