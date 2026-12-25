# fdv

[![CI](https://github.com/krishnakumarbhat/fdv/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakumarbhat/fdv/actions/workflows/ci.yml)

**fd + vision** — a fast, local-first file finder that also understands
what's *inside* natural images.

> Experimental `0.1.1` Linux CLI. No GUI. Text rendered inside screenshots and
> documents is not reliably searchable yet; OCR is planned for a later release.

Type a sentence like `sunset over snowy mountains` and fdv walks your
directories, embeds every photo it finds with [MobileCLIP-S0](https://github.com/apple/ml-mobileclip),
and ranks them by how well they match what you meant. Inference stays on your
own machine after the first-run model download; there is no telemetry and no
indexing server.

```
$ fdv --stats "sunset over snowy mountains" ~/Pictures
0.1873  sunsets/mountains/deep/pic_sunset_1.jpg
0.1493  sunsets/mountains/deep/pic_mtn_1.jpg
0.0988  urban/streets/night/pic_night_1.jpg
...
```

## Features

- **fd-inspired file finding** — extension/glob/type/size/time filters, `-x` exec,
  `.gitignore`/`.fdignore` awareness, and NUL-separated output. See `--help`
  for the currently supported subset.
- **Semantic natural-image search** — CLIP-style text↔image cosine ranking with
  a `--threshold` and `--max-results` knob. Rendered text/OCR search is not
  supported yet.
- **Hand-rolled C++20 CLIP tokenizer** — byte-level BPE that produces
  token-identical output to HuggingFace `CLIPTokenizerFast`, including Unicode
  (`café`), per-digit splitting (`2022`), and contractions (`don't`).
- **Automatic hardware acceleration** — CUDA/TensorRT execution providers when
  provisioned, AVX2 CPU fallback otherwise. Runtime CPUID-gated SIMD paths keep
  the binary portable.
- **Zero-config first run** — models are downloaded automatically on first
  semantic use. This requires internet access once and uses roughly 210 MB in
  `FDV_CACHE_DIR` (default: `~/.cache/fdv`).
- **SQLite vector cache** — image embeddings are computed once, then reused.

## Requirements

| Dependency | Notes |
|---|---|
| Linux | Tested on Linux only; no GUI |
| CMake ≥ 3.22 | |
| C++20 compiler | GCC 11+, Clang 14+ |
| [ONNX Runtime](https://onnxruntime.ai/) 1.20.x | vendored bundle **or** system package |
| SQLite3, libcurl (optional) | libcurl enables the model auto-downloader |

CLI11 and stb_image are single-header dependencies downloaded automatically at
configure time into `build/vendor/` — the repo stays blob-free.

## Building

```bash
git clone https://github.com/krishnakumarbhat/fdv.git
cd fdv

# Option A — system onnxruntime (Debian/Ubuntu: libonnxruntime-dev)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DFDV_SYSTEM_ONNXRUNTIME=ON

# Option B — vendored release bundle
#   download: https://github.com/microsoft/onnxruntime/releases/tag/v1.20.1
#   unpack so the path third_party/onnxruntime-linux-x64-1.20.1 exists
cmake -B build -DCMAKE_BUILD_TYPE=Release

cmake --build build -j
ctest --test-dir build          # unit + smoke tests
```

### ONNX Runtime discovery order

1. `FDV_ONNXRUNTIME_DIR` — explicit CMake variable
2. `third_party/onnxruntime-linux-x64-*` — unpacked release bundle
3. system package (`find_library(onnxruntime)`)

## Usage

```bash
# fd-style file finding (supported subset; see --help)
fdv -e jpg -S +1m --changed-within 30d vacation

# semantic image search — first run downloads the model (~250 MB)
fdv --stats --threshold 0.1 "a red car on the highway" ~/Pictures

# combine both worlds: filter by time/size, then rank semantically
fdv --threshold 0.15 --max-results 10 --changed-before 2024-01-01 \
    "cyberpunk neon city at night" ~/Screenshots

# pipe results anywhere
fdv -0 --threshold 0.2 "dog playing fetch" ~/Photos | xargs -0 cp -t /tmp/keep/
```

Useful flags for vision mode: `--threshold` (minimum similarity, 0–1),
`--max-results`, `--stats` (show scores), and `--serve` (persistent query mode).

### How many results a search shows

| Search | `--threshold` not given | `--max-results` not given |
|---|---|---|
| text query | no threshold, results are only ranked | best 20 (all, if `--threshold` is given) |
| `--similar image.jpg` | 0.85 | all |

Text and image vectors are never very close: in a test with 110 screenshots and
three queries, the best score per query was 0.31, 0.25 and 0.14. No fixed
threshold fits every collection, so a text query is ranked, not filtered. Look
at the scores with `--stats` before you choose a `--threshold` of your own.
`--threshold 0` or `--max-results 0` shows every image.

A text query with `-x` needs a `--threshold` or `--max-results` that you give.
Without one, fdv runs no command and exits with code 1, because the best 20
images can include poor matches.

### Environment variables

| Variable | Purpose |
|---|---|
| `FDV_CACHE_DIR` | Where models + embedding DB are stored (default: `~/.cache/fdv`) |
| `FDV_ORT_LIB_DIR` | Runtime search path for `libonnxruntime.so` |
| `FDV_MODEL_INT8` | Use the quantized INT8 model variant |

## How it works

```
 query text                      image files
     │                               │
     ▼                               ▼
┌─────────────┐              ┌──────────────┐
│  tokenizer  │              │ preprocessor │
│ (byte-BPE)  │              │ resize/norm  │
└──────┬──────┘              └──────┬───────┘
       ▼                            ▼
┌─────────────────────────────────────────┐
│   MobileCLIP-S0 encoders (ONNX Runtime) │
│   text → 512-d vec   image → 512-d vec  │
└───────────────────────┬─────────────────┘
                        ▼
              cosine similarity ranking
        (image vectors cached in SQLite)
```

The tokenizer pipeline mirrors HuggingFace exactly: lowercase + whitespace
collapse → CLIP regex pre-tokenization (contractions, letter runs, single
digits, punctuation) → `bytes_to_unicode` byte mapping → `</w>` suffix on the
last byte token → greedy lowest-rank BPE merging → vocab lookup, wrapped in
`<|startoftext|>` / `<|endoftext|>`.

## Project structure

```
fdv/
├── src/
│   ├── inference/     tokenizer, ONNX engine, preprocessor, model download
│   ├── db/            SQLite vector store
│   ├── filter/        size / time / exif / heuristic filters
│   ├── exec/          -x / -X command execution
│   └── ...            cli, config, walk, ignore, sanitize, output, hardware
├── include/           public headers (mirrors src/)
├── tests/             unit + smoke tests (CTest)
├── CMakeLists.txt
└── LICENSE            AGPL-3.0
```

## License

Copyright (C) 2026 fdv contributors.

This program is **free software: you can redistribute it and/or modify it under
the terms of the GNU Affero General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version** (see [LICENSE](LICENSE)).

In plain language:

- You may use, study, share, and improve fdv.
- If you **build something on top of fdv or modify it**, you must release your
  version's complete source code under AGPL-3.0 as well.
- If you **offer fdv as a network service**, you must also offer its source
  code to the users of that service.
- Embeddings you compute and images you search are yours — the license covers
  the fdv code, not your data.

### Third-party components

| Component | License |
|---|---|
| [CLI11](https://github.com/CLIUtils/CLI11) | BSD-3-Clause |
| [stb_image](https://github.com/nothings/stb) | Public domain / MIT |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT |
| [MobileCLIP-S0](https://github.com/apple/ml-mobileclip) weights | Apple ML Research license |
