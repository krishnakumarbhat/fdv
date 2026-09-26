# Contributing to fdv

Thanks for your interest in improving fdv! This document covers the dev
setup, the conventions used in the codebase, and what to expect from a PR.

By submitting a pull request you agree that your contribution is licensed
under the **GNU AGPL-3.0** (same as the project — see [LICENSE](LICENSE)).

## Development setup

```bash
git clone https://github.com/krishnakumarbhat/fdv.git
cd fdv

# System onnxruntime is easiest for development.
# Debian/Ubuntu: sudo apt install libonnxruntime-dev libsqlite3-dev libcurl4-openssl-dev
cmake -B build -DCMAKE_BUILD_TYPE=Debug -DFDV_SYSTEM_ONNXRUNTIME=ON
cmake --build build -j

ctest --test-dir build --output-on-failure
```

The first `fdv` run downloads MobileCLIP-S0 into `FDV_CACHE_DIR`
(default `~/.cache/fdv`) — no models live in the repo.

## Code conventions

These keep the codebase reviewable. PRs that ignore them will be asked to fix.

1. **Strict typing** — no naked `new`/`delete`; use RAII and smart pointers.
   Public APIs take `std::string_view`/`span`-style views where possible.
2. **SRP** — one class per file, files named after the class. No god utilities.
3. **Absolute includes only** — `#include "inference/tokenizer.hpp"` (from
   `include/`), never `../relative.h`.
4. **Every function documents Purpose / Inputs / Outputs** in a doc comment.
5. **Concurrency** is `std::async`/thread-pool based; I/O parallelism only.
6. **No secrets, no telemetry, no network calls** except the documented
   first-run model download.
7. **Comments are prose, not history** — no "changed X on date Y" noise.

### Tokenizer rules (the tricky part)

`src/inference/tokenizer.cpp` must stay byte-for-byte compatible with
HuggingFace's `CLIPTokenizerFast`. If you touch it:

```bash
python3 - <<'EOF'
from transformers import CLIPTokenizerFast
t = CLIPTokenizerFast.from_pretrained("Xenova/mobileclip_s0")
for p in ["sunset over snowy mountains", "café au lait", "hello, world!",
          "qatar world cup 2022", "don't stop"]:
    print(p, t(p).input_ids)
EOF
```

…and make the C++ side print identical ids before opening your PR.

## Tests

- New logic → at least one test in `tests/test_main.cpp` (assert-based, no
  framework).
- Bug fixes → add a regression test that fails without the fix.
- Run the full suite before pushing: `ctest --test-dir build`.

## Submitting a pull request

1. Fork, create a feature branch (`feat/semantic-rerank`, `fix/bpe-tiebreak`).
2. Keep the diff minimal — deletion over addition, boring over clever.
3. Verify:
   - [ ] `cmake --build build -j` clean, `-Wall -Wextra -Wpedantic` quiet
   - [ ] `ctest --test-dir build` green
   - [ ] no binaries/models/datasets committed (`.gitignore` enforces most of it)
   - [ ] commit messages in imperative mood ("fix BPE rank tie-break", not "fixed")
4. Describe *what* changed, *why*, and how you verified it.

## Reporting bugs

Open an issue with:

- fdv version (`fdv --version`)
- OS, CPU/GPU, how ONNX Runtime was provided
- exact command + output (redact paths if needed)
- whether the model download completed

## Scope notes

- Performance patches need before/after numbers.
- GPU paths: CI can't exercise every EP combo — say which hardware you tested
  (CUDA/TensorRT versions) in the PR body.
