# Changelog

## 0.1.1 (not released yet)

### Changed

- A text query without `--threshold` now shows the best 20 images. The old
  default threshold of 0.85 is far above real text-to-image scores (about 0.3
  at best), so nothing was ever found. `--similar` keeps 0.85, and a
  `--threshold` or `--max-results` that you give works as before.
- A text query with `-x` but without `--threshold` or `--max-results` stops with
  exit code 1 and runs no command. Before, it found nothing, so nothing ran; the
  new best 20 can include poor matches. `--similar` and file listings are as
  before.

### Fixed

- Images could be missing from the results at random, because decoder threads
  overwrote each other's "decoded" marks.
- `-x` in a search by meaning ran the command on every scored image, also on
  those below the threshold that were not printed. It now runs on the printed
  results only.
- Memory use no longer grows with the number of new images. Images are decoded
  64 at a time; before, 10,000 new photos needed about 8 GB.
