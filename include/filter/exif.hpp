// filter/exif.hpp — Zero-decode image header inspection: magic-byte detection,
// dimension parsing from JPEG SOF / PNG IHDR / WebP headers, and EXIF datetime.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace fdv {

enum class ImageKind { NotImage, Jpeg, Png, Webp, Gif, Bmp, Other };

struct ImageInfo {
  ImageKind kind = ImageKind::NotImage;
  int width = 0;
  int height = 0;
  std::optional<std::string> exif_datetime;  // "YYYY:MM:DD HH:MM:SS" if present
  bool has_exif_orientation = false;
};

// Reads at most the first 2 KiB of the file and extracts header metadata
// without decoding the full pixel bitmap.
ImageInfo inspect_image_header(const std::string& path);

// Returns true if the file's magic bytes identify a common image format.
bool is_image_magic(const ImageInfo& info);

}  // namespace fdv