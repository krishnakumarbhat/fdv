// filter/exif.cpp — Zero-decode header inspection for image magic, dimensions
// and EXIF datetime. Reads at most 2 KiB; never decompresses pixels.
#include "filter/exif.hpp"

#include <cstring>
#include <fstream>
#include <vector>

namespace fdv {

namespace {

// Read the first `limit` bytes of a file.
std::vector<unsigned char> read_head(const std::string& path, size_t limit) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  std::vector<unsigned char> buf(limit);
  f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(limit));
  buf.resize(static_cast<size_t>(f.gcount()));
  return buf;
}

uint16_t be16(const unsigned char* p) { return static_cast<uint16_t>((p[0] << 8) | p[1]); }
uint32_t be32(const unsigned char* p) {
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | p[3];
}

// Scan JPEG markers for an SOFn segment to get dimensions.
bool jpeg_dims(const std::vector<unsigned char>& h, ImageInfo& info) {
  if (h.size() < 4) return false;
  size_t i = 2;
  while (i + 4 <= h.size()) {
    if (h[i] != 0xFF) { i++; continue; }
    unsigned char m = h[i + 1];
    if (m == 0xD8 || m == 0xFF || (m >= 0xD0 && m <= 0xD7)) {  // fill/stuff markers
      i += 2;
      continue;
    }
    if (m == 0xDA) break;  // SOS: scan data, stop.
    if (i + 4 > h.size()) break;
    size_t len = static_cast<size_t>(be16(&h[i + 2]));
    if (len < 2) break;
    if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
      if (i + 9 <= h.size()) {
        info.height = be16(&h[i + 5]);
        info.width = be16(&h[i + 7]);
        return true;
      }
      return false;
    }
    i += 2 + len;
  }
  return false;
}

// Extract DateTimeOriginal / DateTime from JPEG APP1 Exif block (TIFF layout).
void jpeg_exif_date(const std::vector<unsigned char>& h, ImageInfo& info) {
  if (h.size() < 4 || h[0] != 0xFF || h[1] != 0xE1) return;
  size_t off = 4;
  if (off + 6 > h.size() || std::memcmp(&h[off], "Exif\0\0", 6) != 0) return;
  off += 6;
  bool little = false;
  if (off + 4 > h.size()) return;
  if (h[off] == 'I' && h[off + 1] == 'I') little = true;
  else if (h[off] == 'M' && h[off + 1] == 'M') little = false;
  else return;
  off += 4;
  if (off + 4 > h.size()) return;
  uint32_t ifd0_off = little
      ? (static_cast<uint32_t>(h[off]) | (static_cast<uint32_t>(h[off + 1]) << 8) |
         (static_cast<uint32_t>(h[off + 2]) << 16) | (static_cast<uint32_t>(h[off + 3]) << 24))
      : be32(&h[off]);
  // Exif IFD pointer (0x8769) lives inside IFD0's entries.
  size_t ifd0 = off + ifd0_off;
  if (ifd0 + 2 > h.size()) return;
  uint16_t n = little ? static_cast<uint16_t>(h[ifd0] | (h[ifd0 + 1] << 8)) : be16(&h[ifd0]);
  auto read16 = [&](size_t o) {
    return little ? static_cast<uint16_t>(h[o] | (h[o + 1] << 8)) : be16(&h[o]);
  };
  auto read32 = [&](size_t o) {
    return little
        ? (static_cast<uint32_t>(h[o]) | (static_cast<uint32_t>(h[o + 1]) << 8) |
           (static_cast<uint32_t>(h[o + 2]) << 16) | (static_cast<uint32_t>(h[o + 3]) << 24))
        : be32(&h[o]);
  };
  size_t entry = ifd0 + 2;
  for (uint16_t i = 0; i < n && entry + 12 <= h.size(); i++, entry += 12) {
    uint16_t tag = read16(entry);
    if (tag == 0x0112) info.has_exif_orientation = true;
    if (tag == 0x8769) {  // Exif sub-IFD
      uint32_t sub = read32(entry + 8);
      size_t sub0 = off + sub;
      if (sub0 + 2 > h.size()) continue;
      uint16_t m = read16(sub0);
      size_t e = sub0 + 2;
      for (uint16_t k = 0; k < m && e + 12 <= h.size(); k++, e += 12) {
        uint16_t t2 = read16(e);
        if (t2 == 0x9003 || t2 == 0x9004 || t2 == 0x0132) {  // DateTimeOriginal / DateTimeDigitized / DateTime
          uint32_t val_off = read32(e + 8);
          size_t src = sub0 + val_off;
          if (src + 19 <= h.size()) {
            std::string dt(reinterpret_cast<const char*>(&h[src]), 19);
            // "YYYY:MM:DD HH:MM:SS\0"
            if (dt.size() == 19 && dt[4] == ':' && dt[7] == ':') {
              info.exif_datetime = dt;
              return;
            }
          }
        }
      }
    }
  }
}

}  // namespace

ImageInfo inspect_image_header(const std::string& path) {
  ImageInfo info;
  auto h = read_head(path, 2048);
  if (h.size() < 4) return info;
  // PNG
  if (h[0] == 0x89 && h[1] == 'P' && h[2] == 'N' && h[3] == 'G') {
    info.kind = ImageKind::Png;
    if (h.size() >= 24 && h[12] == 'I' && h[13] == 'H' && h[14] == 'D' && h[15] == 'R') {
      info.width = static_cast<int>(be32(&h[16]));
      info.height = static_cast<int>(be32(&h[20]));
    }
    return info;
  }
  // JPEG
  if (h[0] == 0xFF && h[1] == 0xD8 && h[2] == 0xFF) {
    info.kind = ImageKind::Jpeg;
    jpeg_dims(h, info);
    jpeg_exif_date(h, info);
    return info;
  }
  // WebP: RIFF....WEBP
  if (h.size() >= 12 && std::memcmp(h.data(), "RIFF", 4) == 0 &&
      std::memcmp(h.data() + 8, "WEBP", 4) == 0) {
    info.kind = ImageKind::Webp;
    if (h.size() >= 30 && std::memcmp(h.data() + 12, "VP8 ", 4) == 0) {
      // VP8 lossy: 3-byte frame tag then 14-bit dimensions.
      info.width = static_cast<int>((h[26] | (h[27] << 8)) & 0x3FFF);
      info.height = static_cast<int>((h[28] | (h[29] << 8)) & 0x3FFF);
    } else if (h.size() >= 30 && std::memcmp(h.data() + 12, "VP8L", 4) == 0) {
      // VP8L lossless: 1-byte signature 0x2F then 14-bit little-endian dims.
      uint32_t b = (h[21] << 24) | (h[20] << 16) | (h[19] << 8) | h[18];
      info.width = static_cast<int>((b & 0x3FFF) + 1);
      info.height = static_cast<int>(((b >> 14) & 0x3FFF) + 1);
    } else if (h.size() >= 30 && std::memcmp(h.data() + 12, "VP8X", 4) == 0) {
      // VP8X extended: 24-bit dims at bytes 24-29.
      uint32_t w = (h[24] | (h[25] << 8) | (h[26] << 16)) + 1;
      uint32_t hh = (h[27] | (h[28] << 8) | (h[29] << 16)) + 1;
      info.width = static_cast<int>(w);
      info.height = static_cast<int>(hh);
    }
    return info;
  }
  // GIF
  if (h[0] == 'G' && h[1] == 'I' && h[2] == 'F' && h[3] == '8') {
    info.kind = ImageKind::Gif;
    info.width = static_cast<int>(h[6] | (h[7] << 8));
    info.height = static_cast<int>(h[8] | (h[9] << 8));
    return info;
  }
  // BMP
  if (h[0] == 'B' && h[1] == 'M') {
    info.kind = ImageKind::Bmp;
    if (h.size() >= 26) {
      info.width = static_cast<int>(be32(&h[18]));
      info.height = static_cast<int>(be32(&h[22]));
    }
    return info;
  }
  return info;
}

bool is_image_magic(const ImageInfo& info) {
  return info.kind == ImageKind::Jpeg || info.kind == ImageKind::Png ||
         info.kind == ImageKind::Webp || info.kind == ImageKind::Gif ||
         info.kind == ImageKind::Bmp;
}

}  // namespace fdv