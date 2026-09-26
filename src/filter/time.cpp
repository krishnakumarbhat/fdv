// filter/time.cpp — Relative-period and absolute datetime mtime filters.
#include "filter/time.hpp"

#include <cctype>
#include <cstdlib>

namespace fdv {

std::optional<long> parse_period_seconds(const std::string& s) {
  if (s.empty()) return std::nullopt;
  // Pure digits with optional unit suffix.
  size_t i = 0;
  long val = 0;
  bool has_digit = false;
  while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
    val = val * 10 + (s[i] - '0');
    has_digit = true;
    i++;
  }
  if (!has_digit) return std::nullopt;
  std::string unit = s.substr(i);
  // Normalize: strip whitespace, lowercase.
  for (auto& c : unit) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  long mult;
  if (unit.empty() || unit == "s" || unit == "sec" || unit == "secs" || unit == "second" || unit == "seconds") {
    mult = 1;
  } else if (unit == "m" || unit == "min" || unit == "mins" || unit == "minute" || unit == "minutes") {
    mult = 60;
  } else if (unit == "h" || unit == "hr" || unit == "hour" || unit == "hours") {
    mult = 3600;
  } else if (unit == "d" || unit == "day" || unit == "days") {
    mult = 86400;
  } else if (unit == "w" || unit == "week" || unit == "weeks") {
    mult = 7 * 86400;
  } else if (unit == "mo" || unit == "month" || unit == "months") {
    mult = 30 * 86400;
  } else if (unit == "y" || unit == "year" || unit == "years") {
    mult = 365 * 86400;
  } else {
    return std::nullopt;
  }
  return val * mult;
}

std::optional<std::time_t> parse_absolute_time(const std::string& s) {
  // Accept "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SS" or with space.
  struct tm t{};
  t.tm_isdst = -1;
  std::string c = s;
  for (auto& ch : c) if (ch == 'T') ch = ' ';
  const char* r = strptime(c.c_str(), "%Y-%m-%d %H:%M:%S", &t);
  if (!r || *r != '\0') {
    r = strptime(c.c_str(), "%Y-%m-%d", &t);
    if (!r || *r != '\0') return std::nullopt;
    t.tm_hour = 0; t.tm_min = 0; t.tm_sec = 0;
  }
  return std::mktime(&t);
}

bool within_period(const std::string& spec, std::time_t mtime, std::time_t now) {
  auto secs = parse_period_seconds(spec);
  if (!secs) return false;
  return mtime >= now - *secs;
}

bool before_period(const std::string& spec, std::time_t mtime, std::time_t now) {
  auto secs = parse_period_seconds(spec);
  if (!secs) return false;
  return mtime < now - *secs;
}

bool after_absolute(const std::string& spec, std::time_t mtime) {
  auto t = parse_absolute_time(spec);
  if (!t) return false;
  return mtime >= *t;
}

bool before_absolute(const std::string& spec, std::time_t mtime) {
  auto t = parse_absolute_time(spec);
  if (!t) return false;
  return mtime <= *t;
}

}  // namespace fdv