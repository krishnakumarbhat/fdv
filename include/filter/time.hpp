// filter/time.hpp — mtime filtering: relative periods (2d, 5h, 30min) and
// absolute ISO-8601 dates for --changed-within/--changed-before/--after/--before.
#pragma once

#include <ctime>
#include <optional>
#include <string>

namespace fdv {

// Parses a relative period ("2d", "5h", "30min", "90s") into seconds.
std::optional<long> parse_period_seconds(const std::string& s);

// Parses an absolute datetime (ISO 8601: "2024-01-01" or "2024-01-01T12:00:00").
std::optional<std::time_t> parse_absolute_time(const std::string& s);

// Returns true if mtime passes the "changed within period" filter.
bool within_period(const std::string& spec, std::time_t mtime, std::time_t now);

// Returns true if mtime passes the "changed before period" filter.
bool before_period(const std::string& spec, std::time_t mtime, std::time_t now);

// Returns true if mtime >= after_time (absolute).
bool after_absolute(const std::string& spec, std::time_t mtime);

// Returns true if mtime <= before_time (absolute).
bool before_absolute(const std::string& spec, std::time_t mtime);

}  // namespace fdv