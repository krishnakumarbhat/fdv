// cli.hpp — CLI11 argument definitions mirroring fd(1) + fdv vision flags.
#pragma once

#include "config.hpp"

namespace fdv {

// Populates a CLI11 App with fd-compatible options. Returns the parsed config
// (already translated from raw CLI11 values).
RuntimeConfig parse_cli(int argc, char** argv);

// Renders the --help text.
int print_help();

}  // namespace fdv