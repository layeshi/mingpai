#pragma once
#include <string>
#include <string_view>

namespace mingju {
    // One complete, versioned player snapshot. No table state is retained.
    std::string analyze(std::string_view snapshot);
}
