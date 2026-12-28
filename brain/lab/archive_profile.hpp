#pragma once
#include "regional.hpp"
// Only the original B13/B14 sample generators need a legacy reproduction mode.
inline mingju::regional::Changsha archiveProfile(int &argc, char **argv) {
    if (argc > 1 && std::string(argv[argc - 1]) == "--cs-v1") {
        --argc;
        return mingju::regional::Changsha::Legacy;
    }
    return mingju::regional::Changsha::Gold;
}
