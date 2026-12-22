#include "mingju.hpp"
#include <iostream>
#include <iterator>

int main() {
    std::string snapshot(std::istreambuf_iterator<char>(std::cin), {});
    auto result = mingju::analyze(snapshot);
    std::cout << result;
    if (result.empty() || result.back() != '\n') std::cout << '\n';
    return result.rfind("error ", 0) == 0 ? 1 : 0;
}
