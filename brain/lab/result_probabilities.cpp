#include "../src/b15_results.hpp"
#include <iostream>
#include <iomanip>
int main() {
    namespace expert = mingju::regional::balance::experts;
    expert::Input x{};
    std::cout << std::setprecision(9);
    while (std::cin.read(reinterpret_cast<char *>(x.data()), sizeof(x))) {
        for (float p : expert::forecastResult(x))
            std::cout << p << " ";
        std::cout << "\n";
    }
    return std::cin.eof() && !std::cin.gcount() ? 0 : 2;
}
