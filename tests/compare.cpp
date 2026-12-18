#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

struct Node {
    int i, j, inside;
    double x, y, w, t;
};

Node read_node(std::istream& input) {
    std::string line;
    if (!std::getline(input, line)) throw std::runtime_error("Missing node");
    if (std::count(line.begin(), line.end(), ',') != 6)
        throw std::runtime_error("Invalid column count");
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    Node v;
    if (!(row >> v.i >> v.j >> v.x >> v.y >> v.w >> v.t >> v.inside)
        || !(row >> std::ws).eof() || !std::isfinite(v.w) || !std::isfinite(v.t))
        throw std::runtime_error("Invalid node");
    return v;
}

int main(int argc, char** argv) try {
    if (argc != 5) throw std::runtime_error("Usage: compare M N reference.csv actual.csv");
    const int m = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (m < 1 || n < 1) throw std::runtime_error("Invalid grid");
    std::ifstream ref(argv[3]), actual(argv[4]);
    std::string line;
    for (auto file : {&ref, &actual})
        if (!std::getline(*file, line) || line != "i,j,x,y,w,t,inside")
            throw std::runtime_error("Invalid solution header");

    double error = 0;
    for (int j = 0; j <= n; ++j) for (int i = 0; i <= m; ++i) {
        const Node a = read_node(ref), b = read_node(actual);
        if (a.i != i || a.j != j || b.i != i || b.j != j ||
            a.x != b.x || a.y != b.y || a.inside != b.inside)
            throw std::runtime_error("Mismatched nodes");
        error = std::max(error, std::max(std::abs(a.w-b.w), std::abs(a.t-b.t)));
    }
    if (std::getline(ref, line) || std::getline(actual, line))
        throw std::runtime_error("Unexpected extra nodes");
    std::cout << argv[4] << " max_error=" << error << '\n';
    return error < 2e-10 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
