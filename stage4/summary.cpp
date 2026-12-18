#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

using std::string;

struct Mode {
    string name, solver;
    int processes, threads;
};

const Mode modes[] = {
    {"seq", "seq", 1, 1}, {"omp", "omp", 1, 20}, {"mpi", "mpi", 20, 1},
    {"hybrid", "hybrid", 20, 8}, {"gpu1", "mpi_cuda", 1, 1}, {"gpu2", "mpi_cuda", 2, 1}
};

using Record = std::map<string, string>;
using Times = std::map<string, double>;

// The solver writes one flat JSON record per run.
Record read_record(const string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open " + path);
    Record fields;
    string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] != '{') continue;
        if (!fields.empty() || line.back() != '}')
            throw std::runtime_error("Invalid or duplicate record in " + path);
        std::istringstream row(line.substr(1, line.size()-2));
        string key, value;
        while (std::getline(row, key, ':')) {
            if (key.size() < 3 || key.front() != '"' || key.back() != '"' ||
                !std::getline(row, value, ',') || value.empty() ||
                !fields.emplace(key.substr(1,key.size()-2), value).second)
                throw std::runtime_error("Malformed field in " + path);
        }
    }
    if (fields.empty()) throw std::runtime_error("Missing record in " + path);
    return fields;
}

double number(const Record& r, const string& key) {
    const string& text = r.at(key);
    size_t end;
    const double value = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(value))
        throw std::runtime_error("Invalid number for " + key);
    return value;
}

Times check(const Record& r, const Record& ref, const Mode& mode) {
    if (r.at("mode") != "\"" + mode.solver + "\"" ||
        number(r,"processes") != mode.processes || number(r,"threads") != mode.threads)
        throw std::runtime_error("Wrong configuration");
    if (r.at("manufactured") != "false" || r.at("converged") != "true")
        throw std::runtime_error("Expected a converged run of the original problem");
    for (auto k : {"M","N","delta","rtol","epsilon","iterations"})
        if (number(r,k) != number(ref,k))
            throw std::runtime_error(string("Inconsistent ") + k);
    for (auto k : {"step_norm","relative_residual"})
        if (number(r,k) < 0 || number(r,k) >= 1e-9)
            throw std::runtime_error(string("Invalid ") + k);
    for (auto k : {"integral_w","shifted_energy","min_w","max_w"})
        if (std::abs(number(r,k)-number(ref,k)) >= 2e-9)
            throw std::runtime_error(string("Inconsistent ") + k);

    Times times;
    for (const auto& field : r) {
        const string& key = field.first;
        if (key.size() < 8 || key.compare(key.size()-8,8,"_seconds") != 0) continue;
        times[key] = number(r,key);
        if (times[key] < 0) throw std::runtime_error("Negative timer " + key);
    }
    if (times.at("solve_seconds") <= 0 || times.at("solve_seconds") > times.at("wall_seconds"))
        throw std::runtime_error("Invalid solve or wall time");
    return times;
}

Times medians(const string& dir, const Mode& mode, const Record& ref) {
    std::array<Times,4> times;
    for (int i=0; i<4; ++i) {
        const string file = dir + "/" + std::to_string(i) + "-" + mode.name + ".json";
        try {
            times[i] = check(read_record(file),ref,mode);
            if (times[i].size() != times[0].size()) throw std::runtime_error("Timer count changed");
        } catch (const std::exception& e) {
            throw std::runtime_error(file + ": " + e.what());
        }
    }
    Times result;
    for (const auto& field : times[0]) {
        const string& k = field.first;
        double v[] = {times[1].at(k), times[2].at(k), times[3].at(k)};
        std::sort(v,v+3);
        result[k] = v[1];
    }
    return result;
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("Usage: summary times-JOBID");
    const string dir = argv[1];
    const Record ref = read_record(dir + "/1-seq.json");
    std::map<string,Times> rows;
    std::set<string> columns;
    for (const auto& mode : modes) {
        rows[mode.name] = medians(dir,mode,ref);
        for (const auto& field : rows.at(mode.name)) columns.insert(field.first);
    }
    columns.erase("solve_seconds");
    columns.erase("wall_seconds");
    std::cout << std::setprecision(17)
              << "mode,M,N,processes,threads,iterations,solve_seconds,speedup,efficiency,wall_seconds,wall_speedup";
    for (const auto& k : columns) std::cout << ',' << k;
    std::cout << '\n';
    const Times& seq = rows.at("seq");
    for (const auto& mode : modes) {
        const Times& t = rows.at(mode.name);
        const double speedup = seq.at("solve_seconds") / t.at("solve_seconds");
        std::cout << mode.solver << ',' << ref.at("M") << ',' << ref.at("N") << ','
                  << mode.processes << ',' << mode.threads << ',' << ref.at("iterations") << ','
                  << t.at("solve_seconds") << ',' << speedup << ',' << speedup/(mode.processes*mode.threads)
                  << ',' << t.at("wall_seconds") << ',' << seq.at("wall_seconds")/t.at("wall_seconds");
        for (const auto& k : columns) {
            std::cout << ',';
            if (t.count(k)) std::cout << t.at(k);
        }
        std::cout << '\n';
    }
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
