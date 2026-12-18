#include <sched.h>
#include <fstream>
#include <iostream>
#include <set>
#include <string>

int main() {
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return 1;
    std::set<std::string> seen;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu)
                           + "/topology/thread_siblings_list");
        std::string siblings;
        if (!(file >> siblings)) return 1;
        if (seen.insert(siblings).second)
            std::cout << (seen.size() == 1 ? "" : " ") << cpu;
    }
    std::cout << '\n';
    return seen.empty() ? 1 : 0;
}
