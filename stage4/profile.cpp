#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

using std::string;

// Instrument a build copy, keeping the two standalone reference sources intact.
int main() try {
    string src((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    auto replace = [&](const string& text, const string& value, int count) {
        size_t pos = 0;
        while ((pos = src.find(text, pos)) != string::npos) {
            src.replace(pos, text.size(), value);
            pos += value.size();
            --count;
        }
        if (count != 0) throw std::runtime_error("Unexpected source near " + text);
    };
    auto before = [&](const string& text, const string& code) {
        replace(text, code + text, 1);
    };

    before("struct Options", R"(static double dot_time, stencil, residual, prec, update, direction;
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}
)");
    before("    const double bnorm=", "    auto phase=Clock::now();\n");
    before("    const double denominator=", "    dot_time+=since(phase);\n");
    before("double rho=s.precondition", "phase=Clock::now();\n        ");
    before("out.relative_residual=bnorm", "prec+=since(phase);\n        ");
    before("const double curvature=s.apply_dot", "phase=Clock::now();\n        ");
    before("if(!(curvature", "stencil+=since(phase);\n        ");
    before("double step2=0", "phase=Clock::now();\n        ");
    before("out.step=std::sqrt", "update+=since(phase);\n        ");
    before("const double next_rho=", "phase=Clock::now();\n        ");
    replace("beta=next_rho/rho;", "beta=next_rho/rho;\n        prec+=since(phase);\n        phase=Clock::now();", 1);
    before("rho=next_rho;", "direction+=since(phase);\n        ");
    replace("s.residual_norm(out.t,r)", "true_norm()", 3);
    replace("rho=s.precondition(r,z,&p);", "restart_direction();", 2);
    before("    for(int iteration=", R"(    auto true_norm=[&]() {
        auto begin=Clock::now();
        double result=s.residual_norm(out.t,r);
        residual+=since(begin);
        return result;
    };
    auto restart_direction=[&]() {
        auto begin=Clock::now();
        rho=s.precondition(r,z,&p);
        prec+=since(begin);
    };
)");
    before("    const auto args=arguments", "    const auto wall=Clock::now();\n");
    before("    System system(args.grid", "    const double init=since(wall);\n");
    before("    double minw=", "    const auto finish=Clock::now();\n");
    before(R"(        <<",\"converged\":")", R"(        <<",\"initialization_seconds\":"<<init<<",\"finalize_seconds\":"<<since(finish)
        <<",\"wall_seconds\":"<<since(wall)<<",\"dot_seconds\":"<<dot_time
        <<",\"stencil_seconds\":"<<stencil<<",\"precondition_seconds\":"<<prec
        <<",\"update_seconds\":"<<update<<",\"direction_seconds\":"<<direction
        <<",\"residual_seconds\":"<<residual
        <<",\"h2d_seconds\":0,\"d2h_seconds\":0,\"halo_seconds\":0,\"collective_seconds\":0"
)");
    std::cout << src;
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
