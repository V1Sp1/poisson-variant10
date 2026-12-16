// Variant 10, assignment items 1-3. Standalone C++11 program.
// g++ -O3 -std=c++11 -fopenmp poisson_omp.cpp -o poisson_omp

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

namespace task10 {

// C++11 equivalent of std::clamp (introduced in C++17).
template<class T>
inline T clamp_value(T value, T low, T high) {
    return value < low ? low : (high < value ? high : value);
}

constexpr double pi = 3.1415926535897932384626433832795;

struct Grid {
    int m = 80, n = 80;
    double ax = -1.1, bx = 1.1, ay = -0.55, by = 0.55;
    double hx() const { return (bx - ax) / m; }
    double hy() const { return (by - ay) / n; }
    double epsilon() const { return std::pow(std::max(hx(), hy()), 2); }
    double x(int i) const { return ax + i * hx(); }
    double y(int j) const { return ay + j * hy(); }
    void validate() const {
        if (m < 3 || n < 3 || !std::isfinite(ax) || !std::isfinite(bx) ||
            !std::isfinite(ay) || !std::isfinite(by) ||
            !(ax < -1 && bx > 1 && ay < -0.5 && by > 0.5))
            throw std::invalid_argument("M,N >= 3; rectangle must strictly contain the ellipse");
        const long long count = static_cast<long long>(m - 1) * (n - 1);
        if (count > std::numeric_limits<int>::max() / 2)
            throw std::invalid_argument("Grid exceeds supported node count");
    }
};

inline double background(double x, double y) { return std::sin(x + y); }
inline bool inside(double x, double y) { return x*x + 4*y*y < 1; }

// Integral of sqrt(1-x*x), x in [0,1].
inline long double circular_primitive(long double x) {
    x = clamp_value(x, 0.0L, 1.0L);
    return 0.5L * (x * std::sqrt(std::max(0.0L, 1-x*x)) + std::asin(x));
}

// Signed area in the ellipse between the coordinate axes and (x,y).
inline long double ellipse_prefix(long double x, long double y) {
    const long double a = std::min(std::abs(x), 1.0L);
    const long double b = std::min(std::abs(2*y), 1.0L);
    const long double t = std::sqrt(std::max(0.0L, 1-b*b));
    const long double quadrant = a <= t ? a*b : b*t + circular_primitive(a) - circular_primitive(t);
    return std::copysign(1.0, x) * std::copysign(1.0, y) * 0.5 * quadrant;
}

inline double ellipse_area(double xl, double xr, double yl, double yr) {
    if (!(xl < xr && yl < yr)) return 0;
    const double farx = std::max(std::abs(xl), std::abs(xr));
    const double fary = std::max(std::abs(yl), std::abs(yr));
    const double full = (xr-xl)*(yr-yl);
    if (farx*farx + 4*fary*fary <= 1) return full;
    const double nearx = xl > 0 ? xl : (xr < 0 ? xr : 0);
    const double neary = yl > 0 ? yl : (yr < 0 ? yr : 0);
    if (nearx*nearx + 4*neary*neary >= 1) return 0;
    const double area=double(ellipse_prefix(xr, yr) - ellipse_prefix(xl, yr)
                      - ellipse_prefix(xr, yl) + ellipse_prefix(xl, yl));
    return clamp_value(area, 0.0, full);
}

inline double ellipse_fraction(double x,double y,double hx,double hy) {
    const double farx=std::abs(x)+hx/2, fary=std::abs(y)+hy/2;
    if(farx*farx+4*fary*fary<=1) return 1;
    const double nearx=std::max(0.0,std::abs(x)-hx/2), neary=std::max(0.0,std::abs(y)-hy/2);
    if(nearx*nearx+4*neary*neary>=1) return 0;
    return clamp_value(ellipse_area(x-hx/2,x+hx/2,y-hy/2,y+hy/2)/(hx*hy),0.0,1.0);
}

// One shared-memory mesh, including the same fixed zero slots as the
// reference solver. No process decomposition or communication is needed.
struct Mesh {
    int nx, ny, stride;
    explicit Mesh(const Grid& grid) : nx(grid.m), ny(grid.n), stride(nx+2) {}
    std::size_t index(int i, int j) const { return std::size_t(j)*stride+i; }
    std::size_t storage() const { return std::size_t(nx+2)*(ny+2); }
};

struct System {
    const Grid& g;
    const Mesh& d;
    const double a, c;
    std::vector<double> diagonal, b, fraction;
    System(const Grid& grid, const Mesh& mesh, bool manufactured=false)
        : g(grid), d(mesh), a(1/(grid.hx()*grid.hx())),
          c(1/(grid.hy()*grid.hy())), diagonal(d.storage()),
          b(d.storage()), fraction(d.storage()) {
        const double hx=g.hx(), hy=g.hy();
        const double penalty=1/std::pow(g.epsilon(),2);
        const double lap=4*std::pow(std::sin(hx/2),2)*a
                        +4*std::pow(std::sin(hy/2),2)*c;
#pragma omp parallel for collapse(2) schedule(static)
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const std::size_t k=d.index(i,j);
            if(i==g.m || j==g.n) { diagonal[k]=1; continue; }
            const double x=g.x(i), y=g.y(j);
            fraction[k]=clamp_value(ellipse_fraction(x,y,hx,hy),0.0,1.0);
            diagonal[k]=2*a+2*c+(1-fraction[k])*penalty;
            double f=1;
            if(manufactured) {
                double qx=x, qy=y;
                if(!inside(qx,qy)) {
                    qx=clamp_value(0.0,x-hx/2,x+hx/2);
                    qy=clamp_value(0.0,y-hy/2,y+hy/2);
                }
                f=1+2*background(qx,qy);
            }
            b[k]=fraction[k]*f-lap*background(x,y);
        }
    }

    double at(const std::vector<double>& v, std::size_t k) const {
        return diagonal[k]*v[k]-a*(v[k-1]+v[k+1])
               -c*(v[k-d.stride]+v[k+d.stride]);
    }

    double dot(const std::vector<double>& x, const std::vector<double>& y) const {
        double value=0;
#pragma omp parallel for collapse(2) reduction(+:value) schedule(static)
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const std::size_t k=d.index(i,j);
            value+=x[k]*y[k];
        }
        return value;
    }

    // Compute A*p and (A*p,p) in one pass and one OpenMP region.
    double apply_dot(const std::vector<double>& p, std::vector<double>& ap) const {
        double value=0;
#pragma omp parallel for collapse(2) reduction(+:value) schedule(static)
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const std::size_t k=d.index(i,j);
            if(i==g.m || j==g.n) { ap[k]=0; continue; }
            ap[k]=at(p,k);
            value+=ap[k]*p[k];
        }
        return value;
    }

    // Recompute the TRUE residual b-A*t; do not use a recursive estimate.
    double residual_norm(const std::vector<double>& t, std::vector<double>& r) const {
        double value=0;
#pragma omp parallel for collapse(2) reduction(+:value) schedule(static)
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const std::size_t k=d.index(i,j);
            if(i==g.m || j==g.n) { r[k]=0; continue; }
            r[k]=b[k]-at(t,k);
            value+=r[k]*r[k];
        }
        return std::sqrt(value);
    }

    // Jacobi preconditioning and its dot product share a pass. On a restart
    // also initialize p, avoiding a separate vector copy and parallel region.
    double precondition(const std::vector<double>& r, std::vector<double>& z,
                        std::vector<double>* p=nullptr) const {
        double value=0;
#pragma omp parallel for collapse(2) reduction(+:value) schedule(static)
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const std::size_t k=d.index(i,j);
            z[k]=r[k]/diagonal[k];
            if(p) (*p)[k]=z[k];
            value+=z[k]*r[k];
        }
        return value;
    }
};

struct Options { double delta=1e-9, rtol=1e-9; int max_iterations=0; };
struct History { int iteration; double step, relative_residual, energy; };
struct Solution {
    std::vector<double> t;
    std::vector<History> history;
    int iterations=0, restarts=0;
    double step=0, relative_residual=0, energy=0, seconds=0;
    bool converged=false;
};

inline Solution solve(const System& s, const Options& options, bool record_history=false) {
    const Mesh& d=s.d;
    const auto start=std::chrono::steady_clock::now();
    const int cap=int(static_cast<long long>(s.g.m-1)*(s.g.n-1));
    const int limit=options.max_iterations>0 ? std::min(options.max_iterations,cap) : cap;
    Solution out;
    out.t.assign(d.storage(),0);
    std::vector<double> r=s.b, z(d.storage()), p(d.storage()), ap(d.storage());
    const double area=s.g.hx()*s.g.hy();
    const double bnorm=std::sqrt(s.dot(s.b,s.b));
    const double denominator=bnorm>0 ? bnorm : 1;
    double rho=s.precondition(r,z,&p), previous_energy=0;
    out.relative_residual=bnorm>0 ? 1 : 0;
    if(record_history) out.history.push_back({0,0,out.relative_residual,0});
    if(bnorm==0) { out.converged=true; return out; }
    for(int iteration=1;iteration<=limit;++iteration) {
        const double curvature=s.apply_dot(p,ap);
        if(!(curvature>0) || !std::isfinite(curvature) || !(rho>0))
            throw std::runtime_error("PCG breakdown: nonpositive curvature or rho");
        const double alpha=rho/curvature;
        double step2=0, residual2=0, energy_sum=0;
#pragma omp parallel for collapse(2) reduction(+:step2,residual2,energy_sum) schedule(static)
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const std::size_t k=d.index(i,j);
            const double update=alpha*p[k];
            out.t[k]+=update;
            r[k]-=alpha*ap[k];
            step2+=update*update;
            residual2+=r[k]*r[k];
            energy_sum+=(s.b[k]+r[k])*out.t[k];
        }
        out.step=std::sqrt(area*step2);
        out.relative_residual=std::sqrt(residual2)/denominator;
        out.energy=-0.5*area*energy_sum;
        out.iterations=iteration;
        if(!std::isfinite(out.energy) || !std::isfinite(out.relative_residual))
            throw std::runtime_error("PCG generated a nonfinite value");
        const double energy_slack=128*std::numeric_limits<double>::epsilon()
                                  *(1+std::abs(previous_energy));
        if(out.energy>previous_energy+energy_slack) {
            // Preserve the reference rollback and true-residual restart.
#pragma omp parallel for collapse(2) schedule(static)
            for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
                const std::size_t k=d.index(i,j);
                out.t[k]-=alpha*p[k];
            }
            s.residual_norm(out.t,r);
            rho=s.precondition(r,z,&p);
            if(++out.restarts>32) throw std::runtime_error("Too many energy restarts");
            continue;
        }
        previous_energy=out.energy;
        bool restart=false;
        if(out.step<options.delta && out.relative_residual<options.rtol) {
            out.relative_residual=s.residual_norm(out.t,r)/denominator;
            if(out.relative_residual<options.rtol) out.converged=true;
            else { restart=true; ++out.restarts; }
        }
        if(record_history)
            out.history.push_back({iteration,out.step,out.relative_residual,out.energy});
        if(out.converged) break;
        if(restart) { rho=s.precondition(r,z,&p); continue; }
        const double next_rho=s.precondition(r,z), beta=next_rho/rho;
#pragma omp parallel for collapse(2) schedule(static)
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const std::size_t k=d.index(i,j);
            p[k]=z[k]+beta*p[k];
        }
        rho=next_rho;
    }
    out.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    out.relative_residual=s.residual_norm(out.t,r)/denominator;
    return out;
}

inline const char* mode() {
    return "omp";
}

} // namespace task10


#include <iostream>
#include <sstream>

using namespace task10;

struct Arguments {
    Grid grid;
    Options options;
    int threads=0;
    bool manufactured=false, help=false;
    std::string solution, history;
};

int integer(const std::string& text) {
    std::size_t used=0;
    const int result=std::stoi(text,&used);
    if(used!=text.size()) throw std::invalid_argument("Invalid integer: "+text);
    return result;
}
double real(const std::string& text) {
    std::size_t used=0;
    const double result=std::stod(text,&used);
    if(used!=text.size() || !std::isfinite(result)) throw std::invalid_argument("Invalid number: "+text);
    return result;
}
Arguments arguments(int argc,char** argv) {
    Arguments a;
    for(int i=1;i<argc;++i) {
        const std::string key=argv[i];
        if(key=="--help") { a.help=true; continue; }
        if(key=="--manufactured") { a.manufactured=true; continue; }
        if(i+1==argc) throw std::invalid_argument("Missing value for "+key);
        const std::string value=argv[++i];
        if(key=="--M") a.grid.m=integer(value);
        else if(key=="--N") a.grid.n=integer(value);
        else if(key=="--delta") a.options.delta=real(value);
        else if(key=="--rtol") a.options.rtol=real(value);
        else if(key=="--max-iters") a.options.max_iterations=integer(value);
        else if(key=="--threads") a.threads=integer(value);
        else if(key=="--solution") a.solution=value;
        else if(key=="--history") a.history=value;
        else if(key=="--ax") a.grid.ax=real(value);
        else if(key=="--bx") a.grid.bx=real(value);
        else if(key=="--ay") a.grid.ay=real(value);
        else if(key=="--by") a.grid.by=real(value);
        else throw std::invalid_argument("Unknown option: "+key);
    }
    a.grid.validate();
    if(a.options.delta<=0 || a.options.rtol<=0 || a.options.max_iterations<0 || a.threads<0)
        throw std::invalid_argument("Tolerances must be positive; threads and max-iters nonnegative");
    return a;
}

void write_solution(const std::string& path,const std::vector<double>& t,const Grid& g) {
    std::ofstream file(path);
    if(!file) throw std::runtime_error("Cannot open solution output: "+path);
    file<<std::setprecision(17)<<"i,j,x,y,w,t,inside\n";
    for(int j=0;j<=g.n;++j) for(int i=0;i<=g.m;++i) {
        const double x=g.x(i), y=g.y(j);
        const double correction=(i>0 && i<g.m && j>0 && j<g.n) ? t[std::size_t(j)*(g.m+2)+i] : 0;
        file<<i<<','<<j<<','<<x<<','<<y<<','<<background(x,y)+correction<<','<<correction<<','<<inside(x,y)<<'\n';
    }
    if(!file) throw std::runtime_error("Failed to write solution output");
}

int run(int argc,char** argv) {
    const auto args=arguments(argc,argv);
    if(args.help) {
        std::cout<<"Variant 10: -Laplace u=1, u=sin(x+y), x^2+4y^2<1\n"
                 <<"Options: --M 80 --N 80 --delta 1e-9 --rtol 1e-9 --threads 1\n"
                 <<"         --max-iters K --solution solution.csv --history history.csv\n"
                 <<"         --ax -1.1 --bx 1.1 --ay -0.55 --by 0.55 --manufactured\n";
        return 0;
    }
    int threads=1;
    omp_set_dynamic(0);
    if(args.threads) omp_set_num_threads(args.threads);
#pragma omp parallel
    {
#pragma omp single
        threads=omp_get_num_threads();
    }
    Mesh mesh(args.grid);
    const auto start=std::chrono::steady_clock::now();
    System system(args.grid,mesh,args.manufactured);
    const double assembly=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    auto result=solve(system,args.options,!args.history.empty());
    const double total=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    double minw=std::numeric_limits<double>::infinity(), maxw=-minw, integral=0, error2=0, error_max=0;
    double domain_area=0;
    for(int j=1;j<=mesh.ny;++j) for(int i=1;i<=mesh.nx;++i) {
        const auto k=mesh.index(i,j);
        const double x=args.grid.x(i), y=args.grid.y(j);
        domain_area+=system.fraction[k]*args.grid.hx()*args.grid.hy();
        if(!inside(x,y)) continue;
        const double w=background(x,y)+result.t[k];
        minw=std::min(minw,w); maxw=std::max(maxw,w);
        integral+=w*args.grid.hx()*args.grid.hy();
        if(args.manufactured) {
            const double exact=background(x,y)+(1-x*x-4*y*y)/10;
            const double error=w-exact;
            error2+=error*error*args.grid.hx()*args.grid.hy();
            error_max=std::max(error_max,std::abs(error));
        }
    }
    if(!args.solution.empty()) write_solution(args.solution,result.t,args.grid);
    if(!args.history.empty()) {
        std::ofstream file(args.history);
        if(!file) throw std::runtime_error("Cannot open history output");
        file<<std::setprecision(17)<<"iteration,step_norm,relative_residual,shifted_energy\n";
        for(const auto& row:result.history)
            file<<row.iteration<<','<<row.step<<','<<row.relative_residual<<','<<row.energy<<'\n';
        if(!file) throw std::runtime_error("Failed to write history output");
    }
    std::cout<<std::setprecision(17)
        <<"{\"mode\":\""<<mode()<<"\",\"M\":"<<args.grid.m<<",\"N\":"<<args.grid.n
        <<",\"compiler_version\":\""<<__VERSION__<<"\""
        <<",\"processes\":"<<1<<",\"threads\":"<<threads
        <<",\"px\":"<<1<<",\"py\":"<<1
        <<",\"unknowns\":"<<static_cast<long long>(args.grid.m-1)*(args.grid.n-1)
        <<",\"hx\":"<<args.grid.hx()<<",\"hy\":"<<args.grid.hy()<<",\"epsilon\":"<<args.grid.epsilon()
        <<",\"delta\":"<<args.options.delta<<",\"rtol\":"<<args.options.rtol
        <<",\"iterations\":"<<result.iterations<<",\"restarts\":"<<result.restarts
        <<",\"solve_seconds\":"<<result.seconds<<",\"assembly_seconds\":"<<assembly
        <<",\"total_seconds\":"<<total<<",\"step_norm\":"<<result.step
        <<",\"relative_residual\":"<<result.relative_residual
        <<",\"shifted_energy\":"<<result.energy<<",\"area\":"<<domain_area
        <<",\"min_w\":"<<minw<<",\"max_w\":"<<maxw<<",\"integral_w\":"<<integral
        <<",\"manufactured\":"<<(args.manufactured ? "true" : "false")
        <<",\"error_l2\":"<<std::sqrt(error2)<<",\"error_max\":"<<error_max
        <<",\"converged\":"<<(result.converged ? "true" : "false")<<"}\n";
    return result.converged ? 0 : 2;
}

int main(int argc,char** argv) {
    int code=0;
    try { code=run(argc,argv); }
    catch(const std::exception& error) {
        std::cerr<<"Error: "<<error.what()<<'\n';
        code=1;
    }
    return code;
}
