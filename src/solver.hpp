#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace task10 {

using Clock = std::chrono::steady_clock;
inline double elapsed_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

struct Times {
    double stencil=0, dot=0, update=0, precondition=0, direction=0, residual=0;
    double halo=0, collective=0, h2d=0, d2h=0, setup=0, cleanup=0;
};

struct Timer {
    double& seconds;
    Clock::time_point start;
    explicit Timer(double& value): seconds(value), start(Clock::now()) {}
    ~Timer() { seconds+=elapsed_since(start); }
};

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
            throw std::invalid_argument("Grid exceeds supported MPI counts");
    }
};

inline double background(double x, double y) { return std::sin(x + y); }
inline bool inside(double x, double y) { return x*x + 4*y*y < 1; }

template<class T>
inline T clamp(T value, T low, T high) {
    return std::min(std::max(value, low), high);
}

// Integral of sqrt(1-x*x), x in [0,1].
inline long double circular_primitive(long double x) {
    x = clamp(x, 0.0L, 1.0L);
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
    return clamp(area, 0.0, full);
}

inline double ellipse_fraction(double x,double y,double hx,double hy) {
    const double farx=std::abs(x)+hx/2, fary=std::abs(y)+hy/2;
    if(farx*farx+4*fary*fary<=1) return 1;
    const double nearx=std::max(0.0,std::abs(x)-hx/2), neary=std::max(0.0,std::abs(y)-hy/2);
    if(nearx*nearx+4*neary*neary>=1) return 0;
    return clamp(ellipse_area(x-hx/2,x+hx/2,y-hy/2,y+hy/2)/(hx*hy),0.0,1.0);
}

struct Block { int start, count; };
inline Block split(int total, int parts, int coordinate) {
    const int base = total / parts, extra = total % parts;
    return {1 + coordinate*base + std::min(coordinate, extra), base + (coordinate < extra)};
}

// Exhaustive factor search checks the strict aspect bound even for uneven blocks.
inline std::array<int, 2> process_grid(int nx, int ny, int processes) {
    if (nx <= 0 || ny <= 0 || processes <= 0) throw std::invalid_argument("Invalid decomposition");
    std::array<int, 2> best{0, 0};
    double score = std::numeric_limits<double>::infinity();
    for (int px = 1; px <= processes; ++px) {
        if (processes % px) continue;
        const int py = processes / px;
        if (px > nx || py > ny) continue;
        const int minx = nx/px, maxx = (nx+px-1)/px;
        const int miny = ny/py, maxy = (ny+py-1)/py;
        const double aspect = std::max(double(maxx)/miny, double(maxy)/minx);
        if (aspect > 2.0) continue;
        const double candidate = aspect + 1e-9*(maxx + maxy);
        if (candidate < score) { score = candidate; best = {px, py}; }
    }
    if (!best[0]) throw std::invalid_argument("No factorization satisfies domain aspect ratio [1/2,2]");
    return best;
}

class Domain {
public:
    mutable Times times;
    int rank = 0, size = 1, px = 1, py = 1, cx = 0, cy = 0;
    int nx, ny, sx, sy, stride;
#ifdef USE_MPI
    MPI_Comm comm = MPI_COMM_NULL;
    MPI_Datatype column = MPI_DATATYPE_NULL;
    int left, right, down, up;
#endif
    explicit Domain(const Grid& g) {
#ifdef USE_MPI
        MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
        // Own nodes 1..M, 1..N: right/top physical boundary nodes are fixed
        // zero slots; left/bottom boundary nodes are zero ghosts. Thus 80x80
        // splits exactly on 2 ranks and satisfies the strict aspect bound.
        const auto dims = process_grid(g.m, g.n, size);
        px = dims[0]; py = dims[1];
#ifdef USE_MPI
        int dimensions[2]{px, py}, periodic[2]{0, 0}, coordinates[2];
        MPI_Cart_create(MPI_COMM_WORLD, 2, dimensions, periodic, 0, &comm);
        MPI_Comm_rank(comm, &rank);
        MPI_Cart_coords(comm, rank, 2, coordinates);
        cx = coordinates[0]; cy = coordinates[1];
        MPI_Cart_shift(comm, 0, 1, &left, &right);
        MPI_Cart_shift(comm, 1, 1, &down, &up);
#endif
        const auto bx = split(g.m, px, cx), by = split(g.n, py, cy);
        sx = bx.start; sy = by.start; nx = bx.count; ny = by.count; stride = nx+2;
#ifdef USE_MPI
        MPI_Type_vector(ny, 1, stride, MPI_DOUBLE, &column);
        MPI_Type_commit(&column);
#endif
    }
    Domain(const Domain&) = delete;
    Domain& operator=(const Domain&) = delete;
    ~Domain() {
#ifdef USE_MPI
        if (column != MPI_DATATYPE_NULL) MPI_Type_free(&column);
        if (comm != MPI_COMM_NULL) MPI_Comm_free(&comm);
#endif
    }
    std::size_t index(int i, int j) const { return std::size_t(j)*stride + i; }
    std::size_t storage() const { return std::size_t(nx+2)*(ny+2); }
    void barrier() const {
#ifdef USE_MPI
        MPI_Barrier(comm);
#endif
    }
    double sum(double x) const {
#ifdef USE_MPI
        Timer timer(times.collective);
        double out; MPI_Allreduce(&x, &out, 1, MPI_DOUBLE, MPI_SUM, comm); return out;
#else
        return x;
#endif
    }
    double maximum(double x) const {
#ifdef USE_MPI
        double out; MPI_Allreduce(&x, &out, 1, MPI_DOUBLE, MPI_MAX, comm); return out;
#else
        return x;
#endif
    }
    void exchange(std::vector<double>& v) const {
#ifdef USE_MPI
        Timer timer(times.halo);
        // MPI is called only outside OpenMP parallel regions (FUNNELED).
        MPI_Sendrecv(&v[index(1,1)], 1, column, left, 10,
                     &v[index(nx+1,1)], 1, column, right, 10, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[index(nx,1)], 1, column, right, 11,
                     &v[index(0,1)], 1, column, left, 11, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[index(1,1)], nx, MPI_DOUBLE, down, 20,
                     &v[index(1,ny+1)], nx, MPI_DOUBLE, up, 20, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[index(1,ny)], nx, MPI_DOUBLE, up, 21,
                     &v[index(1,0)], nx, MPI_DOUBLE, down, 21, comm, MPI_STATUS_IGNORE);
#else
        (void)v;
#endif
    }
    std::vector<double> gather(const std::vector<double>& v, const Grid& g) const {
        std::vector<double> packed(std::size_t(nx)*ny);
        for (int j=1; j<=ny; ++j) for (int i=1; i<=nx; ++i)
            packed[std::size_t(j-1)*nx+i-1] = v[index(i,j)];
        std::vector<double> global;
        if (rank == 0) global.assign(std::size_t(g.m-1)*(g.n-1), 0);
#ifdef USE_MPI
        std::vector<int> counts(size), offsets(size);
        int total = 0;
        for (int r=0; r<size; ++r) {
            int c[2]; MPI_Cart_coords(comm, r, 2, c);
            const auto a=split(g.m,px,c[0]), b=split(g.n,py,c[1]);
            counts[r]=a.count*b.count; offsets[r]=total; total+=counts[r];
        }
        std::vector<double> receive(rank == 0 ? total : 0);
        MPI_Gatherv(packed.data(), int(packed.size()), MPI_DOUBLE, receive.data(),
                    counts.data(), offsets.data(), MPI_DOUBLE, 0, comm);
        if (rank == 0) for (int r=0; r<size; ++r) {
            int c[2]; MPI_Cart_coords(comm,r,2,c);
            const auto a=split(g.m,px,c[0]), b=split(g.n,py,c[1]);
            for (int j=0; j<b.count; ++j) for (int i=0; i<a.count; ++i) {
                if(a.start+i==g.m || b.start+j==g.n) continue;
                global[std::size_t(b.start+j-1)*(g.m-1)+a.start+i-1] =
                    receive[offsets[r]+std::size_t(j)*a.count+i];
            }
        }
#else
        for(int j=1;j<g.n;++j) for(int i=1;i<g.m;++i)
            global[std::size_t(j-1)*(g.m-1)+i-1]=v[index(i,j)];
#endif
        return global;
    }
};

struct System {
    const Grid& g;
    const Domain& d;
    std::vector<double> diagonal, b, fraction;
    bool manufactured;
    System(const Grid& grid, const Domain& domain, bool manufactured_ = false)
        : g(grid), d(domain), diagonal(d.storage()), b(d.storage()),
          fraction(d.storage()), manufactured(manufactured_) {
        const double hx=g.hx(), hy=g.hy(), a=1/(hx*hx), c=1/(hy*hy);
        const double penalty=1/std::pow(g.epsilon(),2);
        const double lap=4*std::pow(std::sin(hx/2),2)*a + 4*std::pow(std::sin(hy/2),2)*c;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for (int j=1; j<=d.ny; ++j) for (int i=1; i<=d.nx; ++i) {
            const auto k=d.index(i,j);
            if(d.sx+i-1==g.m || d.sy+j-1==g.n) { diagonal[k]=1; continue; }
            const double x=g.x(d.sx+i-1), y=g.y(d.sy+j-1);
            fraction[k]=ellipse_fraction(x,y,hx,hy);
            diagonal[k]=2*a+2*c+(1-fraction[k])*penalty;
            double f=1;
            if (manufactured) {
                // For a cut cell with an exterior center, use its closest point
                // to the origin: this point belongs to the ellipse intersection.
                double qx=x,qy=y;
                if(!inside(qx,qy)) {
                    qx=clamp(0.0,x-hx/2,x+hx/2);
                    qy=clamp(0.0,y-hy/2,y+hy/2);
                }
                f=1+2*background(qx,qy);
            }
            // Solve for t=w-v0. This is algebraically the prescribed scheme,
            // but avoids subtracting large Q*v0 terms in the residual.
            b[k]=fraction[k]*f-lap*background(x,y);
        }
    }
    void apply(std::vector<double>& v, std::vector<double>& result) const {
        d.exchange(v);
        Timer timer(d.times.stencil);
        const double a=1/std::pow(g.hx(),2), c=1/std::pow(g.hy(),2);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for (int j=1; j<=d.ny; ++j) for (int i=1; i<=d.nx; ++i) {
            const auto k=d.index(i,j);
            if(d.sx+i-1==g.m || d.sy+j-1==g.n) { result[k]=0; continue; }
            result[k]=diagonal[k]*v[k]-a*(v[k-1]+v[k+1])-c*(v[k-d.stride]+v[k+d.stride]);
        }
    }
    double dot(const std::vector<double>& x, const std::vector<double>& y) const {
        double value=0;
        const auto start=Clock::now();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+:value) schedule(static)
#endif
        for (int j=1; j<=d.ny; ++j) for (int i=1; i<=d.nx; ++i) {
            const auto k=d.index(i,j); value+=x[k]*y[k];
        }
        d.times.dot+=elapsed_since(start);
        return d.sum(value);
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
    const auto& d=s.d;
    d.barrier();
    const auto start=std::chrono::steady_clock::now();
    const int cap=int(static_cast<long long>(s.g.m-1)*(s.g.n-1));
    const int limit=options.max_iterations>0 ? std::min(options.max_iterations,cap) : cap;
    Solution out; out.t.assign(d.storage(),0);
    std::vector<double> r=s.b, z(d.storage()), p(d.storage()), ap(d.storage());
    const double area=s.g.hx()*s.g.hy();
    const double bnorm=std::sqrt(s.dot(s.b,s.b));
    const double denominator=bnorm>0 ? bnorm : 1;
    auto reset_direction = [&]() {
        Timer timer(d.times.precondition);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const auto k=d.index(i,j); z[k]=r[k]/s.diagonal[k]; p[k]=z[k];
        }
    };
    auto true_residual = [&]() {
        s.apply(out.t,ap);
        Timer timer(d.times.residual);
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const auto k=d.index(i,j); r[k]=s.b[k]-ap[k];
        }
    };
    reset_direction();
    double rho=s.dot(z,r), previous_energy=0;
    out.relative_residual=bnorm>0 ? 1 : 0;
    if(record_history && d.rank==0) out.history.push_back({0,0,out.relative_residual,0});
    if(bnorm==0) { out.converged=true; return out; }
    for(int iteration=1;iteration<=limit;++iteration) {
        s.apply(p,ap);
        const double curvature=s.dot(ap,p);
        if(!(curvature>0) || !std::isfinite(curvature) || !(rho>0))
            throw std::runtime_error("PCG breakdown: nonpositive curvature or rho");
        const double alpha=rho/curvature;
        double step2=0, residual2=0, energy_sum=0;
        auto phase=Clock::now();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+:step2,residual2,energy_sum) schedule(static)
#endif
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const auto k=d.index(i,j);
            const double update=alpha*p[k];
            out.t[k]+=update; r[k]-=alpha*ap[k];
            step2+=update*update; residual2+=r[k]*r[k];
            energy_sum+=(s.b[k]+r[k])*out.t[k];
        }
        d.times.update+=elapsed_since(phase);
        out.step=std::sqrt(area*d.sum(step2));
        out.relative_residual=std::sqrt(d.sum(residual2))/denominator;
        out.energy=-0.5*area*d.sum(energy_sum);
        out.iterations=iteration;
        if(!std::isfinite(out.energy) || !std::isfinite(out.relative_residual))
            throw std::runtime_error("PCG generated a nonfinite value");
        const double energy_slack=128*std::numeric_limits<double>::epsilon()*(1+std::abs(previous_energy));
        if(out.energy>previous_energy+energy_slack) {
            // Roll back the offending step, rebuild the true residual, restart PCG.
            phase=Clock::now();
            for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
                const auto k=d.index(i,j); out.t[k]-=alpha*p[k];
            }
            d.times.update+=elapsed_since(phase);
            true_residual();
            reset_direction(); rho=s.dot(z,r);
            if(++out.restarts>32) throw std::runtime_error("Too many energy restarts");
            continue;
        }
        previous_energy=out.energy;
        bool restart=false;
        if(out.step<options.delta && out.relative_residual<options.rtol) {
            true_residual();
            out.relative_residual=std::sqrt(s.dot(r,r))/denominator;
            if(out.relative_residual<options.rtol) out.converged=true;
            else { restart=true; ++out.restarts; }
        }
        if(record_history && d.rank==0)
            out.history.push_back({iteration,out.step,out.relative_residual,out.energy});
        if(out.converged) break;
        if(restart) { reset_direction(); rho=s.dot(z,r); continue; }
        phase=Clock::now();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const auto k=d.index(i,j); z[k]=r[k]/s.diagonal[k];
        }
        d.times.precondition+=elapsed_since(phase);
        const double next_rho=s.dot(z,r), beta=next_rho/rho;
        phase=Clock::now();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
            const auto k=d.index(i,j); p[k]=z[k]+beta*p[k];
        }
        d.times.direction+=elapsed_since(phase);
        rho=next_rho;
    }
    const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    out.seconds=d.maximum(elapsed);
    // Always report the independently recomputed residual, including failed runs.
    true_residual();
    out.relative_residual=std::sqrt(s.dot(r,r))/denominator;
    return out;
}

inline const char* mode() {
#if defined(USE_CUDA)
    return "mpi_cuda";
#elif defined(USE_MPI) && defined(_OPENMP)
    return "hybrid";
#elif defined(USE_MPI)
    return "mpi";
#elif defined(_OPENMP)
    return "omp";
#else
    return "seq";
#endif
}

} // namespace task10
