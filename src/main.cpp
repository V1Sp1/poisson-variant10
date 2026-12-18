#include "solver.hpp"
#include <iostream>
#include <sstream>

using namespace task10;

#ifdef USE_CUDA
namespace task10 {
Solution solve_gpu(const System&,const Options&,bool);
}
#endif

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
#ifndef _OPENMP
    if(a.threads>1) throw std::invalid_argument("This executable does not support OpenMP");
#endif
    return a;
}

void write_solution(const std::string& path,const std::vector<double>& t,const Grid& g) {
    std::ofstream file(path);
    if(!file) throw std::runtime_error("Cannot open solution output: "+path);
    file<<std::setprecision(17)<<"i,j,x,y,w,t,inside\n";
    for(int j=0;j<=g.n;++j) for(int i=0;i<=g.m;++i) {
        const double x=g.x(i), y=g.y(j);
        const double correction=(i>0 && i<g.m && j>0 && j<g.n) ? t[std::size_t(j-1)*(g.m-1)+i-1] : 0;
        file<<i<<','<<j<<','<<x<<','<<y<<','<<background(x,y)+correction<<','<<correction<<','<<inside(x,y)<<'\n';
    }
    if(!file) throw std::runtime_error("Failed to write solution output");
}

int run(int argc,char** argv,std::ostringstream& record, Clock::time_point started) {
    const auto args=arguments(argc,argv);
    if(args.help) {
        std::cout<<"Variant 10: -Laplace u=1, u=sin(x+y), x^2+4y^2<1\n"
                 <<"Options: --M 80 --N 80 --delta 1e-9 --rtol 1e-9 --threads 1\n"
                 <<"         --max-iters K --solution solution.csv --history history.csv\n"
                 <<"         --ax -1.1 --bx 1.1 --ay -0.55 --by 0.55 --manufactured\n";
        return 0;
    }
    int threads=1;
#ifdef _OPENMP
    omp_set_dynamic(0);
    if(args.threads) omp_set_num_threads(args.threads);
#pragma omp parallel
    {
#pragma omp single
        threads=omp_get_num_threads();
    }
#endif
    Domain domain(args.grid);
    domain.barrier();
    const double initialization=elapsed_since(started);
    const auto start=std::chrono::steady_clock::now();
    System system(args.grid,domain,args.manufactured);
    const double assembly=domain.maximum(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
#ifdef USE_CUDA
    auto result=solve_gpu(system,args.options,!args.history.empty());
#else
    auto result=solve(system,args.options,!args.history.empty());
#endif
    const Times times=domain.times;
    const double total=domain.maximum(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    double minw=std::numeric_limits<double>::infinity(), maxw=-minw, integral=0, error2=0, error_max=0;
    double domain_area=0;
    for(int j=1;j<=domain.ny;++j) for(int i=1;i<=domain.nx;++i) {
        const auto k=domain.index(i,j);
        const double x=args.grid.x(domain.sx+i-1), y=args.grid.y(domain.sy+j-1);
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
    minw=-domain.maximum(-minw); maxw=domain.maximum(maxw);
    integral=domain.sum(integral); error2=domain.sum(error2); error_max=domain.maximum(error_max);
    domain_area=domain.sum(domain_area);
    if(!args.solution.empty()) {
        auto global=domain.gather(result.t,args.grid);
        if(domain.rank==0) write_solution(args.solution,global,args.grid);
    }
    double phases[]={times.stencil,times.dot,times.update,times.precondition,times.direction,
                     times.residual,times.halo,times.collective,times.h2d,times.d2h,
                     times.setup,times.cleanup,initialization};
    const char* names[]={"stencil","dot","update","precondition","direction","residual",
                         "halo","collective","h2d","d2h","setup","cleanup","initialization"};
    for(double& phase:phases) phase=domain.maximum(phase);
    if(domain.rank==0) {
        if(!args.history.empty()) {
            std::ofstream file(args.history);
            if(!file) throw std::runtime_error("Cannot open history output");
            file<<std::setprecision(17)<<"iteration,step_norm,relative_residual,shifted_energy\n";
            for(const auto& row:result.history)
                file<<row.iteration<<','<<row.step<<','<<row.relative_residual<<','<<row.energy<<'\n';
            if(!file) throw std::runtime_error("Failed to write history output");
        }
        record<<std::setprecision(17)
            <<"{\"mode\":\""<<mode()<<"\",\"M\":"<<args.grid.m<<",\"N\":"<<args.grid.n
            <<",\"compiler_version\":\""<<__VERSION__<<"\""
            <<",\"processes\":"<<domain.size<<",\"threads\":"<<threads
            <<",\"px\":"<<domain.px<<",\"py\":"<<domain.py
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
            <<",\"converged\":"<<(result.converged ? "true" : "false");
        for(std::size_t k=0;k<sizeof(phases)/sizeof(double);++k)
            record<<",\""<<names[k]<<"_seconds\":"<<phases[k];
    }
    return result.converged ? 0 : 2;
}

int main(int argc,char** argv) {
    const auto started=Clock::now();
#if defined(USE_MPI) && defined(_OPENMP)
    int provided;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    if(provided<MPI_THREAD_FUNNELED) {
        std::cerr<<"MPI does not provide MPI_THREAD_FUNNELED\n";
        MPI_Abort(MPI_COMM_WORLD,1);
    }
#elif defined(USE_MPI)
    MPI_Init(&argc,&argv);
#endif
    int code=0;
    std::ostringstream record;
    try { code=run(argc,argv,record,started); }
    catch(const std::exception& error) {
        std::cerr<<"Error: "<<error.what()<<'\n';
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD,1);
#endif
        code=1;
    }
    const auto finishing=Clock::now();
#ifdef USE_MPI
    MPI_Finalize();
#endif
    if(!record.str().empty())
        std::cout<<record.str()<<std::setprecision(17)
                 <<",\"finalize_seconds\":"<<elapsed_since(finishing)
                 <<",\"wall_seconds\":"<<elapsed_since(started)<<"}\n";
    return code;
}
