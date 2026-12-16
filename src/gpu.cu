#include <cuda_runtime.h>
#include "solver.hpp"
#include <cstdlib>
#include <iostream>

namespace task10 {
namespace {

void check(cudaError_t status) {
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void select_gpu(const Domain& d) {
    MPI_Comm local;
    MPI_Comm_split_type(d.comm,MPI_COMM_TYPE_SHARED,d.rank,MPI_INFO_NULL,&local);
    int rank, size, count;
    MPI_Comm_rank(local,&rank);
    MPI_Comm_size(local,&size);
    check(cudaGetDeviceCount(&count));
    if(!count) throw std::runtime_error("No visible GPU");
    const int device=rank%count;
    check(cudaSetDevice(device));
    char bus[32]={};
    check(cudaDeviceGetPCIBusId(bus,sizeof(bus),device));
    std::vector<char> ids(32*size);
    MPI_Allgather(bus,32,MPI_CHAR,ids.data(),32,MPI_CHAR,local);
    for(int i=0;i<rank;++i)
        if(std::string(bus)==&ids[32*i] && !std::getenv("V10_TEST_SHARE_GPU"))
            throw std::runtime_error("Two local MPI ranks assigned the same GPU");
    MPI_Comm_free(&local);
    std::cerr<<"rank="<<d.rank<<" device="<<device<<" pci="<<bus<<'\n';
}

struct Fields {
    double *diag,*b,*x,*r,*p,*ap;
    int stride, width, height;
    double ax,ay;
};

template<int N> struct Sums {
    double v[N];
    __device__ void emit(double* partial) {
        const int tid=blockIdx.x*blockDim.x+threadIdx.x;
        for(int i=0;i<N;++i) {
            double x=v[i];
            for(int offset=16;offset;offset/=2)
                x+=__shfl_down_sync(0xffffffffu,x,offset);
            if(tid%32==0) partial[i*(gridDim.x*blockDim.x/32)+tid/32]=x;
        }
    }
};

// One warp per scalar. Each lane first sums a strided subset of warp totals.
__global__ void finish_sums(const double* partial,int count,double* result) {
    double x=0;
    for(int i=threadIdx.x;i<count;i+=32) x+=partial[blockIdx.x*count+i];
    for(int offset=16;offset;offset/=2)
        x+=__shfl_down_sync(0xffffffffu,x,offset);
    if(!threadIdx.x) result[blockIdx.x]=x;
}

__device__ double apply_at(Fields f,const double* x,int k) {
    return f.diag[k]*x[k]-f.ax*(x[k-1]+x[k+1])-f.ay*(x[k-f.stride]+x[k+f.stride]);
}

__device__ int index_of(Fields f,int i) {
    return (i/f.width+1)*f.stride+i%f.width+1;
}

__global__ void rebuild(Fields f,double* partial) {
    Sums<2> s={};
    for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<f.width*f.height;i+=gridDim.x*blockDim.x) {
        int k=index_of(f,i);
        double r=f.b[k]-apply_at(f,f.x,k);
        f.r[k]=r;
        f.p[k]=r/f.diag[k];
        s.v[0]+=r*r;
        s.v[1]+=f.p[k]*r;
    }
    s.emit(partial);
}

__global__ void stencil(Fields f,double* partial) {
    Sums<1> s={};
    for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<f.width*f.height;i+=gridDim.x*blockDim.x) {
        int k=index_of(f,i);
        double ap=apply_at(f,f.p,k);
        f.ap[k]=ap;
        s.v[0]+=ap*f.p[k];
    }
    s.emit(partial);
}

__global__ void update(Fields f,double alpha,double* partial) {
    Sums<4> s={};
    for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<f.width*f.height;i+=gridDim.x*blockDim.x) {
        int k=index_of(f,i);
        double dx=alpha*f.p[k];
        double r=f.r[k]-alpha*f.ap[k];
        f.x[k]+=dx;
        f.r[k]=r;
        s.v[0]+=dx*dx;
        s.v[1]+=r*r;
        s.v[2]+=(f.b[k]+r)*f.x[k];
        s.v[3]+=r*(r/f.diag[k]);
    }
    s.emit(partial);
}

__global__ void direction(Fields f,double beta) {
    for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<f.width*f.height;i+=gridDim.x*blockDim.x) {
        int k=index_of(f,i);
        f.p[k]=f.r[k]/f.diag[k]+beta*f.p[k];
    }
}

__global__ void rollback(Fields f,double alpha) {
    for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<f.width*f.height;i+=gridDim.x*blockDim.x) {
        int k=index_of(f,i);
        f.x[k]-=alpha*f.p[k];
    }
}

void exchange(const Domain& d,double* device,std::vector<double>& host) {
    if(d.size==1) return;
    const size_t pitch=d.stride*sizeof(double);
    for(int receive=0;receive<=1;++receive) {
        if(receive) d.exchange(host);
        Timer timer(receive ? d.times.h2d : d.times.d2h);
        auto copy=[&](int i,int j,int width,int height) {
            const size_t k=d.index(i,j);
            double* h=host.data()+k;
            double* g=device+k;
            check(cudaMemcpy2D(receive?g:h,pitch,receive?h:g,pitch,width*sizeof(double),height,
                              receive?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost));
        };
        if(d.left!=MPI_PROC_NULL)  copy(1-receive,1,1,d.ny);
        if(d.right!=MPI_PROC_NULL) copy(d.nx+receive,1,1,d.ny);
        if(d.down!=MPI_PROC_NULL)  copy(1,1-receive,d.nx,1);
        if(d.up!=MPI_PROC_NULL)    copy(1,d.ny+receive,d.nx,1);
    }
}

void finish_kernel(double& elapsed,Clock::time_point start) {
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    elapsed+=elapsed_since(start);
}

} // namespace

Solution solve_gpu(const System& s,const Options& options,bool history) {
    const Domain& d=s.d;
    Times& times=d.times;
    Solution out;
    out.t.resize(d.storage());
    const int threads=256;
    const int blocks=std::min(512,(d.nx*d.ny+threads-1)/threads);
    const int warps=blocks*threads/32;
    const size_t n=d.storage(), bytes=n*sizeof(double);
    double *memory;
    {
        Timer timer(times.setup);
        select_gpu(d);
        check(cudaMalloc(&memory,6*bytes+(4*warps+4)*sizeof(double)));
        check(cudaMemset(memory+2*n,0,4*bytes));
        check(cudaDeviceSynchronize());
    }
    Fields f={memory,memory+n,memory+2*n,memory+3*n,memory+4*n,memory+5*n,
              d.stride,d.nx-(d.cx==d.px-1),d.ny-(d.cy==d.py-1),
              1/(s.g.hx()*s.g.hx()),1/(s.g.hy()*s.g.hy())};
    {
        Timer timer(times.h2d);
        check(cudaMemcpy(f.diag,s.diagonal.data(),bytes,cudaMemcpyHostToDevice));
        check(cudaMemcpy(f.b,s.b.data(),bytes,cudaMemcpyHostToDevice));
        check(cudaDeviceSynchronize());
    }
    double* partial=memory+6*n;
    double* scalars=partial+4*warps;
    double sums[4];
    auto reduce=[&](int count) {
        auto start=Clock::now();
        finish_sums<<<count,32>>>(partial,warps,scalars);
        finish_kernel(times.dot,start);
        {
            Timer timer(times.d2h);
            check(cudaMemcpy(sums,scalars,count*sizeof(double),cudaMemcpyDeviceToHost));
        }
        if(d.size>1) {
            Timer timer(times.collective);
            MPI_Allreduce(MPI_IN_PLACE,sums,count,MPI_DOUBLE,MPI_SUM,d.comm);
        }
        for(int i=0;i<count;++i)
            if(!std::isfinite(sums[i])) throw std::runtime_error("Nonfinite PCG sum");
    };
    auto reset=[&]() {
        exchange(d,f.x,out.t);
        auto start=Clock::now();
        rebuild<<<blocks,threads>>>(f,partial);
        finish_kernel(times.residual,start);
        reduce(2);
    };
    const int cap=(s.g.m-1)*(s.g.n-1);
    const int limit=options.max_iterations ? std::min(cap,options.max_iterations) : cap;
    const double area=s.g.hx()*s.g.hy();
    d.barrier();
    const auto start=Clock::now();
    reset();
    const double norm=std::sqrt(sums[0]);
    double rho=sums[1], previous=0;
    out.converged=norm==0;
    out.relative_residual=norm ? 1 : 0;
    if(history && !d.rank) out.history.push_back({0,0,out.relative_residual,0});
    for(int it=1;it<=limit && !out.converged;++it) {
        exchange(d,f.p,out.t);
        auto phase=Clock::now();
        stencil<<<blocks,threads>>>(f,partial);
        finish_kernel(times.stencil,phase);
        reduce(1);
        if(!(rho>0 && sums[0]>0)) throw std::runtime_error("PCG breakdown");
        const double alpha=rho/sums[0];
        phase=Clock::now();
        update<<<blocks,threads>>>(f,alpha,partial);
        finish_kernel(times.update,phase);
        reduce(4);
        out.iterations=it;
        out.step=std::sqrt(area*sums[0]);
        out.relative_residual=std::sqrt(sums[1])/norm;
        out.energy=-0.5*area*sums[2];
        if(out.energy>previous+128*std::numeric_limits<double>::epsilon()*(1+std::abs(previous))) {
            phase=Clock::now();
            rollback<<<blocks,threads>>>(f,alpha);
            finish_kernel(times.update,phase);
            reset();
            rho=sums[1];
            if(++out.restarts>32) throw std::runtime_error("Too many energy restarts");
            continue;
        }
        previous=out.energy;
        if(out.step<options.delta && out.relative_residual<options.rtol) {
            reset();
            out.relative_residual=std::sqrt(sums[0])/norm;
            out.converged=out.relative_residual<options.rtol;
            if(!out.converged) ++out.restarts;
            rho=sums[1];
        } else {
            phase=Clock::now();
            direction<<<blocks,threads>>>(f,sums[3]/rho);
            finish_kernel(times.direction,phase);
            rho=sums[3];
        }
        if(history && !d.rank) out.history.push_back({it,out.step,out.relative_residual,out.energy});
    }
    out.seconds=d.maximum(elapsed_since(start));
    if(!out.converged) {
        reset();
        out.relative_residual=std::sqrt(sums[0])/norm;
    }
    {
        Timer timer(times.d2h);
        check(cudaMemcpy(out.t.data(),f.x,bytes,cudaMemcpyDeviceToHost));
    }
    {
        Timer timer(times.cleanup);
        check(cudaFree(memory));
    }
    return out;
}

} // namespace task10
