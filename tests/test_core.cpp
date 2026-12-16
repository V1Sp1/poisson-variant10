#include "../src/solver.hpp"
#include <iostream>
#include <random>

using namespace task10;
void require(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
void near(double a,double b,double tolerance,const char* message) {
    if(std::abs(a-b)>tolerance) {
        std::cerr<<std::setprecision(17)<<message<<": actual="<<a<<", expected="<<b<<", error="<<std::abs(a-b)<<'\n';
        throw std::runtime_error(message);
    }
}

void geometry() {
    near(ellipse_area(-2,2,-1,1),pi/2,2e-15,"Full ellipse area");
    near(ellipse_area(0,2,0,1),pi/8,1e-15,"Quadrant ellipse area");
    near(ellipse_area(-0.1,0.1,-0.1,0.1),0.04,1e-16,"Interior cell");
    near(ellipse_area(1,2,0,1),0,0,"Exterior/tangent cell");
    // Independent midpoint integration verifies a curved, partially cut cell.
    const double xl=0.64,xr=0.91,yl=0.12,yr=0.37;
    double quadrature=0;
    const int points=200000;
    for(int i=0;i<points;++i) {
        const double x=xl+(i+0.5)*(xr-xl)/points;
        const double top=0.5*std::sqrt(1-x*x);
        quadrature+=std::max(0.0,std::min(yr,top)-yl)*(xr-xl)/points;
    }
    near(ellipse_area(xl,xr,yl,yr),quadrature,2e-12,"Cut cell independent integral");
    for(int m:{20,40,80,399}) {
        Grid g; g.m=m; g.n=m+1;
        double area=0, compensation=0;
        for(int j=0;j<=g.n;++j) for(int i=0;i<=g.m;++i) {
            const double value=ellipse_area(g.x(i)-g.hx()/2,g.x(i)+g.hx()/2,g.y(j)-g.hy()/2,g.y(j)+g.hy()/2)-compensation;
            const double next=area+value;
            compensation=(next-area)-value;area=next;
        }
        near(area,pi/2,2e-12,"Tiling conservation");
    }
}

void decomposition() {
    for(auto shape:{std::pair<int,int>{80,80},{400,600},{800,1200},{81,83}}) {
        for(int p:{1,2,4,8,16,32}) {
            std::array<int,2> dims;
            try { dims=process_grid(shape.first,shape.second,p); }
            catch(const std::invalid_argument&) {
                require(shape.first==81,"Unexpected infeasible decomposition");
                continue;
            }
            int count=0;
            for(int x=0;x<dims[0];++x) for(int y=0;y<dims[1];++y) {
                const auto a=split(shape.first,dims[0],x),b=split(shape.second,dims[1],y);
                require(a.count<=2*b.count && b.count<=2*a.count,"Aspect bound");
                require(a.start>=1 && a.start+a.count<=shape.first+1,"X block bounds");
                count+=a.count*b.count;
            }
            require(count==shape.first*shape.second,"Decomposition coverage");
            for(int axis=0;axis<2;++axis) {
                const int n=axis==0?shape.first:shape.second;
                int end=1,min_size=n,max_size=0;
                for(int c=0;c<dims[axis];++c) {
                    const auto b=split(n,dims[axis],c);
                    require(b.start==end,"No holes or overlap"); end+=b.count;
                    min_size=std::min(min_size,b.count);max_size=std::max(max_size,b.count);
                }
                require(end==n+1 && max_size-min_size<=1,"Balanced decomposition");
            }
        }
    }
}

void operator_and_solver() {
    Grid g;g.m=12;g.n=10;g.validate();Domain d(g);System s(g,d);
    std::mt19937 random(1729);std::uniform_real_distribution<double> uniform(-1,1);
    std::vector<double> x(d.storage()),y(d.storage()),ax(d.storage()),ay(d.storage());
    for(int j=1;j<d.ny;++j) for(int i=1;i<d.nx;++i) {
        x[d.index(i,j)]=uniform(random);y[d.index(i,j)]=uniform(random);
    }
    s.apply(x,ax);s.apply(y,ay);
    near(s.dot(x,ay),s.dot(ax,y),1e-9,"Operator symmetry");
    require(s.dot(x,ax)>0,"Positive definiteness");
    // Independent edge-energy identity, including zero external boundaries.
    double energy=0;
    for(int j=1;j<=d.ny;++j) for(int i=0;i<=d.nx;++i)
        energy+=std::pow(x[d.index(i+1,j)]-x[d.index(i,j)],2)/std::pow(g.hx(),2);
    for(int j=0;j<=d.ny;++j) for(int i=1;i<=d.nx;++i)
        energy+=std::pow(x[d.index(i,j+1)]-x[d.index(i,j)],2)/std::pow(g.hy(),2);
    for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
        const auto k=d.index(i,j);
        energy+=(1-s.fraction[k])/std::pow(g.epsilon(),2)*x[k]*x[k];
    }
    near(s.dot(x,ax),energy,1e-8,"Independent edge energy");
    // Manufactured algebraic solution: detect solver errors independently of PDE error.
    s.b=ax;
    Options options;options.delta=1e-12;options.rtol=1e-12;
    auto solution=solve(s,options,true);
    require(solution.converged,"PCG convergence");
    double maximum_error=0;
    for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
        const auto k=d.index(i,j);maximum_error=std::max(maximum_error,std::abs(solution.t[k]-x[k]));
    }
    require(maximum_error<2e-10,"Recovered algebraic solution");
    for(std::size_t i=1;i<solution.history.size();++i)
        require(solution.history[i].energy<=solution.history[i-1].energy+1e-12,"Decreasing functional");
    // Discrete sine eigenmode on a rectangle with Q=0 checks stencil indexing.
    for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
        const auto k=d.index(i,j);
        s.diagonal[k]=2/std::pow(g.hx(),2)+2/std::pow(g.hy(),2);
        x[k]=(i==g.m || j==g.n) ? 0 : std::sin(pi*i/g.m)*std::sin(pi*j/g.n);
    }
    s.apply(x,ax);
    const double lambda=4*std::pow(std::sin(pi/(2*g.m)),2)/std::pow(g.hx(),2)
                      +4*std::pow(std::sin(pi/(2*g.n)),2)/std::pow(g.hy(),2);
    for(int j=1;j<=d.ny;++j) for(int i=1;i<=d.nx;++i) {
        const auto k=d.index(i,j);near(ax[k],lambda*x[k],2e-13,"Sine eigenmode");
    }
}

int main() {
    try {geometry();decomposition();operator_and_solver();std::cout<<"PASS: geometry, decomposition, operator, PCG\n";}
    catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
