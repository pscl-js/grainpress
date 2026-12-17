// Grainpress: numerical kernel. No external dependencies or threads.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
struct Vec {
    double x,y,z;
    Vec operator+(Vec b) const { return {x+b.x,y+b.y,z+b.z}; }
    Vec operator-(Vec b) const { return {x-b.x,y-b.y,z-b.z}; }
    Vec operator*(double k) const { return {x*k,y*k,z*k}; }
    bool valid() const { return std::isfinite(x)&&std::isfinite(y)&&std::isfinite(z); }
};
Vec cross(Vec a,Vec b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
double mag(Vec a) {return std::sqrt(a.x*a.x+a.y*a.y+a.z*a.z);}

struct Weights {
    double w[4],d[4];
    explicit Weights(double t) {
        // Catmull-Rom interpolation and its derivative in knot units.
        w[0]=t*(-.5+t*(1-.5*t));  d[0]=-.5+t*(2-1.5*t);
        w[1]=1+t*t*(-2.5+1.5*t); d[1]=t*(-5+4.5*t);
        w[2]=t*(.5+t*(2-1.5*t)); d[2]=.5+t*(4-4.5*t);
        w[3]=t*t*(-.5+.5*t);     d[3]=t*(-1+1.5*t);
    }
};
struct Mesh {
    const float *xyz;
    int nx, ny;
    double sx,sy;
    bool frame(double u,double v,Vec &point,Vec &normal) const {
        u*=sx; v*=sy;
        if (!(u>=1 && v>=1 && u<nx-2 && v<ny-2)) return false;
        const int col=int(u), row=int(v);
        Weights a(u-col), b(v-row);
        Vec pt{}, du{}, dv{};
        for(int j=0;j<4;j++) {
            const float *q=xyz+3*(std::int64_t(row+j-1)*nx+col-1);
            Vec p{}, dx{};
            for(int i=0;i<4;i++,q+=3) {
                const Vec val{q[0],q[1],q[2]};
                p=p+val*a.w[i]; dx=dx+val*a.d[i];
            }
            pt=pt+p*b.w[j]; du=du+dx*b.w[j]; dv=dv+p*b.d[j];
        }
        Vec n=cross(du,dv); const double length=mag(n);
        if (!pt.valid()||!std::isfinite(length)||length<=1e-12) return false;
        point=pt; normal=n*(1/length);
        return true;
    }
};

struct Box {
    Vec lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY,-INFINITY,-INFINITY};
    void add(Vec p) {
        lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
        hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
    }
};
inline double lerp(double a,double b,double t) {return a+(b-a)*t;}
template<typename T>
struct Volume {
    const T *data;
    Vec origin;
    int nx,ny,nz;
    double sample(Vec where) const {
        const Vec p=where-origin;
        if (!(p.x>=0 && p.x<nx-1 && p.y>=0 && p.y<ny-1 && p.z>=0 && p.z<nz-1))
            return std::numeric_limits<double>::quiet_NaN();
        const int x=int(p.x),y=int(p.y),z=int(p.z);
        const std::int64_t ns=std::int64_t(nx)*ny;
        const auto *q=data+z*ns+std::int64_t(y)*nx+x;
        const double fx=p.x-x, fy=p.y-y, fz=p.z-z;
        auto layer=[&](const T *v){
            return lerp(lerp(v[0],v[1],fx),lerp(v[nx],v[nx+1],fx),fy);
        };
        return lerp(layer(q),layer(q+ns),fz);
    }
};

struct Raster {
    double u0,v0;
    int width,height;
    double step;
    const double *rule;
    int taps;
    const double *depth;
    int layers;
    template<typename F>
    void visit(const Mesh& mesh,F action) const {
        const double shift=(step-1)*.5;
        for(int j=0;j<height;j++) for(int i=0;i<width;i++) {
            const double u=u0+shift+step*i, v=v0+shift+step*j;
            for(int k=0;k<taps;k++) {
                const double *r=rule+3*k;
                Vec p{},n{};
                bool ok=mesh.frame(u+r[0]*step,v+r[1]*step,p,n);
                action(j*width+i,p,n,r[2],ok);
                if (!ok) break;
            }
        }
    }
    template<typename T> void project(const Mesh& mesh,Volume<T> vol,double *out) const {
        const int np=width*height;
        std::fill_n(out,std::int64_t(np)*layers,0.);
        visit(mesh,[&](int xy,Vec p,Vec n,double weight,bool ok){
            for(int k=0;k<layers;k++) {
                const double value=ok?vol.sample(p+n*depth[k]):std::numeric_limits<double>::quiet_NaN();
                out[std::int64_t(k)*np+xy]+=value*weight;
            }
        });
    }
};
}

// Private Python binding. Caller checks dtypes, shapes, finite lengths and strides.
extern "C" void render_gp(const float *grid,int nx,int ny,double sx,double sy,
                          double u0,double v0,int width,int height,double step,
                          const double *rule,int taps,const double *depth,int layers,
                          const void *vol,int vx,int vy,int vz,double x,double y,double z,
                          int elem,double *out) {
    const Mesh mesh{grid,nx,ny,sx,sy};
    const Raster ras{u0,v0,width,height,step,rule,taps,depth,layers};
    if (!vol) {
        Box box;
        const auto mm=std::minmax_element(depth,depth+layers);
        ras.visit(mesh,[&](int,Vec p,Vec n,double,bool ok){
            if(ok) {box.add(p+n*(*mm.first)); box.add(p+n*(*mm.second));}
        });
        out[0]=box.lo.x; out[1]=box.lo.y; out[2]=box.lo.z;
        out[3]=box.hi.x; out[4]=box.hi.y; out[5]=box.hi.z;
        return;
    }
    if(elem==1) ras.project(mesh,Volume<std::uint8_t>{static_cast<const std::uint8_t*>(vol),{x,y,z},vx,vy,vz},out);
    if(elem==2) ras.project(mesh,Volume<std::uint16_t>{static_cast<const std::uint16_t*>(vol),{x,y,z},vx,vy,vz},out);
}
