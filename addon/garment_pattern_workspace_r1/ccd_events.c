/* Moving vertex/face and edge/edge CCD for linearly interpolated cloth.
 * Inputs are finite world-space doubles; feature IDs are sorted unique rows.
 * The caller reserves 3*n records of 10 doubles. No pointers are retained. */
#include <math.h>
#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
#define GPW_EXPORT __declspec(dllexport)
#else
#define GPW_EXPORT
#endif

typedef struct { double x, y, z; } Vec3;
typedef struct { double a, b, c, d; } Cubic;

static Vec3 load3(const double *p, int32_t idx) {
    p += (size_t)idx * 3;
    Vec3 r = {p[0], p[1], p[2]};
    return r;
}
static Vec3 sub(Vec3 u, Vec3 v) {
    Vec3 r = {u.x-v.x, u.y-v.y, u.z-v.z};
    return r;
}
static Vec3 add(Vec3 u, Vec3 v) {
    Vec3 r = {u.x+v.x, u.y+v.y, u.z+v.z};
    return r;
}
static Vec3 scale(Vec3 v, double s) {
    Vec3 r = {v.x*s, v.y*s, v.z*s};
    return r;
}
static Vec3 cross(Vec3 u, Vec3 v) {
    Vec3 r = {u.y*v.z-u.z*v.y, u.z*v.x-u.x*v.z, u.x*v.y-u.y*v.x};
    return r;
}
static double dot(Vec3 u, Vec3 v) {
    /* numpy.einsum's contiguous 3-vector reduction in the shipped runtime. */
    return (u.x*v.x+u.z*v.z)+u.y*v.y;
}
static double evaluate(Cubic p, double t) {
    return ((p.a*t+p.b)*t+p.c)*t+p.d;
}
static double clamp_time(double t) {
    return t < 0. ? 0. : t > 1. ? 1. : t;
}

static void stationary_cuts(Cubic p, double cuts[4]) {
    double disc = p.b*p.b-3.*p.a*p.c;
    double s1 = 1., s2 = 1.;
    if (fabs(p.a)>1e-12 && disc>0.) {
        double q = -p.b-copysign(sqrt(disc),p.b);
        s1 = q/(3.*p.a);
        if (q != 0.) s2 = p.c/q;
    } else if (fabs(p.a)<=1e-12 && fabs(p.b)>1e-12) {
        s1 = -p.c/(2.*p.b);
    }
    cuts[0] = 0.;
    cuts[1] = clamp_time(fmin(s1,s2));
    cuts[2] = clamp_time(fmax(s1,s2));
    cuts[3] = 1.;
}

GPW_EXPORT int gpw_events(int n,const int32_t *ids,const double *old,
                          const double *delta,int edge,double *outputs) {
    int count = 0;
    for (int i=0; i<n; ++i) {
        const int32_t *row = ids+(size_t)i*4;
        Vec3 p = load3(old,row[0]), q = load3(old,row[1]);
        Vec3 r = load3(old,row[2]), s = load3(old,row[3]);
        Vec3 dp = load3(delta,row[0]), dq = load3(delta,row[1]);
        Vec3 dr = load3(delta,row[2]), ds = load3(delta,row[3]);
        Vec3 u = edge ? sub(q,p) : sub(r,q);
        Vec3 v = edge ? sub(s,r) : sub(s,q);
        Vec3 w = edge ? sub(p,r) : sub(p,q);
        Vec3 du = edge ? sub(dq,dp) : sub(dr,dq);
        Vec3 dv = edge ? sub(ds,dr) : sub(ds,dq);
        Vec3 dw = edge ? sub(dp,dr) : sub(dp,dq);
        Vec3 n0 = cross(u,v), n1 = add(cross(du,v),cross(u,dv)), n2 = cross(du,dv);
        Cubic poly = {dot(n2,dw),dot(n2,w)+dot(n1,dw),dot(n1,w)+dot(n0,dw),dot(n0,w)};
        double h0 = poly.d, h1 = h0+poly.c/3., h2 = h0+(2.*poly.c+poly.b)/3.;
        double h3 = ((h0+poly.c)+poly.b)+poly.a;
        if (!(h0<0. || h1<0. || h2<0. || h3<0.) ||
            !(h0>0. || h1>0. || h2>0. || h3>0.)) continue;
        double max_coeff = fmax(fmax(fabs(poly.a),fabs(poly.b)),fmax(fabs(poly.c),fabs(poly.d)));
        poly.a/=max_coeff; poly.b/=max_coeff; poly.c/=max_coeff; poly.d/=max_coeff;
        double cuts[4];
        stationary_cuts(poly,cuts);
        for (int interval=0; interval<3; ++interval) {
            double lo = cuts[interval], hi = cuts[interval+1];
            if (hi-lo<=1e-12) continue;
            int initial = !!signbit(evaluate(poly,lo));
            if (initial == !!signbit(evaluate(poly,hi))) continue;
            for (int j=0; j<29; ++j) {
                double mid = (lo+hi)*.5;
                if (initial == !!signbit(evaluate(poly,mid))) lo = mid;
                else hi = mid;
            }
            double t = (lo+hi)*.5;
            if (t<=1e-9) continue;
            Vec3 e=add(u,scale(du,t)), f=add(v,scale(dv,t)), off=add(w,scale(dw,t));
            Vec3 normal = cross(e,f);
            double norm2=dot(normal,normal);
            if (norm2<=1e-28) continue;
            double inv=1./norm2;
            double h=dot(cross(off,f),normal)*inv, k=dot(cross(e,off),normal)*inv;
            double weights[4];
            if (edge) {
                double first=-h;
                if (first< -1e-8 || first>1.+1e-8 || k< -1e-8 || k>1.+1e-8) continue;
                weights[0]=1.-first; weights[1]=first; weights[2]=k-1.; weights[3]=-k;
            } else {
                if (h< -1e-8 || k< -1e-8 || h+k>1.+1e-8) continue;
                weights[0]=1.; weights[1]=h+k-1.; weights[2]=-h; weights[3]=-k;
            }
            normal=scale(normal,sqrt(inv));
            Vec3 motion=add(add(add(scale(dp,weights[0]),scale(dq,weights[1])),
                                scale(dr,weights[2])),scale(ds,weights[3]));
            double speed=dot(motion,normal);
            if (fabs(speed)<=1e-12) continue;
            normal=scale(normal,speed>0.?-1.:1.);
            double *out=outputs+(size_t)count*10;
            out[0]=(double)i; out[1]=t;
            for (int j=0; j<4; ++j) out[2+j]=weights[j];
            out[6]=normal.x; out[7]=normal.y; out[8]=normal.z;
            out[9]=(double)interval;
            ++count;
        }
    }
    return count;
}
