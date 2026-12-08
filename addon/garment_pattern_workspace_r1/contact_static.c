/* Native narrow-phase helpers for the Windows Blender host. World coordinates
 * are metres; use double arithmetic and preserve strict open-triangle tests. */
#include <stdint.h>
#include <math.h>
#include <float.h>

typedef struct { double x, y, z; } Vec;
static Vec vec(const double *x) { Vec r = {x[0], x[1], x[2]}; return r; }
static Vec sub(Vec a, Vec b) { Vec r={a.x-b.x,a.y-b.y,a.z-b.z}; return r; }
static Vec cross(Vec a, Vec b) { Vec r={a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; return r; }
static double dot(Vec a, Vec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static Vec scale(Vec a, double t) { Vec r={a.x*t,a.y*t,a.z*t}; return r; }
static int pierced(const Vec *a, const Vec *b)
{
    Vec ab=sub(b[1],b[0]), ac=sub(b[2],b[0]);
    for (int i=0; i<3; ++i) {
        Vec p=sub(a[i],b[0]), e=sub(a[(i+1)%3],a[i]), h=cross(e,ac);
        double det=dot(ab,h);
        if (fabs(det)<=1e-18) continue;
        double inv=1.0/det, u=dot(p,h)*inv;
        if (u<=1e-8) continue;
        Vec q=cross(p,ab);
        double v=dot(e,q)*inv, t=dot(ac,q)*inv;
        if (v>1e-8 && u+v<1.0-1e-8 && t>1e-8 && t<1.0-1e-8) return 1;
    }
    return 0;
}
__declspec(dllexport) void gpw_pierced(int count, const int32_t *nodes,
                                       const double *x, uint8_t *mask)
{
    for (int i=0; i<count; ++i) {
        Vec t[6], rounded[6];
        for (int j=0; j<6; ++j) {
            const double *p=x+3*(size_t)nodes[6*i+j];
            t[j]=vec(p);
            Vec f={(double)(float)p[0],(double)(float)p[1],(double)(float)p[2]};
            rounded[j]=f;
        }
        mask[i]=(uint8_t)(pierced(t,t+3) || pierced(t+3,t) ||
                          pierced(rounded,rounded+3) || pierced(rounded+3,rounded));
    }
}
static void axes(const Vec *tri, Vec *axis)
{
    Vec ea[3],eb[3];
    for(int i=0;i<3;++i) {
        ea[i]=sub(tri[(i+1)%3],tri[i]);
        eb[i]=sub(tri[3+(i+1)%3],tri[3+i]);
    }
    axis[0]=cross(ea[0],ea[1]);
    axis[1]=cross(eb[0],eb[1]);
    for(int i=0;i<3;++i) {
        for(int j=0;j<3;++j) axis[2+i*3+j]=cross(ea[i],eb[j]);
        axis[11+i]=cross(ea[i],axis[0]);
        axis[14+i]=cross(eb[i],axis[1]);
    }
    for(int i=0;i<17;++i) {
        double len=sqrt(dot(axis[i],axis[i]));
        axis[i]=scale(axis[i],len>1e-22 ? 1.0/len : 0.0);
    }
}
static void limits(const Vec *v, Vec axis, double *lo, double *hi)
{
    *lo=*hi=dot(v[0],axis);
    for(int i=1;i<3;++i) {
        double p=dot(v[i],axis);
        if(p<*lo) *lo=p;
        if(p>*hi) *hi=p;
    }
}
__declspec(dllexport) int gpw_normal(const double *before,const double *current,double *normal)
{
    Vec old[6],now[6],prev_axis[17],axis[17];
    for(int i=0;i<6;++i) {
        old[i]=vec(before+i*3);
        now[i]=vec(current+i*3);
    }
    axes(old,prev_axis);
    axes(now,axis);
    Vec ref0=old[0], ref1=now[0], result={0,0,0};
    for(int i=0;i<6;++i){old[i]=sub(old[i],ref0);now[i]=sub(now[i],ref1);}
    double best=-DBL_MAX;
    int chosen=0, best_order=34;
    for(int i=0;i<17;++i) {
        if(dot(prev_axis[i],axis[i])<=.1) continue;
        double al,ah,bl,bh,cl,ch,dl,dh;
        limits(old,prev_axis[i],&al,&ah); limits(old+3,prev_axis[i],&bl,&bh);
        if(fmax(ah,bh)-fmin(al,bl)<=1e-11) continue;
        limits(now,axis[i],&cl,&ch); limits(now+3,axis[i],&dl,&dh);
        for(int side=0;side<2;++side) {
            double ordered=side ? bl-ah : al-bh;
            double gap=side ? dl-ch : cl-dh;
            int order=side*17+i;
            if(ordered>=-1e-13 && (gap>best || (gap==best && order<best_order))) {
                best=gap;best_order=order;chosen=1;result=scale(axis[i],side ? -1. : 1.);
            }
        }
    }
    normal[0]=result.x;normal[1]=result.y;normal[2]=result.z;
    return chosen;
}
