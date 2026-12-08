// Traverse the existing fixed avatar tree in each original breadth-first level.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Item { int face, node; };
struct Point { double x,y,z; };
static Point vertex(const double* p){return {p[0],p[1],p[2]};}
static Point diff(Point a,Point b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static Point cross3(Point a,Point b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static double dot3(Point a,Point b){return (a.x*b.x+a.y*b.y)+a.z*b.z;}
static bool separates(Point axis, const Point* six, const Point* body, double guard){
    const double norm2=dot3(axis,axis);
    if(norm2<=1.e-28)return false;
    double low=0.,high=0.;
    for(int i=1;i<3;++i){
        const double p=dot3(axis,body[i]);
        low=std::min(low,p);high=std::max(high,p);
    }
    double moving_low=dot3(axis,six[0]),moving_high=moving_low;
    for(int i=1;i<6;++i){
        const double p=dot3(axis,six[i]);
        moving_low=std::min(moving_low,p);moving_high=std::max(moving_high,p);
    }
    const double gap=std::max(moving_low-high,low-moving_high);
    return gap>0. && gap*gap>guard*guard*norm2;
}

// A moving triangle never leaves the convex hull of its six endpoints.
// On inconclusive axes the caller keeps the unmodified static and swept tests.
extern "C" __declspec(dllexport) void gpw_possible_triangles(int count,const int* row,
    const int* col,const double* current,const double* before,const double* fixed,
    double epsilon,unsigned char* possible){
    for(int k=0;k<count;++k){
        Point a[6],b[3],side[3];
        const double* f=fixed+9*col[k];
        const Point origin=vertex(f);
        double size=0.;
        for(int i=0;i<3;++i){
            a[i]=diff(vertex(before+9*row[k]+3*i),origin);
            a[i+3]=diff(vertex(current+9*row[k]+3*i),origin);
            b[i]=diff(vertex(f+3*i),origin);
            for(Point p:{a[i],a[i+3],b[i]})size=std::max(size,std::max(std::abs(p.x),std::max(std::abs(p.y),std::abs(p.z))));
        }
        // Enclose the reference's metre and barycentric edge tolerances.
        const double guard=128*epsilon*(1.+size);
        for(int i=0;i<3;++i)side[i]=diff(b[(i+1)%3],b[i]);
        bool apart=separates(cross3(side[0],side[1]),a,b,guard);
        for(int s=0;s<6 && !apart;s+=3){
            Point e[3];
            for(int i=0;i<3;++i)e[i]=diff(a[s+(i+1)%3],a[s+i]);
            apart=separates(cross3(e[0],e[1]),a,b,guard);
            for(int i=0;i<3 && !apart;++i)
                for(int j=0;j<3 && !apart;++j)apart=separates(cross3(e[i],side[j]),a,b,guard);
        }
        possible[k]=!apart;
    }
}
// For a static triangle, distances outside its Cartesian and four supporting
// slabs lower-bound the nearest-point distance. "Possible" still calls the
// production Blender BVH; this filter never supplies a normal or contact.
extern "C" __declspec(dllexport) void gpw_possible_skin(
    int n, const double* points, const double* radii, double margin, double rounding,
    const double* origin, double step, const int* shape, const int* ptr,
    const int* ids, const double* info, unsigned char* result) {
    for(int i=0;i<n;++i){
        const double* p=points+3*i;
        double r=radii[i]+rounding;
        if(r>margin || !(r>=0.)){result[i]=1;continue;}
        int cell=0;
        bool outside=false;
        for(int j=0;j<3;++j){
            double f=(p[j]-origin[j])/step;
            if(!(f>=0. && f<shape[j])){outside=true;break;}
            cell=cell*shape[j]+static_cast<int>(f);
        }
        result[i]=0;
        if(outside) continue;
        for(int q=ptr[cell];q<ptr[cell+1];++q){
            const double* t=info+22*ids[q];
            if(p[0]<t[0]-r || p[0]>t[3]+r || p[1]<t[1]-r || p[1]>t[4]+r ||
               p[2]<t[2]-r || p[2]>t[5]+r)continue;
            double plane=p[0]*t[6]+p[1]*t[7]+p[2]*t[8]-t[9];
            if(std::abs(plane)>r)continue;
            bool possible=true;
            for(int j=0;j<3;++j){
                const double* edge=t+10+4*j;
                if(p[0]*edge[0]+p[1]*edge[1]+p[2]*edge[2]-edge[3]>r){possible=false;break;}
            }
            if(possible){result[i]=1;break;}
        }
    }
}
extern "C" __declspec(dllexport) int gpw_avatar_leaves(
        int count, const int* faces, int ncloth, const double* cloth, const double* old,
        const double* lower, const double* upper, int nnodes, const double* low,
        const double* high, const double* slabs, const int* children, double eps,
        int capacity, int* triples) {
    if(count < 0 || ncloth < 1 || nnodes < 1 || capacity < 1) return -1;
    try {
        std::vector<Item> frontier, next;
        frontier.reserve(count);
        for(int i=0;i<count;++i){
            if(faces[i]<0 || faces[i]>=ncloth) return -1;
            frontier.push_back({faces[i],0});
        }
        int total=0;
        for(int level=0;!frontier.empty();++level) {
            if(level>64) return -1;
            next.clear();
            for(const Item item:frontier) {
                const int f=item.face, node=item.node;
                bool ok=true;
                for(int a=0;a<3;++a)
                    if(low[3*node+a]>upper[3*f+a]+eps || high[3*node+a]<lower[3*f+a]-eps) ok=false;
                if(!ok) continue;
                const double* s=slabs+5*node;
                double vmin=INFINITY,vmax=-INFINITY,scale=0.;
                for(int j=0;j<6;++j){
                    const double* v=(j<3?cloth:old)+9*f+3*(j%3);
                    const double x=v[0]*s[0], y=v[1]*s[1], z=v[2]*s[2];
                    double h=(x+y)+z;
                    scale=std::max(scale,std::abs(x)+std::abs(y)+std::abs(z));
                    vmin=std::min(vmin,h); vmax=std::max(vmax,h);
                }
                // In a floating-point tie let the reference decide the entire call.
                const double tol=8.*2.2204460492503131e-16*(1.+scale+std::abs(s[3])+std::abs(s[4]));
                if(std::abs(vmin-(s[4]+eps))<tol || std::abs(vmax-(s[3]-eps))<tol) return -1;
                if(vmin>s[4]+eps || vmax<s[3]-eps)continue;
                const int a=children[2*node], b=children[2*node+1];
                if(a<0){
                    if(total==capacity) return -2;
                    triples[3*total]=level; triples[3*total+1]=f; triples[3*total+2]=node;
                    ++total;
                } else {
                    if(static_cast<unsigned>(a)>=static_cast<unsigned>(nnodes) ||
                       static_cast<unsigned>(b)>=static_cast<unsigned>(nnodes) || next.size()>=1048576) return -1;
                    next.push_back({f,a}); next.push_back({f,b});
                }
            }
            frontier.swap(next);
        }
        return total;
    } catch(...) {return -1;}
}
