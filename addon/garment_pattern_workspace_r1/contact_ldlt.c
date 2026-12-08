/* Sparse symmetric positive-definite contact solve. Inputs use checked, sorted
   upper-triangular CSC columns. The output holds the strict lower triangle
   column by column, plus a separate diagonal. All storage belongs to Python. */
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>

#define API __declspec(dllexport)

/* Greedy minimum-degree elimination on the graph of material vertices.
   Rows are dense bit sets, columns/coefficients of the numerical SPD system
   are left untouched. Equal degrees are resolved by the vertex number. */
static unsigned bit_count(uint64_t bits) {
    bits -= (bits >> 1) & UINT64_C(0x5555555555555555);
    bits = (bits & UINT64_C(0x3333333333333333)) + ((bits >> 2) & UINT64_C(0x3333333333333333));
    bits = (bits + (bits >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    return (unsigned)((bits * UINT64_C(0x0101010101010101)) >> 56);
}

API int gpw_min_degree(int n, int entries, const int64_t *rows,
                       const int64_t *cols, int32_t *order) {
    if (n <= 0 || n > 8192 || entries < 0) return 0;
    const int words = (n+63)/64;
    uint64_t *graph = calloc((size_t)n*words, sizeof(*graph));
    int *degree = calloc(n, sizeof(*degree));
    if (!graph || !degree) {free(graph); free(degree); return 0;}
    for (int k=0; k<entries; ++k) {
        if (rows[k]<0 || cols[k]<0 || rows[k]>=3*n || cols[k]>=3*n) {
            free(graph); free(degree); return 0;
        }
        int a=(int)(rows[k]/3), b=(int)(cols[k]/3);
        if (a>=b) continue;
        uint64_t mask=UINT64_C(1) << (b%64);
        uint64_t *link=&graph[(size_t)a*words+b/64];
        if (*link & mask) continue;
        *link |= mask;
        graph[(size_t)b*words+a/64] |= UINT64_C(1) << (a%64);
        ++degree[a]; ++degree[b];
    }
    for (int k=0; k<n; ++k) {
        int best=INT_MAX, first=-1;
        for (int j=0; j<n; ++j) {
            if (degree[j]<best) {best=degree[j]; first=j;}
        }
        order[k]=first;
        degree[first]=INT_MAX;
        const uint64_t *adj=graph+(size_t)first*words;
        for (int j=0; j<n; ++j) {
            if (!(adj[j/64] & (UINT64_C(1)<<(j%64)))) continue;
            uint64_t *other=graph+(size_t)j*words;
            int links=0;
            for (int w=0; w<words; ++w) {
                other[w] |= adj[w];
                links += bit_count(other[w]);
            }
            other[j/64] &= ~(UINT64_C(1) << (j%64));
            other[first/64] &= ~(UINT64_C(1) << (first%64));
            degree[j]=links-2;
        }
    }
    free(graph); free(degree); return 1;
}

API void gpw_symbolic(int n, const int *ptr, const int *row, int *parent,
                      int *count, int *visited) {
    for (int k = 0; k < n; ++k) {
        parent[k] = -1;
        visited[k] = k;
        count[k] = 0;
        for (int p = ptr[k]; p < ptr[k+1]; ++p) {
            int i = row[p];
            while (visited[i] != k) {
                visited[i] = k;
                if (parent[i] == -1) parent[i] = k;
                ++count[i];
                i = parent[i];
            }
        }
    }
}

API int gpw_factor(int n, const int *ptr, const int *row, const double *value,
                   const int *parent, const int *lower_ptr,
                   int *lower_row, double *lower, double *diag,
                   double *work, int *vis, int *count, int *path) {
    for (int k = 0; k < n; ++k) {
        int top = n;
        count[k] = 0;
        vis[k] = k;
        for (int p = ptr[k]; p < ptr[k+1]; ++p) {
            int i = row[p];
            work[i] = value[p];  /* Unique entries. */
            int length = 0;
            while (vis[i] != k) {
                path[length++] = i;
                vis[i] = k;
                i = parent[i];
            }
            while (length) path[--top] = path[--length];
        }
        double pivot = work[k];
        work[k] = 0.0;
        while (top < n) {
            int j = path[top++];
            double y = work[j];
            work[j] = 0.0;
            int end = lower_ptr[j] + count[j];
            if (end >= lower_ptr[j+1]) return -1;
            for (int p = lower_ptr[j]; p < end; ++p)
                work[lower_row[p]] -= lower[p] * y;
            double l = y / diag[j];
            pivot -= l * y;
            lower_row[end] = k;
            lower[end] = l;
            ++count[j];
        }
        if (!(pivot > 0.0) || !isfinite(pivot)) return k + 1;
        diag[k] = pivot;
    }
    return 0;
}

API void gpw_solve(int n, const int *ptr, const int *row, const double *lower,
                   const double *diag, double *x) {
    for (int j = 0; j < n; ++j) {
        double t = x[j];
        for (int p = ptr[j]; p < ptr[j+1]; ++p)
            x[row[p]] -= lower[p] * t;
    }
    for (int j = 0; j < n; ++j) x[j] /= diag[j];
    for (int j = n-1; j >= 0; --j) {
        double t = x[j];
        for (int p = ptr[j]; p < ptr[j+1]; ++p) t -= lower[p] * x[row[p]];
        x[j] = t;
    }
}

API void gpw_product(int nr, const int *ptr, const int *col, const double *v,
                     const double *x, double *out, int transpose) {
    for (int r = 0; r < nr; ++r) {
        if (transpose) {
            for (int p = ptr[r]; p < ptr[r+1]; ++p) out[col[p]] += v[p] * x[r];
        } else {
            double sum = 0.0;
            for (int p = ptr[r]; p < ptr[r+1]; ++p) sum += v[p] * x[col[p]];
            out[r] = sum;
        }
    }
}

/* Identical arithmetic order at each cloth degree of freedom. Match columns once
   at factor creation; use a shared row lookup for their forward substitution. */
static int compatible_columns(int j, const int *ptr, const int *row) {
    int begin = ptr[j], next = ptr[j+1], end = ptr[j+2];
    if (next-begin != end-next+1 || row[begin] != j+1) return 0;
    return memcmp(row+begin+1, row+next, (size_t)(end-next)*sizeof(int))==0;
}

API void gpw_panel_widths(int n, const int *ptr, const int *row, int *widths) {
    for (int j=0; j<n;) {
        int w=1;
        while (w<3 && j+w<n && compatible_columns(j+w-1,ptr,row)) ++w;
        widths[j]=w;
        j+=w;
    }
}

API void gpw_panel_solve(int n, const int *ptr, const int *row,
                         const double *lower, const double *diag,
                         const int *widths, double *x) {
    for (int j=0; j<n;) {
        const int w=widths[j], begin=ptr[j];
        const double a=x[j];
        if (w==3) {
            const int p1=ptr[j+1], p2=ptr[j+2];
            const double b=x[j+1]-lower[begin]*a;
            double c=x[j+2]-lower[begin+1]*a;
            c-=lower[p1]*b;
            x[j+1]=b; x[j+2]=c;
            for (int p=p2, i=begin+2, k=p1+1; p<ptr[j+3]; ++p,++i,++k) {
                int dest=row[p];
                double v=x[dest]-lower[i]*a;
                v-=lower[k]*b;
                x[dest]=v-lower[p]*c;
            }
        } else if (w==2) {
            const int p1=ptr[j+1];
            const double b=x[j+1]-lower[begin]*a;
            x[j+1]=b;
            for (int p=p1,i=begin+1; p<ptr[j+2]; ++p,++i) {
                int dest=row[p];
                double v=x[dest]-lower[i]*a;
                x[dest]=v-lower[p]*b;
            }
        } else {
            for (int p=begin;p<ptr[j+1];++p) x[row[p]]-=lower[p]*a;
        }
        j+=w;
    }
    for (int j=0;j<n;++j) x[j]/=diag[j];
    for (int j=n-1;j>=0;--j) {
        double v=x[j];
        for (int p=ptr[j];p<ptr[j+1];++p) v-=lower[p]*x[row[p]];
        x[j]=v;
    }
}
