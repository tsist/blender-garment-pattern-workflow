// Refit the existing Morton trees, carrying the NumPy traversal order through each level.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

struct Pair { int32_t a, b; };
struct Box { double low[3], high[3]; };

static bool overlap(const Box& a, const Box& b) {
    for (int axis = 0; axis < 3; ++axis)
        if (a.low[axis] > b.high[axis] || b.low[axis] > a.high[axis]) return false;
    return true;
}

static bool shared_vertex(const int32_t* a, const int32_t* b) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if (a[i] == b[j]) return true;
    return false;
}

extern "C" __declspec(dllexport) int32_t gpw_swept_pairs(
    const double* old_points, const double* new_points, int vertices,
    const int32_t* faces, int face_count, const int32_t* leaf_faces, int pieces,
    int leaf_count, const int32_t* piece_pairs, int pair_count, int32_t* output, int capacity) {
    // -1 selects the unchanged NumPy path; -2 requests a larger output buffer.
    if (vertices < 1 || face_count < 1 || pieces < 1 || leaf_count < 1 ||
        (leaf_count & (leaf_count - 1)) || pair_count < 1 || capacity < 1) return -1;
    const int64_t slots = 2LL * leaf_count * pieces;
    if (slots * sizeof(Box) > 64LL * 1024 * 1024) return -1;
    const int stride = 2 * leaf_count;
    const double inf = std::numeric_limits<double>::infinity();
    try {
        std::vector<Box> boxes(static_cast<size_t>(slots));
        for (int p = 0; p < pieces; ++p) {
            Box* tree = boxes.data() + static_cast<size_t>(p) * stride;
            for (int i = 0; i < leaf_count; ++i) {
                Box& box = tree[leaf_count + i];
                for (int d = 0; d < 3; ++d) { box.low[d] = inf; box.high[d] = -inf; }
                const int face = leaf_faces[p * leaf_count + i];
                if (face == -1) continue;
                if (face < 0 || face >= face_count) return -1;
                for (int corner = 0; corner < 3; ++corner) {
                    const int v = faces[3 * face + corner];
                    if (v < 0 || v >= vertices) return -1;
                    for (int d = 0; d < 3; ++d) {
                        const double a = old_points[3 * v + d], b = new_points[3 * v + d];
                        if (!(std::isfinite(a) && std::isfinite(b))) return -1;
                        box.low[d] = std::min(box.low[d], std::min(a, b));
                        box.high[d] = std::max(box.high[d], std::max(a, b));
                    }
                }
            }
            for (int i = leaf_count - 1; i >= 1; --i)
                for (int d = 0; d < 3; ++d) {
                    tree[i].low[d] = std::min(tree[i*2].low[d], tree[i*2+1].low[d]);
                    tree[i].high[d] = std::max(tree[i*2].high[d], tree[i*2+1].high[d]);
                }
        }
        int count = 0;
        std::vector<Pair> frontier, next;
        for (int p = 0; p < pair_count; ++p) {
            const int a = piece_pairs[p*2], b = piece_pairs[p*2+1];
            if (a < 0 || a >= pieces || b < 0 || b >= pieces) return -1;
            const Box* left = boxes.data() + a * stride;
            const Box* right = boxes.data() + b * stride;
            if (!overlap(left[1], right[1])) continue;
            frontier.clear();
            frontier.push_back({1, 1});
            for (int level = 1; level < leaf_count && !frontier.empty(); level *= 2) {
                next.clear();
                for (int child = 0; child < 4; ++child)
                    for (const auto parent : frontier) {
                        const int i = 2 * parent.a + child / 2, j = 2 * parent.b + child % 2;
                        if (overlap(left[i], right[j])) {
                            if (next.size() >= 262144) return -1;
                            next.push_back({i, j});
                        }
                    }
                frontier.swap(next);
            }
            for (const auto hit : frontier) {
                if (a == b && hit.a >= hit.b) continue;
                const int i = leaf_faces[a*leaf_count + hit.a - leaf_count];
                const int j = leaf_faces[b*leaf_count + hit.b - leaf_count];
                if (i < 0 || j < 0) return -1;
                if (a == b && shared_vertex(faces + i*3, faces + j*3)) continue;
                if (count == capacity) return -2;
                output[count*2] = i; output[count*2+1] = j;
                ++count;
            }
        }
        return count;
    } catch (...) {
        return -1;
    }
}
