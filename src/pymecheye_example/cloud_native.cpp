// High-performance C++17 exact float64 point-cloud voxelization and
// 26-connectivity 3D voxel connected components, extracted from ai_trim.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define CLOUD_NATIVE_EXPORT __declspec(dllexport)
#else
#define CLOUD_NATIVE_EXPORT
#endif

extern "C" {

// Single-pass exact float64 CPU voxelizer using dynamic 12-bit LSD radix sort.
// Produces bit-exact float64 centroids, RGB colors, voxel keys, deterministic
// representative pixel indices, and reverse pixel mapping.
// Returns:
//   >= 0 : unique voxel count (V)
//   -1   : invalid arguments or allocation failure
//   -2   : voxel key exceeded 21-bit packed range (caller should fall back)
CLOUD_NATIVE_EXPORT int voxelize_cloud_exact_f64(
    const double* raw_pts_f64,
    const uint8_t* img_u8,
    int N,
    int is_gray,
    double voxel_size_mm,
    int* out_valid_count,
    double* out_vpts_f64,
    float* out_vpts_f32,
    float* out_vcolors_f32,
    int32_t* out_vkeys_i32,
    int64_t* out_vrep_i64,
    int64_t* out_rev_map_i64) {
  if (N <= 0 || !(voxel_size_mm > 0.0) || !std::isfinite(voxel_size_mm) ||
      raw_pts_f64 == nullptr || img_u8 == nullptr || out_vpts_f64 == nullptr ||
      out_vpts_f32 == nullptr || out_vcolors_f32 == nullptr ||
      out_vkeys_i32 == nullptr || out_vrep_i64 == nullptr ||
      out_rev_map_i64 == nullptr) {
    if (out_valid_count != nullptr) *out_valid_count = 0;
    return -1;
  }

  try {
    static std::mutex s_vox_mtx;
    static std::vector<uint64_t> s_key_a, s_key_b;
    static std::vector<int32_t> s_idx_a, s_idx_b;
    std::lock_guard<std::mutex> lock(s_vox_mtx);

    if (static_cast<int>(s_idx_a.size()) < N) {
      s_idx_a.resize(static_cast<size_t>(N));
    }
    int32_t* idx_a = s_idx_a.data();

    // Pass 1: filter valid points, compute exact float64 min(x, y, z), init rev_map = -1
    double min_x = 1e300, min_y = 1e300, min_z = 1e300;
    int count = 0;
    for (int i = 0; i < N; ++i) {
      out_rev_map_i64[i] = -1;
      const size_t base = static_cast<size_t>(i) * 3;
      const double x = raw_pts_f64[base + 0];
      const double y = raw_pts_f64[base + 1];
      const double z = raw_pts_f64[base + 2];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
      if (x * x + y * y + z * z <= 1e-12) continue;
      if (x < min_x) min_x = x;
      if (y < min_y) min_y = y;
      if (z < min_z) min_z = z;
      idx_a[count++] = i;
    }
    if (out_valid_count != nullptr) *out_valid_count = count;
    if (count == 0) {
      return 0;
    }

    if (static_cast<int>(s_key_a.size()) < count) {
      s_key_a.resize(static_cast<size_t>(count));
      s_key_b.resize(static_cast<size_t>(count));
      s_idx_b.resize(static_cast<size_t>(count));
    }
    uint64_t* key_a = s_key_a.data();
    uint64_t* key_b = s_key_b.data();
    int32_t* idx_b = s_idx_b.data();

    // Pass 2: exact float64 voxel keys with double-range check before int64_t cast
    constexpr int64_t kMaxKey21 = (1LL << 21) - 1;
    constexpr double kMaxKey21D = static_cast<double>(kMaxKey21);
    int64_t max_kx = 0, max_ky = 0, max_kz = 0;
    for (int k = 0; k < count; ++k) {
      const size_t idx = static_cast<size_t>(idx_a[k]);
      const double fx = std::floor((raw_pts_f64[idx * 3 + 0] - min_x) / voxel_size_mm);
      const double fy = std::floor((raw_pts_f64[idx * 3 + 1] - min_y) / voxel_size_mm);
      const double fz = std::floor((raw_pts_f64[idx * 3 + 2] - min_z) / voxel_size_mm);
      if (!(fx >= 0.0 && fx <= kMaxKey21D) ||
          !(fy >= 0.0 && fy <= kMaxKey21D) ||
          !(fz >= 0.0 && fz <= kMaxKey21D)) {
        return -2;
      }
      const int64_t kx = static_cast<int64_t>(fx);
      const int64_t ky = static_cast<int64_t>(fy);
      const int64_t kz = static_cast<int64_t>(fz);
      if (kx > max_kx) max_kx = kx;
      if (ky > max_ky) max_ky = ky;
      if (kz > max_kz) max_kz = kz;
      key_a[k] = (static_cast<uint64_t>(kx) << 42) |
                 (static_cast<uint64_t>(ky) << 21) |
                 static_cast<uint64_t>(kz);
    }

    // Pass 3: stable LSD radix sort (12-bit buckets when axis < 4096)
    struct RadixPass {
      int shift;
      int bits;
    };
    RadixPass passes[6];
    int num_passes = 0;
    auto add_axis_passes = [&](int base_shift, int64_t max_val) {
      if (max_val == 0) return;
      if (max_val < 4096) {
        passes[num_passes++] = {base_shift, 12};
      } else {
        passes[num_passes++] = {base_shift, 11};
        passes[num_passes++] = {base_shift + 11, 10};
      }
    };
    add_axis_passes(0, max_kz);
    add_axis_passes(21, max_ky);
    add_axis_passes(42, max_kx);

    uint32_t hist[4096];
    uint64_t* src_k = key_a;
    uint64_t* dst_k = key_b;
    int32_t* src_i = idx_a;
    int32_t* dst_i = idx_b;

    for (int p = 0; p < num_passes; ++p) {
      const int shift = passes[p].shift;
      const int n_buckets = 1 << passes[p].bits;
      const uint64_t mask = static_cast<uint64_t>(n_buckets - 1);
      std::memset(hist, 0, static_cast<size_t>(n_buckets) * sizeof(uint32_t));
      for (int k = 0; k < count; ++k) {
        ++hist[(src_k[k] >> shift) & mask];
      }
      uint32_t offset = 0;
      for (int b = 0; b < n_buckets; ++b) {
        uint32_t c = hist[b];
        hist[b] = offset;
        offset += c;
      }
      for (int k = 0; k < count; ++k) {
        const uint64_t kv = src_k[k];
        const uint32_t pos = hist[(kv >> shift) & mask]++;
        dst_k[pos] = kv;
        dst_i[pos] = src_i[k];
      }
      std::swap(src_k, dst_k);
      std::swap(src_i, dst_i);
    }

    // Pass 4: aggregate exact float64 centroids, RGB colors, nearest representative, rev_map
    constexpr float kInv255 = 1.0f / 255.0f;
    constexpr uint64_t kMask21 = (1ULL << 21) - 1ULL;
    int v = 0;
    int s = 0;
    while (s < count) {
      const uint64_t key = src_k[s];
      int e = s + 1;
      while (e < count && src_k[e] == key) {
        ++e;
      }
      const size_t v3 = static_cast<size_t>(v) * 3;
      out_vkeys_i32[v3 + 0] = static_cast<int32_t>(key >> 42);
      out_vkeys_i32[v3 + 1] = static_cast<int32_t>((key >> 21) & kMask21);
      out_vkeys_i32[v3 + 2] = static_cast<int32_t>(key & kMask21);

      if (e == s + 1) {
        const int32_t idx = src_i[s];
        const size_t uidx = static_cast<size_t>(idx);
        const double px = raw_pts_f64[uidx * 3 + 0];
        const double py = raw_pts_f64[uidx * 3 + 1];
        const double pz = raw_pts_f64[uidx * 3 + 2];
        out_vpts_f64[v3 + 0] = px;
        out_vpts_f64[v3 + 1] = py;
        out_vpts_f64[v3 + 2] = pz;
        out_vpts_f32[v3 + 0] = static_cast<float>(px);
        out_vpts_f32[v3 + 1] = static_cast<float>(py);
        out_vpts_f32[v3 + 2] = static_cast<float>(pz);
        if (is_gray) {
          const float g = static_cast<float>(img_u8[uidx]) * kInv255;
          out_vcolors_f32[v3 + 0] = g;
          out_vcolors_f32[v3 + 1] = g;
          out_vcolors_f32[v3 + 2] = g;
        } else {
          out_vcolors_f32[v3 + 0] = static_cast<float>(img_u8[uidx * 3 + 2]) * kInv255;
          out_vcolors_f32[v3 + 1] = static_cast<float>(img_u8[uidx * 3 + 1]) * kInv255;
          out_vcolors_f32[v3 + 2] = static_cast<float>(img_u8[uidx * 3 + 0]) * kInv255;
        }
        out_vrep_i64[v] = static_cast<int64_t>(idx);
        out_rev_map_i64[uidx] = static_cast<int64_t>(v);
      } else {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        uint64_t cr = 0, cg = 0, cb = 0;
        for (int t = s; t < e; ++t) {
          const size_t uidx = static_cast<size_t>(src_i[t]);
          sx += raw_pts_f64[uidx * 3 + 0];
          sy += raw_pts_f64[uidx * 3 + 1];
          sz += raw_pts_f64[uidx * 3 + 2];
          if (is_gray) {
            cr += img_u8[uidx];
          } else {
            cr += img_u8[uidx * 3 + 2];
            cg += img_u8[uidx * 3 + 1];
            cb += img_u8[uidx * 3 + 0];
          }
          out_rev_map_i64[uidx] = static_cast<int64_t>(v);
        }
        const double inv_n = 1.0 / static_cast<double>(e - s);
        const double mx = sx * inv_n;
        const double my = sy * inv_n;
        const double mz = sz * inv_n;
        out_vpts_f64[v3 + 0] = mx;
        out_vpts_f64[v3 + 1] = my;
        out_vpts_f64[v3 + 2] = mz;
        out_vpts_f32[v3 + 0] = static_cast<float>(mx);
        out_vpts_f32[v3 + 1] = static_cast<float>(my);
        out_vpts_f32[v3 + 2] = static_cast<float>(mz);
        const double scale_c = inv_n * (1.0 / 255.0);
        if (is_gray) {
          const float g = std::min(1.0f, static_cast<float>(static_cast<double>(cr) * scale_c));
          out_vcolors_f32[v3 + 0] = g;
          out_vcolors_f32[v3 + 1] = g;
          out_vcolors_f32[v3 + 2] = g;
        } else {
          out_vcolors_f32[v3 + 0] = std::min(1.0f, static_cast<float>(static_cast<double>(cr) * scale_c));
          out_vcolors_f32[v3 + 1] = std::min(1.0f, static_cast<float>(static_cast<double>(cg) * scale_c));
          out_vcolors_f32[v3 + 2] = std::min(1.0f, static_cast<float>(static_cast<double>(cb) * scale_c));
        }
        double best_dsq = 1e300;
        int32_t best_idx = src_i[s];
        for (int t = s; t < e; ++t) {
          const int32_t idx = src_i[t];
          const size_t uidx = static_cast<size_t>(idx);
          const double dx = raw_pts_f64[uidx * 3 + 0] - mx;
          const double dy = raw_pts_f64[uidx * 3 + 1] - my;
          const double dz = raw_pts_f64[uidx * 3 + 2] - mz;
          const double dsq = dx * dx + dy * dy + dz * dz;
          if (dsq < best_dsq) {
            best_dsq = dsq;
            best_idx = idx;
          }
        }
        out_vrep_i64[v] = static_cast<int64_t>(best_idx);
      }
      ++v;
      s = e;
    }
    return v;
  } catch (...) {
    return -1;
  }
}

// Single-pass exact float64 3D voxel quantization + 26-connectivity Union-Find.
// Uses O(N + V) memory and assigns component IDs deterministically in ascending
// lexicographic (kx, ky, kz) order.
// Returns:
//   >= 0 : unique voxel count (V)
//   -1   : invalid arguments or allocation failure
//   -2   : voxel key exceeded 21-bit packed range (caller should fall back)
CLOUD_NATIVE_EXPORT int voxel_3d_connected_components_f64(
    const double* points_f64,
    int N,
    double voxel_size_mm,
    int* out_comp_count,
    double* out_origin_f64,
    int32_t* out_pt_to_vox_i32,
    int32_t* out_vkeys_i32,
    int32_t* out_vcounts_i32,
    int32_t* out_vcomp_i32) {
  if (N < 0 || !(voxel_size_mm > 0.0) || !std::isfinite(voxel_size_mm) ||
      out_comp_count == nullptr || out_origin_f64 == nullptr) {
    return -1;
  }
  if (N == 0) {
    *out_comp_count = 0;
    out_origin_f64[0] = out_origin_f64[1] = out_origin_f64[2] = 0.0;
    return 0;
  }
  if (points_f64 == nullptr || out_pt_to_vox_i32 == nullptr ||
      out_vkeys_i32 == nullptr || out_vcounts_i32 == nullptr ||
      out_vcomp_i32 == nullptr) {
    return -1;
  }

  try {
    static std::mutex s_cc_mtx;
    static std::vector<uint64_t> s_key_a, s_key_b, s_uniq_keys;
    static std::vector<int32_t> s_idx_a, s_idx_b, s_parent, s_rank, s_remap;
    std::lock_guard<std::mutex> lock(s_cc_mtx);

    double min_x = 1e300, min_y = 1e300, min_z = 1e300;
    for (int i = 0; i < N; ++i) {
      const size_t base = static_cast<size_t>(i) * 3;
      const double x = points_f64[base + 0];
      const double y = points_f64[base + 1];
      const double z = points_f64[base + 2];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        return -1;
      }
      if (x < min_x) min_x = x;
      if (y < min_y) min_y = y;
      if (z < min_z) min_z = z;
    }
    out_origin_f64[0] = min_x;
    out_origin_f64[1] = min_y;
    out_origin_f64[2] = min_z;

    if (static_cast<int>(s_key_a.size()) < N) {
      s_key_a.resize(static_cast<size_t>(N));
      s_key_b.resize(static_cast<size_t>(N));
      s_idx_a.resize(static_cast<size_t>(N));
      s_idx_b.resize(static_cast<size_t>(N));
    }
    uint64_t* key_a = s_key_a.data();
    uint64_t* key_b = s_key_b.data();
    int32_t* idx_a = s_idx_a.data();
    int32_t* idx_b = s_idx_b.data();

    constexpr int64_t kMaxKey21 = (1LL << 21) - 1;
    constexpr double kMaxKey21D = static_cast<double>(kMaxKey21);
    int64_t max_kx = 0, max_ky = 0, max_kz = 0;
    for (int i = 0; i < N; ++i) {
      const size_t base = static_cast<size_t>(i) * 3;
      const double fx = std::floor((points_f64[base + 0] - min_x) / voxel_size_mm);
      const double fy = std::floor((points_f64[base + 1] - min_y) / voxel_size_mm);
      const double fz = std::floor((points_f64[base + 2] - min_z) / voxel_size_mm);
      if (!(fx >= 0.0 && fx <= kMaxKey21D) ||
          !(fy >= 0.0 && fy <= kMaxKey21D) ||
          !(fz >= 0.0 && fz <= kMaxKey21D)) {
        return -2;
      }
      const int64_t kx = static_cast<int64_t>(fx);
      const int64_t ky = static_cast<int64_t>(fy);
      const int64_t kz = static_cast<int64_t>(fz);
      if (kx > max_kx) max_kx = kx;
      if (ky > max_ky) max_ky = ky;
      if (kz > max_kz) max_kz = kz;
      key_a[i] = (static_cast<uint64_t>(kx) << 42) |
                 (static_cast<uint64_t>(ky) << 21) |
                 static_cast<uint64_t>(kz);
      idx_a[i] = i;
    }

    struct RadixPass {
      int shift;
      int bits;
    };
    RadixPass passes[6];
    int num_passes = 0;
    auto add_axis_passes = [&](int base_shift, int64_t max_val) {
      if (max_val == 0) return;
      if (max_val < 4096) {
        passes[num_passes++] = {base_shift, 12};
      } else {
        passes[num_passes++] = {base_shift, 11};
        passes[num_passes++] = {base_shift + 11, 10};
      }
    };
    add_axis_passes(0, max_kz);
    add_axis_passes(21, max_ky);
    add_axis_passes(42, max_kx);

    uint32_t hist[4096];
    uint64_t* src_k = key_a;
    uint64_t* dst_k = key_b;
    int32_t* src_i = idx_a;
    int32_t* dst_i = idx_b;

    for (int p = 0; p < num_passes; ++p) {
      const int shift = passes[p].shift;
      const int n_buckets = 1 << passes[p].bits;
      const uint64_t mask = static_cast<uint64_t>(n_buckets - 1);
      std::memset(hist, 0, static_cast<size_t>(n_buckets) * sizeof(uint32_t));
      for (int k = 0; k < N; ++k) {
        ++hist[(src_k[k] >> shift) & mask];
      }
      uint32_t offset = 0;
      for (int b = 0; b < n_buckets; ++b) {
        uint32_t c = hist[b];
        hist[b] = offset;
        offset += c;
      }
      for (int k = 0; k < N; ++k) {
        const uint64_t kv = src_k[k];
        const uint32_t pos = hist[(kv >> shift) & mask]++;
        dst_k[pos] = kv;
        dst_i[pos] = src_i[k];
      }
      std::swap(src_k, dst_k);
      std::swap(src_i, dst_i);
    }

    s_uniq_keys.clear();
    constexpr uint64_t kMask21 = (1ULL << 21) - 1ULL;
    int v = 0;
    int s = 0;
    while (s < N) {
      const uint64_t key = src_k[s];
      int e = s + 1;
      while (e < N && src_k[e] == key) {
        ++e;
      }
      s_uniq_keys.push_back(key);
      const size_t v3 = static_cast<size_t>(v) * 3;
      out_vkeys_i32[v3 + 0] = static_cast<int32_t>(key >> 42);
      out_vkeys_i32[v3 + 1] = static_cast<int32_t>((key >> 21) & kMask21);
      out_vkeys_i32[v3 + 2] = static_cast<int32_t>(key & kMask21);
      out_vcounts_i32[v] = e - s;
      for (int k = s; k < e; ++k) {
        out_pt_to_vox_i32[src_i[k]] = v;
      }
      ++v;
      s = e;
    }

    const int V = v;
    if (static_cast<int>(s_parent.size()) < V) {
      s_parent.resize(static_cast<size_t>(V));
      s_rank.resize(static_cast<size_t>(V));
      s_remap.resize(static_cast<size_t>(V));
    }
    int32_t* parent = s_parent.data();
    int32_t* rank = s_rank.data();
    int32_t* remap = s_remap.data();
    for (int i = 0; i < V; ++i) {
      parent[i] = i;
      rank[i] = 0;
      remap[i] = -1;
    }

    auto find_root = [&](int32_t x) {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    };
    auto unite = [&](int32_t a, int32_t b) {
      int32_t ra = find_root(a);
      int32_t rb = find_root(b);
      if (ra == rb) return;
      if (rank[ra] < rank[rb]) {
        std::swap(ra, rb);
      }
      parent[rb] = ra;
      if (rank[ra] == rank[rb]) {
        ++rank[ra];
      }
    };

    const uint64_t* ukeys = s_uniq_keys.data();
    auto probe_z_run = [&](int32_t cur_v, int64_t nx, int64_t ny, int64_t kz) {
      if (nx < 0 || ny < 0 || nx > max_kx || ny > max_ky) return;
      const int64_t z_lo = kz > 0 ? (kz - 1) : 0;
      const int64_t z_hi = kz + 1 <= max_kz ? (kz + 1) : max_kz;
      const uint64_t base_xy =
          (static_cast<uint64_t>(nx) << 42) | (static_cast<uint64_t>(ny) << 21);
      const uint64_t key_lo = base_xy | static_cast<uint64_t>(z_lo);
      const uint64_t key_hi = base_xy | static_cast<uint64_t>(z_hi);
      const uint64_t* it = std::lower_bound(ukeys + cur_v + 1, ukeys + V, key_lo);
      while (it < ukeys + V && *it <= key_hi) {
        unite(cur_v, static_cast<int32_t>(it - ukeys));
        ++it;
      }
    };

    for (int i = 0; i < V; ++i) {
      const uint64_t key = ukeys[i];
      const int64_t kx = static_cast<int64_t>(key >> 42);
      const int64_t ky = static_cast<int64_t>((key >> 21) & kMask21);
      const int64_t kz = static_cast<int64_t>(key & kMask21);
      if (i + 1 < V && ukeys[i + 1] == key + 1ULL) {
        unite(i, i + 1);
      }
      probe_z_run(i, kx, ky + 1, kz);
      probe_z_run(i, kx + 1, ky - 1, kz);
      probe_z_run(i, kx + 1, ky, kz);
      probe_z_run(i, kx + 1, ky + 1, kz);
    }

    int next_comp = 0;
    for (int i = 0; i < V; ++i) {
      const int32_t root = find_root(i);
      int32_t label = remap[root];
      if (label < 0) {
        label = next_comp++;
        remap[root] = label;
      }
      out_vcomp_i32[i] = label;
    }
    *out_comp_count = next_comp;
    return V;
  } catch (...) {
    return -1;
  }
}

}  // extern "C"
