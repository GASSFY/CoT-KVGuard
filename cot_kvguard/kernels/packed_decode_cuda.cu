#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

template <int BITS>
__global__ void packed_decode_kernel(
    const at::BFloat16* __restrict__ q,
    const uint8_t* __restrict__ kc, const float* __restrict__ km, const float* __restrict__ ks,
    const uint8_t* __restrict__ vc, const float* __restrict__ vm, const float* __restrict__ vs,
    at::BFloat16* __restrict__ out,
    int B, int Hq, int Hkv, int T, int D, int groups, int bytes_per_group) {
  int pid = blockIdx.x;
  int b = pid / Hq;
  int hq = pid - b * Hq;
  int hk = hq / (Hq / Hkv);
  int d = threadIdx.x;
  if (d >= D || b >= B) return;
  __shared__ float warp_sum[4];
  __shared__ float score_s, m_s, l_s;
  float acc = 0.f;
  float qv = static_cast<float>(q[(b * Hq + hq) * D + d]);
  float m = -INFINITY, l = 0.f;
  constexpr int per_byte = 8 / BITS;
  constexpr int mask = (1 << BITS) - 1;
  for (int t = 0; t < T; ++t) {
    int row = (b * Hkv + hk) * T + t;
    int g = d / 32;
    int in = d % 32;
    int byte_id = in / per_byte;
    int shift = (in % per_byte) * BITS;
    uint8_t kb = kc[row * groups * bytes_per_group + g * bytes_per_group + byte_id];
    float kval = float((kb >> shift) & mask) * ks[row * groups + g] + km[row * groups + g];
    float partial = qv * kval;
    for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xffffffff, partial, off);
    if ((d & 31) == 0) warp_sum[d >> 5] = partial;
    __syncthreads();
    if (d == 0) {
      float s = warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3];
      score_s = s * 0.08838834764831843f;
      float nm = fmaxf(m, score_s);
      l_s = expf(m - nm) * l + expf(score_s - nm);
      m_s = nm;
    }
    __syncthreads();
    float a = expf(m - m_s);
    float w = expf(score_s - m_s);
    uint8_t vb = vc[row * groups * bytes_per_group + g * bytes_per_group + byte_id];
    float vval = float((vb >> shift) & mask) * vs[row * groups + g] + vm[row * groups + g];
    acc = acc * a + vval * w;
    m = m_s;
    l = l_s;
    __syncthreads();
  }
  out[(b * Hq + hq) * D + d] = static_cast<at::BFloat16>(acc / l);
}

// Each CTA owns a bounded token range.  The second launch combines the
// independently normalized ranges with the log-sum-exp identity.
template <int BITS>
__global__ void packed_decode_split_kernel(
    const at::BFloat16* __restrict__ q,
    const uint8_t* __restrict__ kc, const float* __restrict__ km, const float* __restrict__ ks,
    const uint8_t* __restrict__ vc, const float* __restrict__ vm, const float* __restrict__ vs,
    float* __restrict__ partial, float* __restrict__ maxima, float* __restrict__ sums,
    int Hq, int Hkv, int T, int D, int groups, int bytes_per_group, int chunks, int chunk_size) {
  const int head = blockIdx.x / chunks, chunk = blockIdx.x % chunks;
  const int b = head / Hq, hq = head % Hq, hk = hq / (Hq / Hkv);
  const int d = threadIdx.x;
  __shared__ float warp_sum[4], score_s, m_s, l_s;
  float acc = 0.f, m = -INFINITY, l = 0.f;
  const float qv = float(q[head * D + d]);
  constexpr int per_byte = 8 / BITS, mask = (1 << BITS) - 1;
  for (int t = chunk * chunk_size; t < min(T, (chunk + 1) * chunk_size); ++t) {
    const int row = (b * Hkv + hk) * T + t;
    const int g = d / 32, in = d % 32;
    const int byte_id = in / per_byte, shift = (in % per_byte) * BITS;
    const int offset = row * groups * bytes_per_group + g * bytes_per_group + byte_id;
    const int meta = row * groups + g;
    float z = qv * (float((kc[offset] >> shift) & mask) * ks[meta] + km[meta]);
    for (int off = 16; off; off >>= 1) z += __shfl_down_sync(0xffffffff, z, off);
    if ((d & 31) == 0) warp_sum[d >> 5] = z;
    __syncthreads();
    if (d == 0) {
      score_s = (warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3]) * 0.08838834764831843f;
      m_s = fmaxf(m, score_s);
      l_s = expf(m - m_s) * l + expf(score_s - m_s);
    }
    __syncthreads();
    const float a = expf(m - m_s), w = expf(score_s - m_s);
    const float vval = float((vc[offset] >> shift) & mask) * vs[meta] + vm[meta];
    acc = acc * a + vval * w;
    m = m_s; l = l_s;
    __syncthreads();
  }
  const int idx = head * chunks + chunk;
  partial[idx * D + d] = acc;
  if (d == 0) { maxima[idx] = m; sums[idx] = l; }
}

__global__ void combine_split_kernel(const float* __restrict__ partial,
    const float* __restrict__ maxima, const float* __restrict__ sums,
    at::BFloat16* __restrict__ out, int chunks, int D) {
  const int head = blockIdx.x, d = threadIdx.x;
  float m = -INFINITY;
  for (int c = 0; c < chunks; ++c) m = fmaxf(m, maxima[head * chunks + c]);
  float acc = 0.f, denom = 0.f;
  for (int c = 0; c < chunks; ++c) {
    const int idx = head * chunks + c;
    const float w = expf(maxima[idx] - m);
    acc += partial[idx * D + d] * w;
    denom += sums[idx] * w;
  }
  out[head * D + d] = at::BFloat16(acc / denom);
}

template <int VBITS>
__global__ void mixed_affine_decode_kernel(
    const at::BFloat16* __restrict__ q,
    const uint8_t* __restrict__ kc, const float* __restrict__ km, const float* __restrict__ ks,
    const uint8_t* __restrict__ kbits,
    const uint8_t* __restrict__ vc, const float* __restrict__ vm, const float* __restrict__ vs,
    const uint8_t* __restrict__ vbits,
    at::BFloat16* __restrict__ out, int B, int Hq, int Hkv, int T, int D, int G) {
  const int pid = blockIdx.x;
  const int b = pid / Hq, hq = pid % Hq, hk = hq / (Hq / Hkv);
  const int d = threadIdx.x;
  __shared__ float sums[4], score_s, m_s, l_s;
  float acc = 0.f, m = -INFINITY, l = 0.f;
  const float qv = float(q[(b * Hq + hq) * D + d]);
  for (int t = 0; t < T; ++t) {
    const int g = t / 32, ti = t % 32;
    const int kbit = kbits[hk * D + d];
    const int kper = 8 / kbit, kmask = (1 << kbit) - 1;
    const int kbase = (((hk * D + d) * G + g) * 32);
    const uint8_t kb = kc[kbase + ti / kper];
    const int kshift = (ti % kper) * kbit;
    const int kmidx = (hk * D + d) * G + g;
    const float kval = float((kb >> kshift) & kmask) * ks[kmidx] + km[kmidx];
    float z = qv * kval;
    for (int off = 16; off; off >>= 1) z += __shfl_down_sync(0xffffffff, z, off);
    if ((d & 31) == 0) sums[d >> 5] = z;
    __syncthreads();
    if (d == 0) {
      const float score = (sums[0] + sums[1] + sums[2] + sums[3]) * 0.08838834764831843f;
      const float nm = fmaxf(m, score);
      l_s = expf(m - nm) * l + expf(score - nm);
      m_s = nm; score_s = score;
    }
    __syncthreads();
    const int tg = t / 32, cg = d / 32, local_d = d % 32;
    const int tile = (hk * 4 + tg) * 4 + cg;
    const int vbit = vbits[tile], vper = 8 / vbit, vmask = (1 << vbit) - 1;
    const int base = (tile * 32 + ti) * 16;
    const int byte_id = local_d / vper, shift = (local_d % vper) * vbit;
    const uint8_t vb = vc[base + byte_id];
    const int vi = tile * 32 + ti;
    const float vval = float((vb >> shift) & vmask) * vs[vi] + vm[vi];
    const float a = expf(m - m_s), w = expf(score_s - m_s);
    acc = acc * a + vval * w;
    m = m_s; l = l_s;
    __syncthreads();
  }
  out[(b * Hq + hq) * D + d] = at::BFloat16(acc / l);
}

torch::Tensor mixed_affine_decode_cuda(torch::Tensor q, torch::Tensor kc,
    torch::Tensor km, torch::Tensor ks, torch::Tensor kbits,
    torch::Tensor vc, torch::Tensor vm, torch::Tensor vs, torch::Tensor vbits,
    int64_t hkv) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16, "q must be CUDA BF16");
  TORCH_CHECK(q.dim() == 4 && q.size(2) == 1 && q.size(3) == 128, "q must be [B,Hq,1,128]");
  const int B=q.size(0), Hq=q.size(1), D=128, G=km.size(2), T=G*32;
  TORCH_CHECK(Hq % hkv == 0, "GQA head counts must divide");
  auto out=torch::empty({B,Hq,D},q.options());
  auto stream=at::cuda::getDefaultCUDAStream();
  dim3 grid(B*Hq), block(128);
#define LAUNCH_MIXED(V) mixed_affine_decode_kernel<V><<<grid,block,0,stream>>>(q.data_ptr<at::BFloat16>(),kc.data_ptr<uint8_t>(),km.data_ptr<float>(),ks.data_ptr<float>(),kbits.data_ptr<uint8_t>(),vc.data_ptr<uint8_t>(),vm.data_ptr<float>(),vs.data_ptr<float>(),vbits.data_ptr<uint8_t>(),out.data_ptr<at::BFloat16>(),B,Hq,hkv,T,D,G)
  LAUNCH_MIXED(2);
#undef LAUNCH_MIXED
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

__global__ void decode_v_tiles_kernel(const uint8_t* codes, const float* mins,
    const float* scales, const uint8_t* bits, at::BFloat16* out, int H) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int total = H * 128 * 128;
  if (i >= total) return;
  int d = i % 128, t = (i / 128) % 128, h = i / (128 * 128);
  int tg = t / 32, cg = d / 32, ti = t % 32, ci = d % 32;
  int b = bits[(h * 4 + tg) * 4 + cg];
  int per = 8 / b, byte_id = ci / per, shift = (ci % per) * b;
  int base = ((((h * 4 + tg) * 4 + cg) * 32 + ti) * 16);
  uint8_t code = (codes[base + byte_id] >> shift) & ((1 << b) - 1);
  int meta = ((h * 4 + tg) * 4 + cg) * 32 + ti;
  out[i] = static_cast<at::BFloat16>(float(code) * scales[meta] + mins[meta]);
}

torch::Tensor decode_v_tiles_cuda(torch::Tensor codes, torch::Tensor mins,
    torch::Tensor scales, torch::Tensor bits) {
  int H = codes.size(0);
  auto out = torch::empty({1, H, 128, 128}, mins.options().dtype(at::kBFloat16));
  int total = H * 128 * 128;
  decode_v_tiles_kernel<<<(total + 255) / 256, 256>>>(codes.data_ptr<uint8_t>(), mins.data_ptr<float>(), scales.data_ptr<float>(), bits.data_ptr<uint8_t>(), out.data_ptr<at::BFloat16>(), H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor packed_decode_cuda(
    torch::Tensor q, torch::Tensor kc, torch::Tensor km, torch::Tensor ks,
    torch::Tensor vc, torch::Tensor vm, torch::Tensor vs, int64_t hkv, int64_t bits) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16, "q must be CUDA BF16");
  TORCH_CHECK(q.dim() == 4 && q.size(2) == 1 && q.size(3) == 128, "q shape must be [B,H,1,128]");
  TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
  TORCH_CHECK(bits == 2 || bits == 4, "bits must be 2 or 4");
  TORCH_CHECK(hkv > 0 && q.size(1) % hkv == 0, "GQA head counts must divide");
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous() && km.is_contiguous() && ks.is_contiguous()
      && vm.is_contiguous() && vs.is_contiguous(), "packed buffers must be contiguous");
  int B = q.size(0), Hq = q.size(1), D = 128, T;
  int groups = km.size(1);
  int bytes = kc.size(2);
  T = kc.numel() / (B * hkv * groups * bytes);
  TORCH_CHECK(T > 0 && kc.numel() == B * hkv * T * groups * bytes, "invalid packed K shape");
  auto out = torch::empty({B, Hq, D}, q.options());
  dim3 grid(B * Hq), block(128);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (T >= 256) {
    constexpr int chunk_size = 128;
    const int chunks = (T + chunk_size - 1) / chunk_size;
    auto partial = torch::empty({B * Hq, chunks, D}, q.options().dtype(at::kFloat));
    auto maxima = torch::empty({B * Hq, chunks}, q.options().dtype(at::kFloat));
    auto sums = torch::empty_like(maxima);
    dim3 split_grid(B * Hq * chunks);
#define SPLIT_ARGS q.data_ptr<at::BFloat16>(),kc.data_ptr<uint8_t>(),km.data_ptr<float>(),ks.data_ptr<float>(),vc.data_ptr<uint8_t>(),vm.data_ptr<float>(),vs.data_ptr<float>(),partial.data_ptr<float>(),maxima.data_ptr<float>(),sums.data_ptr<float>(),Hq,hkv,T,D,groups,bytes,chunks,chunk_size
    if (bits == 2) packed_decode_split_kernel<2><<<split_grid,block,0,stream>>>(SPLIT_ARGS);
    else packed_decode_split_kernel<4><<<split_grid,block,0,stream>>>(SPLIT_ARGS);
#undef SPLIT_ARGS
    combine_split_kernel<<<grid,block,0,stream>>>(partial.data_ptr<float>(),maxima.data_ptr<float>(),sums.data_ptr<float>(),out.data_ptr<at::BFloat16>(),chunks,D);
  } else {
    if (bits == 2) packed_decode_kernel<2><<<grid, block, 0, stream>>>(q.data_ptr<at::BFloat16>(), kc.data_ptr<uint8_t>(), km.data_ptr<float>(), ks.data_ptr<float>(), vc.data_ptr<uint8_t>(), vm.data_ptr<float>(), vs.data_ptr<float>(), out.data_ptr<at::BFloat16>(), B,Hq,hkv,T,D,groups,bytes);
    else packed_decode_kernel<4><<<grid, block, 0, stream>>>(q.data_ptr<at::BFloat16>(), kc.data_ptr<uint8_t>(), km.data_ptr<float>(), ks.data_ptr<float>(), vc.data_ptr<uint8_t>(), vm.data_ptr<float>(), vs.data_ptr<float>(), out.data_ptr<at::BFloat16>(), B,Hq,hkv,T,D,groups,bytes);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("packed_decode", &packed_decode_cuda);
  m.def("decode_v_tiles", &decode_v_tiles_cuda);
  m.def("mixed_affine_decode", &mixed_affine_decode_cuda);
}
