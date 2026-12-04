#if defined(NAM_ENABLE_A2_FAST)

  #include "a2_planar.h"

  #if defined(NAM_A2_PLANAR)

    #include <algorithm>
    #include <array>
    #include <cstddef>
    #include <cstring>
    #include <iterator>
    #include <memory>
    #include <sstream>
    #include <stdexcept>
    #include <string>
    #include <utility>
    #include <vector>

    #if defined(NAM_A2_PLANAR_X86)
      #include <immintrin.h>
      #if defined(__GNUC__) || defined(__clang__)
        #include <cpuid.h>
      #else
        #include <intrin.h>
      #endif
      #if defined(_WIN32)
        // For IsWow64Process2 alone: see translated_on_arm64().
        #ifndef WIN32_LEAN_AND_MEAN
          #define WIN32_LEAN_AND_MEAN
        #endif
        #ifndef NOMINMAX
          #define NOMINMAX
        #endif
        #include <windows.h>
        #ifndef IMAGE_FILE_MACHINE_ARM64
          #define IMAGE_FILE_MACHINE_ARM64 0xAA64
        #endif
      #endif
    #else
      #include <arm_neon.h>
    #endif

    #include "a2_fast.h"

// =============================================================================
// Planar kernels for the A2 fast path.
//
// Written in NEON. On x86-64 the same code runs on SSE2, through the shim
// further down that defines the NEON operations it uses; wherever this file
// says "FMA", that build multiplies and then adds, as its reference does.
//
// Both kernels are bit-identical to the A2FastModel<Channels> they replace, over
// the whole of a 523,808-frame test render. That is the point of the design, so
// it is worth being precise about how it is achieved, because the two channel
// counts get there by reproducing two *different* orders of arithmetic --
// a2_fast itself branches, and so does this.
//
// The shared idea: planar layout. a2_fast stores history column-major, the
// channels of one frame adjacent, and a SIMD register naturally spans channels.
// Here each channel gets its own plane, so a register holds four consecutive
// *frames* of one channel and each lane independently runs a2_fast's per-frame
// scalar chain. No cross-lane reduction ever happens, so no reassociation
// happens, so the bits do not move.
//
// Channels == 3 reproduces a2_fast's hand-written scalar 3x3 GEMV: bias first,
// then per tap the three input channels in increasing order, all contracted into
// FMAs, mixin contracted too.
//
// Channels == 8 reproduces what a2_fast's Eigen expressions actually compute:
//
//     per tap k:  t_i = 0;  for j = 0..7:  t_i = fma(W_k(i,j), x_k(j), t_i)
//     then:       z_i = 0;  for k:         z_i = z_i + t_i^(k)
//                 z_i = z_i + bias_i
//                 z_i = z_i + (mixin_i * cond)     <- product then add, two roundings
//                 z_i = LeakyReLU(z_i)
//                 head_sum_i = head_sum_i + z_i
//                 u_i = 0;  for j:  u_i = fma(L(i,j), z_j, u_i)
//                 lin_i = (lin_i + u_i) + l1x1_b_i
//
// That per-tap partial `t`, summed into `z` only at the end of the tap, is the
// part that is easy to get wrong: folding the taps into one chain (the obvious
// thing to write) is a different association and does move the bits. The order
// above was established by comparing candidate orderings bit-for-bit against
// Eigen's own output across 224 (block size, kernel size, trial) combinations,
// not by assumption.
//
// The tuning constants below (frame tile widths, head tile, ring strategy) were
// each swept independently on an Apple M2 against the full-length render; the
// values chosen are the measured optima and the comments say what they trade.
// They do not affect the output, only the speed.
// =============================================================================

namespace nam
{
namespace wavenet
{
namespace a2_fast
{

namespace
{

// -----------------------------------------------------------------------------
// The two instruction sets, reconciled
//
// AArch64 multiply-accumulates against a *lane* of a loaded weight vector --
// vfmaq_laneq_f32 and friends. ARMv7's VFPv4 has no VFMA-by-scalar encoding at
// all, so none of the by-element forms exist. The replacement is not the same
// thing spelled differently: on a machine with 16 Q registers rather than 32,
// the right move is not to hold the weight vector at all, but to broadcast each
// weight straight out of memory as it is used (vld1q_dup_f32, one instruction).
//
// Both spellings are exact, for three reasons:
//
//   1. A splat is a bit-copy. The multiplicand the FMA sees is the identical
//      float32 the lane-addressed form would have seen; no rounding is added.
//   2. vfmaq_f32 is VFMA.F32 -- one rounding, exactly as vfmaq_laneq_f32 is.
//   3. Lane independence is untouched: each lane still runs one frame's chain in
//      a2_fast's order, so nothing is reassociated.
//
// LaneWeights is what keeps the two shapes behind one call site, so the kernels
// below are written once. On AArch64 it holds the weight vectors and indexes
// them by lane, compiling to exactly the instructions this file emitted before
// ARMv7 was added -- that path is byte for byte what it was. On ARMv7 it holds
// only the pointer.
// -----------------------------------------------------------------------------

// The kernel's premise is that the accumulators stay in registers across the tap
// loop, which stops being true the moment a tile helper is left out of line: the
// accumulator arrays are passed by reference, so a call boundary spills them.
//
// ARMv7: GCC inlines these on its own. Clang, measured on this target, does not
// -- it leaves the helpers out of line and spends 164 loads and 39 stores to do
// 87 FMAs, which costs most of the win. Forcing the decision is free where the
// compiler was going to make it anyway.
//
// x86-64: MSVC is the compiler that needs telling. Left to choose, it is 13%
// slower on A2-Lite and 3% slower on A2-Full; GCC and Clang measure the
// same either way.
    #if defined(NAM_A2_PLANAR_X86) && defined(_MSC_VER) && !defined(__clang__)
      #define NAM_A2_PLANAR_INLINE __forceinline
    #elif defined(NAM_A2_PLANAR_A32) || defined(NAM_A2_PLANAR_X86)
      #define NAM_A2_PLANAR_INLINE inline __attribute__((always_inline))
    #else
      #define NAM_A2_PLANAR_INLINE inline
    #endif

// ARMv7 and x86-64 share the two shapes that follow from having 16 registers
// and no multiply-accumulate against one element of a vector: weights are
// broadcast from memory at the point of use, and the C=8 conv is a plain loop
// nest. Tile widths are not part of this; they are set per target below.
    #if defined(NAM_A2_PLANAR_A32) || defined(NAM_A2_PLANAR_X86)
      #define NAM_A2_PLANAR_BROADCAST 1
    #endif

    #if defined(NAM_A2_PLANAR_X86)
// -----------------------------------------------------------------------------
// x86-64: the NEON operations the kernels are written in, in SSE2
//
// The kernels below are one engine, and this is what lets them stay one: rather
// than a second copy of every loop with different intrinsics in it, the eleven
// operations they use are defined here under the names they already have. None
// of this is compiled for ARM.
//
// Each is the same-width SSE2 operation except vfmaq_f32, and that one is the
// whole point. On ARM it is a fused multiply-add because the reference's own
// arithmetic is fused there. On x86-64 at its SSE2 baseline there is no FMA
// instruction for a compiler to contract into, so a2_fast's scalar branch
// computes round(round(a * b) + c), and so does Eigen's pmadd, which without
// EIGEN_VECTORIZE_FMA is padd(pmul(a, b), c). Reproducing the reference
// therefore means rounding twice here too. Each lane of mulps and addps is the
// IEEE single-precision operation the scalar mulss and addss are, under the
// same MXCSR, so a lane still runs one frame's chain exactly as a2_fast runs
// it.
//
// The header's gate is what keeps that premise true: it closes if AVX or FMA is
// enabled for the build, because either one changes what the reference computes.
// -----------------------------------------------------------------------------
using float32x4_t = __m128;
using uint32x4_t = __m128;

NAM_A2_PLANAR_INLINE float32x4_t vdupq_n_f32(float v)
{
  return _mm_set1_ps(v);
}
NAM_A2_PLANAR_INLINE float32x4_t vld1q_f32(const float* p)
{
  return _mm_loadu_ps(p);
}
NAM_A2_PLANAR_INLINE float32x4_t vld1q_dup_f32(const float* p)
{
  return _mm_set1_ps(*p);
}
NAM_A2_PLANAR_INLINE void vst1q_f32(float* p, float32x4_t v)
{
  _mm_storeu_ps(p, v);
}
/// Only lanes 0 to 2 are ever stored: see store() below.
NAM_A2_PLANAR_INLINE void vst1q_lane_f32(float* p, float32x4_t v, int lane)
{
  if (lane == 0)
    _mm_store_ss(p, v);
  else if (lane == 1)
    _mm_store_ss(p, _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 1, 1, 1)));
  else
    _mm_store_ss(p, _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 2, 2, 2)));
}
NAM_A2_PLANAR_INLINE float32x4_t vaddq_f32(float32x4_t a, float32x4_t b)
{
  return _mm_add_ps(a, b);
}
NAM_A2_PLANAR_INLINE float32x4_t vmulq_f32(float32x4_t a, float32x4_t b)
{
  return _mm_mul_ps(a, b);
}
NAM_A2_PLANAR_INLINE float32x4_t vmulq_n_f32(float32x4_t a, float s)
{
  return _mm_mul_ps(a, _mm_set1_ps(s));
}
/// acc + a * b, rounded twice. Deliberately not fused: see above.
NAM_A2_PLANAR_INLINE float32x4_t vfmaq_f32(float32x4_t acc, float32x4_t a, float32x4_t b)
{
  return _mm_add_ps(acc, _mm_mul_ps(a, b));
}
NAM_A2_PLANAR_INLINE uint32x4_t vcltq_f32(float32x4_t a, float32x4_t b)
{
  return _mm_cmplt_ps(a, b);
}
/// Bitwise select: `t` where the mask is set, `f` elsewhere.
NAM_A2_PLANAR_INLINE float32x4_t vbslq_f32(uint32x4_t mask, float32x4_t t, float32x4_t f)
{
  return _mm_or_ps(_mm_and_ps(mask, t), _mm_andnot_ps(mask, f));
}

// -----------------------------------------------------------------------------
// x86-64, eight lanes
//
// The same per-lane chains on 256-bit registers: eight frames of one channel
// to a register instead of four. Still a multiply and then an add, never
// fused, so each lane computes what an SSE2 lane computes.
//
// The build stays at its SSE2 baseline -- the header's gate still requires
// that, because it is what fixes the reference's arithmetic. Only the
// functions marked NAM_A2_PLANAR_AVX are compiled for AVX, and they are
// reached only after the processor has said it has it, and only for a block
// of eight frames or more: each call ends in a vzeroupper, which is not worth
// paying for nothing. They take every whole run of eight frames from the
// front of a block and the four-lane code takes what is left, so a model that
// may run them and one that may not differ in speed and in nothing else.
// -----------------------------------------------------------------------------
      #if defined(_MSC_VER) && !defined(__clang__)
        // MSVC compiles AVX intrinsics in any translation unit.
        #define NAM_A2_PLANAR_AVX
        #define NAM_A2_PLANAR_AVX_INLINE __forceinline
      #else
        #define NAM_A2_PLANAR_AVX __attribute__((target("avx")))
        #define NAM_A2_PLANAR_AVX_INLINE inline __attribute__((always_inline, target("avx")))
      #endif

// GCC 13 unrolls the short constant-trip loops of these kernels completely and
// then loads every broadcast weight of the unrolled body before the first
// product, which is more registers than there are; the weights go to the stack
// and come back. Kept as loops, a pass holds only the weights it is using.
      #if defined(__GNUC__) && !defined(__clang__)
        #define NAM_A2_PLANAR_KEEP_LOOP _Pragma("GCC unroll 1")
      #else
        #define NAM_A2_PLANAR_KEEP_LOOP
      #endif

/// acc + a * b, rounded twice, eight lanes.
NAM_A2_PLANAR_AVX_INLINE __m256 madd8(__m256 acc, __m256 a, __m256 b)
{
  return _mm256_add_ps(acc, _mm256_mul_ps(a, b));
}
/// LeakyReLU: the same compare and select as the four-lane form.
NAM_A2_PLANAR_AVX_INLINE __m256 leaky8(__m256 a, __m256 zero, __m256 slope)
{
  return _mm256_blendv_ps(a, _mm256_mul_ps(a, slope), _mm256_cmp_ps(a, zero, _CMP_LT_OS));
}

/// CPUID leaf `leaf`, subleaf 0, into eax/ebx/ecx/edx. False if the processor
/// has no such leaf.
bool cpuid(unsigned leaf, unsigned (&r)[4])
{
      #if defined(__GNUC__) || defined(__clang__)
  return __get_cpuid_count(leaf, 0, &r[0], &r[1], &r[2], &r[3]) != 0;
      #else
  int v[4];
  __cpuid(v, 0);
  if (static_cast<unsigned>(v[0]) < leaf)
    return false;
  __cpuidex(v, static_cast<int>(leaf), 0);
  for (int i = 0; i < 4; i++)
    r[i] = static_cast<unsigned>(v[i]);
  return true;
      #endif
}

/// Whether this processor should run the eight-lane kernels.
///
/// They need AVX and an operating system that saves the upper halves of the
/// registers, and nothing else: every instruction in them is an AVX one. The
/// test is for AVX2 all the same, as the nearest thing CPUID has to "256-bit
/// arithmetic is worth using here". The AVX parts without AVX2 are Sandy
/// Bridge and Ivy Bridge, and AMD's Bulldozer line and Jaguar; the AMD ones
/// run a 256-bit operation as two 128-bit halves and so have nothing to gain,
/// and none of them has been measured.
bool cpu_runs_wide()
{
  unsigned r[4] = {0, 0, 0, 0};
  if (!cpuid(1, r))
    return false;
  const unsigned need = (1u << 27) | (1u << 28); // ECX: OSXSAVE, AVX
  if ((r[2] & need) != need)
    return false;
      #if defined(__GNUC__) || defined(__clang__)
  unsigned lo = 0, hi = 0;
  __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0)); // xgetbv
      #else
  const unsigned lo = static_cast<unsigned>(_xgetbv(0));
      #endif
  if ((lo & 6u) != 6u) // XCR0: XMM and YMM state both enabled
    return false;
  if (!cpuid(7, r))
    return false;
  return (r[1] & (1u << 5)) != 0; // EBX: AVX2
}

      #if defined(_WIN32)
/// Whether this x86-64 process runs translated on an ARM64 machine, under
/// Windows' x64 emulation (Prism). The emulator reports AVX2, so
/// cpu_runs_wide() says yes there, and whether eight lanes pay off is then up
/// to how it translates them: see a2_planar_selects_wide().
///
/// IsWow64Process2 is the call that tells. To an emulated x64 process it
/// gives IMAGE_FILE_MACHINE_ARM64 as the native machine, where
/// GetNativeSystemInfo says AMD64 and CPUID says what the emulator chooses
/// (AuthenticAMD, "Virtual CPU", no hypervisor bit, on Windows 11 26200). It
/// is looked up rather than linked so that a build still loads on a Windows
/// older than 10 1709, which has no such call and no emulator either.
bool translated_on_arm64()
{
  using IsWow64Process2Fn = BOOL(WINAPI*)(HANDLE, USHORT*, USHORT*);
  const HMODULE kernel32 = GetModuleHandleW(L"kernel32.dll");
  if (kernel32 == nullptr)
    return false;
  // Through a pointer to a function of no arguments: the cast GCC accepts
  // without -Wcast-function-type.
  const auto is_wow64_process2 = reinterpret_cast<IsWow64Process2Fn>(
    reinterpret_cast<void (*)()>(GetProcAddress(kernel32, "IsWow64Process2")));
  if (is_wow64_process2 == nullptr)
    return false;
  USHORT process = 0, native = 0;
  return is_wow64_process2(GetCurrentProcess(), &process, &native) && native == IMAGE_FILE_MACHINE_ARM64;
}
      #endif

/// The head at eight lanes, for either model: every whole group of eight
/// frames in the block. Returns how many frames it covered; the four-lane head
/// takes the rest.
///
/// One chain per vector, bias first, then per tap the channels in increasing
/// order: what head_forward() runs per four frames. The chain is 16 x C adds
/// long and each waits on the one before, so four run side by side where the
/// block has 32 frames to give them, and two where it has 16.
///
/// `hw` holds a tap's C weights every `wstride` floats.
template <int C>
NAM_A2_PLANAR_AVX int head_wide(const float* const* p, const int* hb, const float* hw, int wstride, const float* head_b,
                                const float* head_scale, float* out, int N)
{
  const __m256 bias = _mm256_broadcast_ss(head_b);
  const __m256 scale = _mm256_broadcast_ss(head_scale);
  int f = 0;
  for (; f + 32 <= N; f += 32)
  {
    __m256 y0 = bias, y1 = bias, y2 = bias, y3 = bias;
    for (int k = 0; k < kHeadKernelSize; k++)
    {
      const float* wk = hw + static_cast<size_t>(k) * wstride;
      const int base = hb[k] + f;
      NAM_A2_PLANAR_KEEP_LOOP
      for (int j = 0; j < C; j++)
      {
        const __m256 w = _mm256_broadcast_ss(wk + j);
        const float* x = p[j] + base;
        y0 = madd8(y0, _mm256_loadu_ps(x), w);
        y1 = madd8(y1, _mm256_loadu_ps(x + 8), w);
        y2 = madd8(y2, _mm256_loadu_ps(x + 16), w);
        y3 = madd8(y3, _mm256_loadu_ps(x + 24), w);
      }
    }
    _mm256_storeu_ps(out + f, _mm256_mul_ps(y0, scale));
    _mm256_storeu_ps(out + f + 8, _mm256_mul_ps(y1, scale));
    _mm256_storeu_ps(out + f + 16, _mm256_mul_ps(y2, scale));
    _mm256_storeu_ps(out + f + 24, _mm256_mul_ps(y3, scale));
  }
  if (f + 16 <= N)
  {
    __m256 y0 = bias, y1 = bias;
    for (int k = 0; k < kHeadKernelSize; k++)
    {
      const float* wk = hw + static_cast<size_t>(k) * wstride;
      const int base = hb[k] + f;
      NAM_A2_PLANAR_KEEP_LOOP
      for (int j = 0; j < C; j++)
      {
        const __m256 w = _mm256_broadcast_ss(wk + j);
        const float* x = p[j] + base;
        y0 = madd8(y0, _mm256_loadu_ps(x), w);
        y1 = madd8(y1, _mm256_loadu_ps(x + 8), w);
      }
    }
    _mm256_storeu_ps(out + f, _mm256_mul_ps(y0, scale));
    _mm256_storeu_ps(out + f + 8, _mm256_mul_ps(y1, scale));
    f += 16;
  }
  if (f + 8 <= N)
  {
    __m256 y = bias;
    for (int k = 0; k < kHeadKernelSize; k++)
    {
      const float* wk = hw + static_cast<size_t>(k) * wstride;
      const int base = hb[k] + f;
      NAM_A2_PLANAR_KEEP_LOOP
      for (int j = 0; j < C; j++)
        y = madd8(y, _mm256_loadu_ps(p[j] + base), _mm256_broadcast_ss(wk + j));
    }
    _mm256_storeu_ps(out + f, _mm256_mul_ps(y, scale));
    f += 8;
  }
  // The four-lane code that runs next is not VEX-encoded.
  _mm256_zeroupper();
  return f;
}
    #endif // NAM_A2_PLANAR_X86

/// A run of 4*NV weights, delivered to the multiplier the way the target
/// prefers. Every index is a template parameter, never a runtime value: on
/// AArch64 the lane is encoded in the instruction, and on ARMv7 and x86-64 the
/// offset is folded into the load.
///
/// "One rounding" below is the ARM count. On x86-64 a product is one rounding
/// and the sum that follows it is another, in the reference and here alike.
template <int NV>
struct LaneWeights
{
  static constexpr int kFloats = 4 * NV;

  const float* p;
    #if !defined(NAM_A2_PLANAR_BROADCAST)
  float32x4_t v[NV];
    #endif

  NAM_A2_PLANAR_INLINE explicit LaneWeights(const float* q)
  : p(q)
  {
    #if !defined(NAM_A2_PLANAR_BROADCAST)
    for (int u = 0; u < NV; u++)
      v[u] = vld1q_f32(q + 4 * u);
    #endif
  }

  /// Weight I broadcast to every lane.
  template <int I>
  NAM_A2_PLANAR_INLINE float32x4_t dup() const
  {
    static_assert(I >= 0 && I < kFloats, "weight index out of range");
    #if defined(NAM_A2_PLANAR_BROADCAST)
    return vld1q_dup_f32(p + I);
    #else
    return vdupq_laneq_f32(v[I / 4], I % 4);
    #endif
  }

  /// acc + s * w[I], one rounding.
  template <int I>
  NAM_A2_PLANAR_INLINE float32x4_t fma(float32x4_t acc, float32x4_t s) const
  {
    static_assert(I >= 0 && I < kFloats, "weight index out of range");
    #if defined(NAM_A2_PLANAR_BROADCAST)
    return vfmaq_f32(acc, s, vld1q_dup_f32(p + I));
    #else
    return vfmaq_laneq_f32(acc, s, v[I / 4], I % 4);
    #endif
  }

  /// s * w[I], one rounding. Seeds a chain where an FMA against zero would
  /// otherwise be needed; both are one rounding of w*x, so this is exact either
  /// way and just saves the init.
  template <int I>
  NAM_A2_PLANAR_INLINE float32x4_t mul(float32x4_t s) const
  {
    static_assert(I >= 0 && I < kFloats, "weight index out of range");
    #if defined(NAM_A2_PLANAR_BROADCAST)
    return vmulq_f32(s, vld1q_dup_f32(p + I));
    #else
    return vmulq_laneq_f32(s, v[I / 4], I % 4);
    #endif
  }
};

/// Force `v` to be a rounded value before it is used again.
///
/// The C=8 layer body computes the mixin as a product and then a separate add --
/// two roundings, because that is what Eigen does. Under -ffp-contract=fast
/// (GCC's default) nothing stops the compiler folding that pair into one vfma,
/// which is one rounding and different bits.
///
/// This is measured rather than defensive, and only on ARMv7: an ordering probe
/// against Eigen under arm-linux-gnueabihf-g++ matches 224/224 at
/// -ffp-contract=off and 11/224 at =fast, with the conv stage unaffected either
/// way. AArch64 was checked and does not contract here, so the barrier is not
/// applied there -- those kernels are measured as they stand.
///
/// Turning contraction off globally would be the wrong fix: a2_fast's C=3 branch
/// *depends* on the compiler contracting a*b+c, which is the whole bit-identity
/// premise at that width. So contraction stays on and is blocked here, locally,
/// at exactly the point a2_fast rounds twice.
///
/// x86-64 needs no barrier: the gate admits only builds with no FMA instruction
/// to fold the pair into.
///
/// Compiles to nothing; "w" is the VFP/NEON register constraint on ARM.
NAM_A2_PLANAR_INLINE float32x4_t round_now(float32x4_t v)
{
    #if defined(NAM_A2_PLANAR_A32)
  __asm__("" : "+w"(v));
    #endif
  return v;
}

/// Floats of slack after every buffer a kernel loads from. The last one to
/// three frames of a block run through a four-frame kernel, which loads up to
/// three frames past the block; only the block's own lanes are ever stored.
constexpr int kLoadPad = 4;

/// Store the first Lanes frames of `v`.
template <int Lanes>
NAM_A2_PLANAR_INLINE void store(float* dst, float32x4_t v)
{
  if constexpr (Lanes == 4)
    vst1q_f32(dst, v);
  else
  {
    vst1q_lane_f32(dst, v, 0);
    if constexpr (Lanes > 1)
      vst1q_lane_f32(dst + 1, v, 1);
    if constexpr (Lanes > 2)
      vst1q_lane_f32(dst + 2, v, 2);
  }
}

// -----------------------------------------------------------------------------
// Weights
//
// Parsed in exactly A2FastModel::_load_weights' order -- which is the generic
// WaveNet's order -- into exactly its layout, so the two engines are fed
// identical numbers and only the kernel differs.
// -----------------------------------------------------------------------------
template <int C>
struct PlanarLayerWeights
{
  int kernel_size = 0;
  int dilation = 0;
  int max_lookback = 0; // (kernel_size - 1) * dilation

  /// kernel_size * C * C floats. Tap k, output i, input j lives at [k*C*C + j*C + i].
  std::vector<float> conv_w;
  std::array<float, C> conv_b{};
  /// Input mixin (condition size 1 -> C), no bias.
  std::array<float, C> mixin_w{};
  /// layer1x1 (C -> C), column-major: [j*C + i] is bottleneck j to output i.
  std::array<float, C * C> l1x1_w{};
  std::array<float, C> l1x1_b{};
};

template <int C>
struct PlanarWeights
{
  /// Rechannel (input size 1 -> C), no bias.
  std::array<float, C> rechannel_w{};
  std::array<PlanarLayerWeights<C>, kNumLayers> layers;
  /// Head rechannel (C -> 1), kernel 16. At tap k the matrix is 1 x C.
  std::array<std::array<float, C>, kHeadKernelSize> head_w{};
  float head_b = 0.0f;
  /// The trailing float of the stream, which overrides the JSON head_scale.
  float head_scale = 1.0f;
};

template <int C>
PlanarWeights<C> parse_weights(const std::vector<float>& weights)
{
  PlanarWeights<C> out;

  auto it = weights.begin();
  const auto end = weights.end();
  auto take = [&]() -> float {
    if (it == end)
      throw std::runtime_error("A2PlanarModel: weight stream exhausted");
    return *it++;
  };

  for (int i = 0; i < C; i++)
    out.rechannel_w[i] = take();

  for (int li = 0; li < kNumLayers; li++)
  {
    PlanarLayerWeights<C>& L = out.layers[li];
    L.kernel_size = kKernelSizes[li];
    L.dilation = kDilations[li];
    L.max_lookback = (L.kernel_size - 1) * L.dilation;
    const int K = L.kernel_size;

    // Conv1D read order: for i in out, for j in in, for k in taps.
    L.conv_w.assign(static_cast<size_t>(K) * C * C, 0.0f);
    for (int i = 0; i < C; i++)
      for (int j = 0; j < C; j++)
        for (int k = 0; k < K; k++)
          L.conv_w[static_cast<size_t>(k) * C * C + static_cast<size_t>(j) * C + i] = take();
    for (int i = 0; i < C; i++)
      L.conv_b[i] = take();

    for (int i = 0; i < C; i++)
      L.mixin_w[i] = take();

    // Conv1x1 read order: for i in out, for j in in.
    for (int i = 0; i < C; i++)
      for (int j = 0; j < C; j++)
        L.l1x1_w[static_cast<size_t>(j) * C + i] = take();
    for (int i = 0; i < C; i++)
      L.l1x1_b[i] = take();
  }

  for (int j = 0; j < C; j++)
    for (int k = 0; k < kHeadKernelSize; k++)
      out.head_w[k][j] = take();
  out.head_b = take();
  out.head_scale = take();

  if (it != end)
  {
    std::stringstream ss;
    ss << "A2PlanarModel: weight stream has " << std::distance(it, end) << " trailing values";
    throw std::runtime_error(ss.str());
  }

  return out;
}

/// Receptive field, counted exactly as A2FastModel counts it, so the planar
/// models warm up over the same number of samples as the code they replace.
int planar_prewarm_samples()
{
  int prewarm = 1;
  for (int li = 0; li < kNumLayers; li++)
    prewarm += (kKernelSizes[li] - 1) * kDilations[li];
  prewarm += kHeadKernelSize - 1;
  return prewarm;
}

// -----------------------------------------------------------------------------
// Planar history ring: C channel planes side by side, one linear buffer each,
// written forward and memmoved back when it runs out.
//
// This is a2_fast's NAM_A2_RING_MODE=0 strategy, in planar layout. Four
// strategies were measured -- power-of-two with an eagerly mirrored tail
// (a2_fast's shipped default), power-of-two with a lazy mirror, exactly-sized
// with a lazy mirror, and this one -- and linear+rewind won for both channel
// counts once the residual writes go straight into the next layer's ring. It
// has no mirror to maintain, no masking on reads, and every read is contiguous;
// it pays instead with an occasional large memmove, amortised over many blocks
// by the 2*lookback sizing.
//
// ARMv7 re-ran that sweep and agrees at C=3, emphatically: linear+rewind is
// 1.378x against a2_fast where the eager mirror is 1.322x, the largest single
// gain available after the tile width. On a 32 KB L1D the mirror's per-block
// memcpy across all 23 layers is not merely overhead, it is eviction.
//
// At C=8 the same sweep put the lazy mirror marginally ahead -- 1.312x against
// linear's 1.309x -- and that difference is kept out of this file deliberately.
// It is 0.2%, against a run-to-run spread of 0.5% on the same board, so it is
// below what the measurement can resolve; carrying a second ring implementation
// into shipped code to chase it would be buying complexity with noise.
// -----------------------------------------------------------------------------
template <int C>
struct PlanarRing
{
  std::vector<float> data;
  int cap = 0; ///< columns per plane
  int stride = 0; ///< distance between channel planes (== cap here)
  int wpos = 0;
  int lookback = 0;

  void reset(int max_lookback, int max_buffer)
  {
    lookback = max_lookback;
    cap = 2 * max_lookback + max_buffer;
    stride = cap;
    data.assign(static_cast<size_t>(C) * stride + kLoadPad, 0.0f);
    wpos = max_lookback;
  }

  float* plane(int c) { return data.data() + static_cast<size_t>(c) * stride; }
  const float* plane(int c) const { return data.data() + static_cast<size_t>(c) * stride; }

  /// Make room for an n-frame write, rewinding if it would not fit.
  void prepare(int n)
  {
    if (wpos + n > cap)
    {
      for (int c = 0; c < C; c++)
        std::memmove(plane(c), plane(c) + (wpos - lookback), static_cast<size_t>(lookback) * sizeof(float));
      wpos = lookback;
    }
  }

  /// Where an n-frame block is written. Always one contiguous run.
  float* write_ptr(int c) { return plane(c) + wpos; }

  void commit(int n) { wpos += n; }

  /// First column of an n-frame read looking `lookback_frames` further back than
  /// the block just written.
  int tap(int lookback_frames, int n) const { return wpos - n - lookback_frames; }
};

// -----------------------------------------------------------------------------
// Prewarm-state cache, planar equivalent of A2FastModel's. A ring holding
// steady-state silence has every column equal to the last one written, so
// caching that one column per channel plane is enough to rebuild the whole
// ring later without reprocessing silence.
// -----------------------------------------------------------------------------
template <int C, typename Cache>
void CacheRingState(const PlanarRing<C>& ring, Cache& cache)
{
  const int last_column = ring.wpos - 1;
  for (int c = 0; c < C; c++)
    cache[c] = ring.plane(c)[last_column];
}

template <int C, typename Cache>
void RestoreRingFromCache(PlanarRing<C>& ring, const Cache& cache)
{
  for (int c = 0; c < C; c++)
  {
    float* p = ring.plane(c);
    std::fill(p, p + ring.cap, cache[c]);
  }
  ring.wpos = ring.lookback;
}

// =============================================================================
// Channels == 3 (A2-Lite)
//
// Reproduces a2_fast's `if constexpr (Channels == 3)` branch: the fully
// unrolled scalar 3x3 GEMV, bias-seeded at tap 0, inputs in increasing order,
// mixin contracted into an FMA, then LeakyReLU, head_sum, layer1x1 residual.
// Each NEON lane runs that chain for its own frame.
//
// Per conv tap this is 3 loads and 9 vfmaq_laneq_f32 per 4 frames, against
// a2_fast's 9 scalar FMAs per frame.
// =============================================================================

/// Frames per tile, swept separately on each architecture because the answer is
/// not close.
///
/// AArch64: twelve accumulator registers at 32 (3 channels x 8 vectors), which
/// is where the sweep peaked -- 8/16/32/64 measured 1.39x/1.56x/1.75x/1.46x
/// against a2_fast. 64 spills.
///
/// ARMv7: the ladder inverts. 2/4/8/12/16/32 measured
/// 0.888x/1.116x/1.242x/1.086x/1.006x/0.954x, so AArch64's 32 is *slower than
/// a2_fast* here. Counting registers says why. The live set is
///
///     z accumulators C*T/lanes + t accumulators C*T/lanes + input T/lanes + 1
///
/// which at C=3, tile 8, 4 lanes is 6 + 6 + 2 + 1 = 15 of the 16 Q registers
/// this machine has; tile 12 needs 22. The measured spill counts turn over at
/// exactly that step: 0.48 memory operations per FMA at tile 8, 1.13 at 12.
/// Tile 8 is the last rung that fits, and it is the peak.
///
/// x86-64: the same 16 registers and the same count, and 8 again, though not
/// for want of a faster rung. Measured on an i5-8500T at 64-frame blocks,
/// against a2_fast: GCC 13.3 read 1.42x/2.05x/2.09x/2.20x/2.14x over
/// 4/8/12/16/32, Clang 18.1 1.79x/2.12x/2.15x/1.92x over 4/8/16/32. The ladder
/// is far flatter past 8 than ARMv7's, and 16 is ahead of 8 on blocks it
/// divides: by 5% to 6% under GCC, 1% to 3% under Clang, nothing under MSVC
/// 19.44. On a block it does not divide, the frames left over drop to
/// four-frame tiles, and on a small block that costs more than was won: 46%,
/// 13% and 9% slower than 8 under GCC at 8-, 24- and 40-frame blocks. The host
/// picks the block size, so 8 it is.
    #if defined(NAM_A2_PLANAR_A32) || defined(NAM_A2_PLANAR_X86)
constexpr int kLiteTile = 8;
    #else
constexpr int kLiteTile = 32;
    #endif
constexpr int kLiteVecs = kLiteTile / 4;

/// One layer's weights, padded to four lanes so each group of three is a single
/// vector load addressed by lane.
struct LiteLayer
{
  int kernel_size = 0;
  int dilation = 0;
  int max_lookback = 0;
  /// kernel_size x 12 floats: nine weights then three pad, per tap.
  std::vector<float> conv_w;
  std::array<float, 4> conv_b{};
  std::array<float, 4> mixin_w{};
  /// Twelve floats: nine layer1x1 weights then three pad.
  std::array<float, 12> l1x1_w{};
  std::array<float, 4> l1x1_b{};
};

class A2PlanarLite : public DSP
{
  static constexpr int C = 3;
  using Ring = PlanarRing<C>;

public:
    #if defined(NAM_A2_PLANAR_X86)
  /// \param wide Run the eight-lane kernels on blocks long enough for them.
  A2PlanarLite(const std::vector<float>& weights, double expected_sample_rate, bool wide)
  : A2PlanarLite(weights, expected_sample_rate)
  {
    _wide = wide;
  }
    #endif

  A2PlanarLite(const std::vector<float>& weights, double expected_sample_rate)
  : DSP(/*in_channels=*/1, /*out_channels=*/1, expected_sample_rate)
  , _w(parse_weights<C>(weights))
  , _prewarm_samples(planar_prewarm_samples())
  {
    for (int li = 0; li < kNumLayers; li++)
    {
      const PlanarLayerWeights<C>& L = _w.layers[li];
      LiteLayer& P = _p[li];
      P.kernel_size = L.kernel_size;
      P.dilation = L.dilation;
      P.max_lookback = L.max_lookback;

      P.conv_w.assign(static_cast<size_t>(L.kernel_size) * 12, 0.0f);
      for (int k = 0; k < L.kernel_size; k++)
        for (int e = 0; e < 9; e++)
          P.conv_w[static_cast<size_t>(k) * 12 + e] = L.conv_w[static_cast<size_t>(k) * 9 + e];

      for (int i = 0; i < C; i++)
      {
        P.conv_b[i] = L.conv_b[i];
        P.mixin_w[i] = L.mixin_w[i];
        P.l1x1_b[i] = L.l1x1_b[i];
      }
      for (int e = 0; e < 9; e++)
        P.l1x1_w[e] = L.l1x1_w[e];
    }

    _head_w4.assign(static_cast<size_t>(kHeadKernelSize) * 4, 0.0f);
    for (int k = 0; k < kHeadKernelSize; k++)
      for (int j = 0; j < C; j++)
        _head_w4[static_cast<size_t>(k) * 4 + j] = _w.head_w[k][j];
  }

  ~A2PlanarLite() override = default;

  int GetPrewarmSamples() override { return _prewarm_samples; }

  void prewarm() override
  {
    if (_has_cached_prewarm_state)
    {
      PrewarmFromCache();
      return;
    }
    DSP::prewarm();
    CacheStateAsPrewarmed();
  }

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override
  {
    if (num_frames > GetMaxBufferSize())
      SetMaxBufferSize(num_frames);
    const int N = num_frames;

    const NAM_SAMPLE* in0 = input[0];
    NAM_SAMPLE* out0 = output[0];

    // Rechannel straight into layer 0's ring: there is no scratch buffer for a
    // later pass to copy in.
    float* cond = _cond.data();
    _rings[0].prepare(N);
    float* const r0 = _rings[0].write_ptr(0);
    float* const r1 = _rings[0].write_ptr(1);
    float* const r2 = _rings[0].write_ptr(2);
    const float rw0 = _w.rechannel_w[0], rw1 = _w.rechannel_w[1], rw2 = _w.rechannel_w[2];
    for (int f = 0; f < N; f++)
    {
      const float x = static_cast<float>(in0[f]);
      cond[f] = x;
      r0[f] = rw0 * x;
      r1[f] = rw1 * x;
      r2[f] = rw2 * x;
    }
    _rings[0].commit(N);

    // No memset of head_sum: layer 0 writes it rather than accumulating onto it.
    for (int li = 0; li < kNumLayers; li++)
      dispatch_layer(li, N);

    head_forward(N);

    const float* head_out = _head_out.data();
    for (int f = 0; f < N; f++)
      out0[f] = static_cast<NAM_SAMPLE>(head_out[f]);
  }

protected:
  void SetMaxBufferSize(const int maxBufferSize) override
  {
    DSP::SetMaxBufferSize(maxBufferSize);

    _stride = maxBufferSize;
    _layer_in.assign(static_cast<size_t>(C) * _stride, 0.0f);
    _head_sum.assign(static_cast<size_t>(C) * _stride + kLoadPad, 0.0f);
    _cond.assign(static_cast<size_t>(maxBufferSize) + kLoadPad, 0.0f);
    _head_out.assign(static_cast<size_t>(maxBufferSize), 0.0f);

    for (int li = 0; li < kNumLayers; li++)
      _rings[li].reset(_p[li].max_lookback, maxBufferSize);
    _head_ring.reset(kHeadKernelSize - 1, maxBufferSize);
  }

private:
  float* lin(int c) { return _layer_in.data() + static_cast<size_t>(c) * _stride; }
  float* hsum(int c) { return _head_sum.data() + static_cast<size_t>(c) * _stride; }

  void dispatch_layer(int li, int N)
  {
    // The last layer's layer1x1 residual is read by nothing -- there is no layer
    // 24, and the head reads head_sum -- so it is not computed. The first
    // layer's head_sum accumulate has nothing to accumulate onto, so it stores
    // instead, which is what makes the per-block memset unnecessary.
    const bool store_head = (li == 0);
    const bool do_l1x1 = (li != kNumLayers - 1);

    if (_p[li].kernel_size == 6)
    {
      if (store_head)
        layer_forward<6, true, true>(li, N);
      else if (do_l1x1)
        layer_forward<6, false, true>(li, N);
      else
        layer_forward<6, false, false>(li, N);
    }
    else
    {
      if (store_head)
        layer_forward<15, true, true>(li, N);
      else if (do_l1x1)
        layer_forward<15, false, true>(li, N);
      else
        layer_forward<15, false, false>(li, N);
    }
  }

  template <int K, bool StoreHead, bool DoL1x1>
  void layer_forward(int li, int N)
  {
    Ring& R = _rings[li];
    const LiteLayer& P = _p[li];

    const float* h[C] = {R.plane(0), R.plane(1), R.plane(2)};
    int tapb[K];
    for (int k = 0; k < K; k++)
      tapb[k] = R.tap((K - 1 - k) * P.dilation, N);

    // Residual destination: the next layer's ring, so no layer ever copies its
    // input in from a scratch buffer.
    Ring* next = nullptr;
    float* d[C];
    if (li + 1 < kNumLayers)
    {
      next = &_rings[li + 1];
      next->prepare(N);
      for (int c = 0; c < C; c++)
        d[c] = next->write_ptr(c);
    }
    else
    {
      for (int c = 0; c < C; c++)
        d[c] = lin(c);
    }

    float* hs[C] = {hsum(0), hsum(1), hsum(2)};

    int f = 0;
    #if defined(NAM_A2_PLANAR_X86)
    if (_wide && N >= 8)
      f = wide_run<K, StoreHead, DoL1x1>(P, _cond.data(), h, tapb, N, d, hs);
    #endif
    for (; f + kLiteTile <= N; f += kLiteTile)
      tile<K, kLiteVecs, StoreHead, DoL1x1>(P, h, tapb, f, d, hs);
    for (; f + 4 <= N; f += 4)
      tile<K, 1, StoreHead, DoL1x1>(P, h, tapb, f, d, hs);
    // What is left of a block that is not a multiple of four: two or three
    // frames go through the four-frame kernel, which costs less than running
    // them one at a time.
    if (N - f == 3)
      tile<K, 1, StoreHead, DoL1x1, 3>(P, h, tapb, f, d, hs);
    else if (N - f == 2)
      tile<K, 1, StoreHead, DoL1x1, 2>(P, h, tapb, f, d, hs);
    else if (N - f == 1)
    #if defined(NAM_A2_PLANAR_X86)
      frame_x86<K, StoreHead, DoL1x1>(P, h, tapb, f, d, hs);
    #else
      frame_scalar<K, StoreHead, DoL1x1>(P, h, tapb, f, d, hs);
    #endif

    if (next != nullptr)
      next->commit(N);
  }

  /// NVEC x 4 frames, three channel accumulators per vector. z stays in
  /// registers across every tap instead of making a round trip to memory per
  /// tap per frame.
  template <int K, int NVEC, bool StoreHead, bool DoL1x1, int Lanes = 4>
  NAM_A2_PLANAR_INLINE void tile(const LiteLayer& P, const float* const* h, const int (&tapb)[K], int f0,
                                 float* const* d, float* const* hs)
  {
    const LaneWeights<1> cb(P.conv_b.data());
    float32x4_t a0[NVEC], a1[NVEC], a2[NVEC];
    for (int v = 0; v < NVEC; v++)
    {
      a0[v] = cb.dup<0>();
      a1[v] = cb.dup<1>();
      a2[v] = cb.dup<2>();
    }

    const float* cw = P.conv_w.data();
    for (int k = 0; k < K; k++)
    {
      // Nine weights then three pad, per tap: [out i][in j] at j * 3 + i.
      const LaneWeights<3> w(cw + static_cast<size_t>(k) * 12);
      const int b = tapb[k] + f0;
      for (int v = 0; v < NVEC; v++)
      {
        const float32x4_t s0 = vld1q_f32(h[0] + b + 4 * v);
        const float32x4_t s1 = vld1q_f32(h[1] + b + 4 * v);
        const float32x4_t s2 = vld1q_f32(h[2] + b + 4 * v);
        a0[v] = w.fma<0>(a0[v], s0);
        a1[v] = w.fma<1>(a1[v], s0);
        a2[v] = w.fma<2>(a2[v], s0);
        a0[v] = w.fma<3>(a0[v], s1);
        a1[v] = w.fma<4>(a1[v], s1);
        a2[v] = w.fma<5>(a2[v], s1);
        a0[v] = w.fma<6>(a0[v], s2);
        a1[v] = w.fma<7>(a1[v], s2);
        a2[v] = w.fma<8>(a2[v], s2);
      }
    }

    post<K, NVEC, StoreHead, DoL1x1, Lanes>(P, h, tapb[K - 1], f0, a0, a1, a2, d, hs);
  }

  /// Everything after the conv: mixin, LeakyReLU, head_sum, layer1x1 residual.
  /// `last_tap` is the base of the offset-0 tap, i.e. this block's own input --
  /// reloading it here is cheaper than carrying it through the tap loop, which
  /// is what decides how wide the tile can usefully get.
  template <int K, int NVEC, bool StoreHead, bool DoL1x1, int Lanes>
  NAM_A2_PLANAR_INLINE void post(const LiteLayer& P, const float* const* h, int last_tap, int f0,
                                 float32x4_t (&a0)[NVEC], float32x4_t (&a1)[NVEC], float32x4_t (&a2)[NVEC],
                                 float* const* d, float* const* hs)
  {
    const LaneWeights<1> M(P.mixin_w.data());
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t slope = vdupq_n_f32(kLeakySlope);
    const float* cond = _cond.data();

    for (int v = 0; v < NVEC; v++)
    {
      const float32x4_t cf = vld1q_f32(cond + f0 + 4 * v);
      // Contracted, unlike the C=8 mixin: a2_fast's 3-channel branch writes
      // `a += mixin * cond` as one FMA, so one rounding is the correct order.
      a0[v] = M.fma<0>(a0[v], cf);
      a1[v] = M.fma<1>(a1[v], cf);
      a2[v] = M.fma<2>(a2[v], cf);
      a0[v] = vbslq_f32(vcltq_f32(a0[v], zero), vmulq_f32(a0[v], slope), a0[v]);
      a1[v] = vbslq_f32(vcltq_f32(a1[v], zero), vmulq_f32(a1[v], slope), a1[v]);
      a2[v] = vbslq_f32(vcltq_f32(a2[v], zero), vmulq_f32(a2[v], slope), a2[v]);
    }

    for (int v = 0; v < NVEC; v++)
    {
      const int o = f0 + 4 * v;
      if constexpr (StoreHead)
      {
        // Kept as an add against +0.0 rather than a plain store: 0.0f + (-0.0f)
        // is +0.0f, so storing would differ from a2_fast on a signed zero. One
        // vector add per four frames in one layer, and the exactness is then a
        // fact rather than an argument about whether that case can arise.
        store<Lanes>(hs[0] + o, vaddq_f32(zero, a0[v]));
        store<Lanes>(hs[1] + o, vaddq_f32(zero, a1[v]));
        store<Lanes>(hs[2] + o, vaddq_f32(zero, a2[v]));
      }
      else
      {
        store<Lanes>(hs[0] + o, vaddq_f32(vld1q_f32(hs[0] + o), a0[v]));
        store<Lanes>(hs[1] + o, vaddq_f32(vld1q_f32(hs[1] + o), a1[v]));
        store<Lanes>(hs[2] + o, vaddq_f32(vld1q_f32(hs[2] + o), a2[v]));
      }
    }

    if constexpr (DoL1x1)
    {
      // Nine weights then three pad: [out i][in j] at j * 3 + i, as the conv.
      const LaneWeights<3> L(P.l1x1_w.data());
      const LaneWeights<1> LBias(P.l1x1_b.data());

      for (int v = 0; v < NVEC; v++)
      {
        const int o = f0 + 4 * v;
        float32x4_t o0 = LBias.dup<0>();
        float32x4_t o1 = LBias.dup<1>();
        float32x4_t o2 = LBias.dup<2>();
        o0 = L.fma<0>(o0, a0[v]);
        o0 = L.fma<3>(o0, a1[v]);
        o0 = L.fma<6>(o0, a2[v]);
        o1 = L.fma<1>(o1, a0[v]);
        o1 = L.fma<4>(o1, a1[v]);
        o1 = L.fma<7>(o1, a2[v]);
        o2 = L.fma<2>(o2, a0[v]);
        o2 = L.fma<5>(o2, a1[v]);
        o2 = L.fma<8>(o2, a2[v]);
        store<Lanes>(d[0] + o, vaddq_f32(vld1q_f32(h[0] + last_tap + o), o0));
        store<Lanes>(d[1] + o, vaddq_f32(vld1q_f32(h[1] + last_tap + o), o1));
        store<Lanes>(d[2] + o, vaddq_f32(vld1q_f32(h[2] + last_tap + o), o2));
      }
    }
  }

    #if !defined(NAM_A2_PLANAR_X86)
  /// The last frame of a block that is one over a multiple of four. Same
  /// operation order as the vector path.
  template <int K, bool StoreHead, bool DoL1x1>
  void frame_scalar(const LiteLayer& P, const float* const* h, const int (&tapb)[K], int f, float* const* d,
                    float* const* hs)
  {
    float a[C] = {P.conv_b[0], P.conv_b[1], P.conv_b[2]};
    for (int k = 0; k < K; k++)
    {
      const float* wk = P.conv_w.data() + static_cast<size_t>(k) * 12;
      const float s0 = h[0][tapb[k] + f];
      const float s1 = h[1][tapb[k] + f];
      const float s2 = h[2][tapb[k] + f];
      // Spelled as fused rather than written `a += w * s` and left to
      // -ffp-contract. Both compile to the same instruction where contraction is
      // on, and this way the tail's exactness is a property of the source
      // instead of a property of a flag.
      a[0] = __builtin_fmaf(wk[0], s0, a[0]);
      a[1] = __builtin_fmaf(wk[1], s0, a[1]);
      a[2] = __builtin_fmaf(wk[2], s0, a[2]);
      a[0] = __builtin_fmaf(wk[3], s1, a[0]);
      a[1] = __builtin_fmaf(wk[4], s1, a[1]);
      a[2] = __builtin_fmaf(wk[5], s1, a[2]);
      a[0] = __builtin_fmaf(wk[6], s2, a[0]);
      a[1] = __builtin_fmaf(wk[7], s2, a[1]);
      a[2] = __builtin_fmaf(wk[8], s2, a[2]);
    }

    const float cf = _cond[f];
    for (int c = 0; c < C; c++)
    {
      a[c] = __builtin_fmaf(P.mixin_w[c], cf, a[c]);
      a[c] = (a[c] < 0.0f) ? a[c] * kLeakySlope : a[c];
      if constexpr (StoreHead)
        hs[c][f] = 0.0f + a[c];
      else
        hs[c][f] = hs[c][f] + a[c];
    }

    if constexpr (DoL1x1)
    {
      for (int c = 0; c < C; c++)
      {
        float o = P.l1x1_b[c];
        o = __builtin_fmaf(P.l1x1_w[0 + c], a[0], o);
        o = __builtin_fmaf(P.l1x1_w[3 + c], a[1], o);
        o = __builtin_fmaf(P.l1x1_w[6 + c], a[2], o);
        d[c][f] = h[c][tapb[K - 1] + f] + o;
      }
    }
  }
    #else
  /// The same frame on x86-64, with the three output channels in the lanes of
  /// one vector. Lane i runs output channel i's chain in the same order; the
  /// fourth lane computes on pad and is never stored.
  ///
  /// The scalar form lost to a2_fast here at one-frame blocks: 0.80x under
  /// Apple clang 17 and 0.62x under MSVC 19.44. This reads 1.92x and 1.75x, and
  /// 1.73x under GCC 13.3, where the scalar form managed 1.10x.
  template <int K, bool StoreHead, bool DoL1x1>
  NAM_A2_PLANAR_INLINE void frame_x86(const LiteLayer& P, const float* const* h, const int (&tapb)[K], int f,
                                      float* const* d, float* const* hs)
  {
    float32x4_t a = vld1q_f32(P.conv_b.data());
    const float* cw = P.conv_w.data();
    for (int k = 0; k < K; k++)
    {
      // Nine weights then three pad: the three for input j start at j * 3.
      const float* wk = cw + static_cast<size_t>(k) * 12;
      const int b = tapb[k] + f;
      a = vfmaq_f32(a, vld1q_f32(wk), vld1q_dup_f32(h[0] + b));
      a = vfmaq_f32(a, vld1q_f32(wk + 3), vld1q_dup_f32(h[1] + b));
      a = vfmaq_f32(a, vld1q_f32(wk + 6), vld1q_dup_f32(h[2] + b));
    }

    a = vfmaq_f32(a, vld1q_f32(P.mixin_w.data()), vld1q_dup_f32(_cond.data() + f));
    a = vbslq_f32(vcltq_f32(a, vdupq_n_f32(0.0f)), vmulq_f32(a, vdupq_n_f32(kLeakySlope)), a);

    float t[4];
    vst1q_f32(t, a);
    for (int c = 0; c < C; c++)
    {
      if constexpr (StoreHead)
        hs[c][f] = 0.0f + t[c];
      else
        hs[c][f] = hs[c][f] + t[c];
    }

    if constexpr (DoL1x1)
    {
      const float* lw = P.l1x1_w.data();
      float32x4_t o = vld1q_f32(P.l1x1_b.data());
      o = vfmaq_f32(o, vld1q_f32(lw), vdupq_n_f32(t[0]));
      o = vfmaq_f32(o, vld1q_f32(lw + 3), vdupq_n_f32(t[1]));
      o = vfmaq_f32(o, vld1q_f32(lw + 6), vdupq_n_f32(t[2]));
      vst1q_f32(t, o);
      for (int c = 0; c < C; c++)
        d[c][f] = h[c][tapb[K - 1] + f] + t[c];
    }
  }

  /// Every whole group of eight frames in the block, on 256-bit registers.
  /// Returns how many frames it covered; the four-lane kernels take the rest.
  template <int K, bool StoreHead, bool DoL1x1>
  NAM_A2_PLANAR_AVX static int wide_run(const LiteLayer& P, const float* cond, const float* const* h,
                                        const int (&tapb)[K], int N, float* const* d, float* const* hs)
  {
    int f = 0;
    for (; f + 16 <= N; f += 16)
      tile8<K, 2, StoreHead, DoL1x1>(P, cond, h, tapb, f, d, hs);
    if (f + 8 <= N)
    {
      tile8<K, 1, StoreHead, DoL1x1>(P, cond, h, tapb, f, d, hs);
      f += 8;
    }
    // The four-lane code that runs next is not VEX-encoded.
    _mm256_zeroupper();
    return f;
  }

  /// tile() and post() at eight lanes: NVEC x 8 frames. Lane for lane the same
  /// chain -- bias, then per tap the three inputs in increasing order, then the
  /// mixin -- with the three weights of an input broadcast once and shared by
  /// every vector of the tile.
  template <int K, int NVEC, bool StoreHead, bool DoL1x1>
  NAM_A2_PLANAR_AVX_INLINE static void tile8(const LiteLayer& P, const float* cond, const float* const* h,
                                             const int (&tapb)[K], int f0, float* const* d, float* const* hs)
  {
    __m256 a0[NVEC], a1[NVEC], a2[NVEC];
    {
      const __m256 b0 = _mm256_broadcast_ss(P.conv_b.data());
      const __m256 b1 = _mm256_broadcast_ss(P.conv_b.data() + 1);
      const __m256 b2 = _mm256_broadcast_ss(P.conv_b.data() + 2);
      for (int v = 0; v < NVEC; v++)
      {
        a0[v] = b0;
        a1[v] = b1;
        a2[v] = b2;
      }
    }

    const float* cw = P.conv_w.data();
    NAM_A2_PLANAR_KEEP_LOOP
    for (int k = 0; k < K; k++)
    {
      const float* wk = cw + static_cast<size_t>(k) * 12;
      const int b = tapb[k] + f0;
      NAM_A2_PLANAR_KEEP_LOOP
      for (int j = 0; j < C; j++)
      {
        const __m256 w0 = _mm256_broadcast_ss(wk + 3 * j);
        const __m256 w1 = _mm256_broadcast_ss(wk + 3 * j + 1);
        const __m256 w2 = _mm256_broadcast_ss(wk + 3 * j + 2);
        const float* hp = h[j] + b;
        for (int v = 0; v < NVEC; v++)
        {
          const __m256 s = _mm256_loadu_ps(hp + 8 * v);
          a0[v] = madd8(a0[v], s, w0);
          a1[v] = madd8(a1[v], s, w1);
          a2[v] = madd8(a2[v], s, w2);
        }
      }
    }

    const __m256 zero = _mm256_setzero_ps();
    {
      const __m256 slope = _mm256_set1_ps(kLeakySlope);
      const __m256 m0 = _mm256_broadcast_ss(P.mixin_w.data());
      const __m256 m1 = _mm256_broadcast_ss(P.mixin_w.data() + 1);
      const __m256 m2 = _mm256_broadcast_ss(P.mixin_w.data() + 2);
      for (int v = 0; v < NVEC; v++)
      {
        const __m256 cf = _mm256_loadu_ps(cond + f0 + 8 * v);
        a0[v] = leaky8(madd8(a0[v], cf, m0), zero, slope);
        a1[v] = leaky8(madd8(a1[v], cf, m1), zero, slope);
        a2[v] = leaky8(madd8(a2[v], cf, m2), zero, slope);
      }
    }

    for (int v = 0; v < NVEC; v++)
    {
      const int o = f0 + 8 * v;
      if constexpr (StoreHead)
      {
        // The add against +0.0 is deliberate; see post().
        _mm256_storeu_ps(hs[0] + o, _mm256_add_ps(zero, a0[v]));
        _mm256_storeu_ps(hs[1] + o, _mm256_add_ps(zero, a1[v]));
        _mm256_storeu_ps(hs[2] + o, _mm256_add_ps(zero, a2[v]));
      }
      else
      {
        _mm256_storeu_ps(hs[0] + o, _mm256_add_ps(_mm256_loadu_ps(hs[0] + o), a0[v]));
        _mm256_storeu_ps(hs[1] + o, _mm256_add_ps(_mm256_loadu_ps(hs[1] + o), a1[v]));
        _mm256_storeu_ps(hs[2] + o, _mm256_add_ps(_mm256_loadu_ps(hs[2] + o), a2[v]));
      }
    }

    if constexpr (DoL1x1)
    {
      const float* lw = P.l1x1_w.data();
      const int last_tap = tapb[K - 1];
      for (int i = 0; i < C; i++)
      {
        const __m256 bi = _mm256_broadcast_ss(P.l1x1_b.data() + i);
        const __m256 l0 = _mm256_broadcast_ss(lw + i);
        const __m256 l1 = _mm256_broadcast_ss(lw + 3 + i);
        const __m256 l2 = _mm256_broadcast_ss(lw + 6 + i);
        for (int v = 0; v < NVEC; v++)
        {
          const int o = f0 + 8 * v;
          __m256 u = madd8(bi, a0[v], l0);
          u = madd8(u, a1[v], l1);
          u = madd8(u, a2[v], l2);
          _mm256_storeu_ps(d[i] + o, _mm256_add_ps(_mm256_loadu_ps(h[i] + last_tap + o), u));
        }
      }
    }
  }

    #endif

  /// Head rechannel: K=16, dilation 1, three channels down to one, plus bias and
  /// scale. In planar layout this is 48 vector FMAs per four frames where
  /// a2_fast does 48 scalar FMAs per frame.
  void head_forward(int N)
  {
    _head_ring.prepare(N);
    for (int c = 0; c < C; c++)
      std::memcpy(_head_ring.write_ptr(c), hsum(c), static_cast<size_t>(N) * sizeof(float));
    _head_ring.commit(N);

    int hb[kHeadKernelSize];
    for (int k = 0; k < kHeadKernelSize; k++)
      hb[k] = _head_ring.tap(kHeadKernelSize - 1 - k, N);

    const float* p[C] = {_head_ring.plane(0), _head_ring.plane(1), _head_ring.plane(2)};
    const float* hw = _head_w4.data();
    const float scale = _w.head_scale;
    float* out = _head_out.data();

    int f = 0;
    #if defined(NAM_A2_PLANAR_X86)
    if (_wide && N >= 8)
      f = head_wide<C>(p, hb, hw, 4, &_w.head_b, &_w.head_scale, out, N);
    #endif
    for (; f + 4 <= N; f += 4)
    {
      float32x4_t y = vdupq_n_f32(_w.head_b);
      for (int k = 0; k < kHeadKernelSize; k++)
      {
        const LaneWeights<1> W(hw + static_cast<size_t>(k) * 4);
        y = W.fma<0>(y, vld1q_f32(p[0] + hb[k] + f));
        y = W.fma<1>(y, vld1q_f32(p[1] + hb[k] + f));
        y = W.fma<2>(y, vld1q_f32(p[2] + hb[k] + f));
      }
      vst1q_f32(out + f, vmulq_n_f32(y, scale));
    }
    if (f < N)
    {
      // The last one to three frames: one more four-frame chain, keeping only
      // the block's own lanes. A frame on its own is the same chain, so this is
      // never slower than running them one at a time.
      float32x4_t y = vdupq_n_f32(_w.head_b);
      for (int k = 0; k < kHeadKernelSize; k++)
      {
        const LaneWeights<1> W(hw + static_cast<size_t>(k) * 4);
        y = W.fma<0>(y, vld1q_f32(p[0] + hb[k] + f));
        y = W.fma<1>(y, vld1q_f32(p[1] + hb[k] + f));
        y = W.fma<2>(y, vld1q_f32(p[2] + hb[k] + f));
      }
      float last[4];
      vst1q_f32(last, vmulq_n_f32(y, scale));
      std::copy(last, last + (N - f), out + f);
    }
  }

  void PrewarmFromCache()
  {
    for (int li = 0; li < kNumLayers; li++)
      RestoreRingFromCache(_rings[li], _cached_layer_state[li]);
    RestoreRingFromCache(_head_ring, _cached_head_state);
  }

  void CacheStateAsPrewarmed()
  {
    for (int li = 0; li < kNumLayers; li++)
      CacheRingState(_rings[li], _cached_layer_state[li]);
    CacheRingState(_head_ring, _cached_head_state);
    _has_cached_prewarm_state = true;
  }

  PlanarWeights<C> _w;
  int _prewarm_samples = 0;
    #if defined(NAM_A2_PLANAR_X86)
  /// Run the eight-lane kernels on blocks long enough for them.
  bool _wide = false;
    #endif

  std::array<LiteLayer, kNumLayers> _p;
  std::vector<float> _head_w4;

  std::array<Ring, kNumLayers> _rings;
  Ring _head_ring;

  std::array<std::array<float, C>, kNumLayers> _cached_layer_state{};
  std::array<float, C> _cached_head_state{};
  bool _has_cached_prewarm_state = false;

  std::vector<float> _layer_in;
  std::vector<float> _head_sum;
  std::vector<float> _cond;
  std::vector<float> _head_out;
  int _stride = 0;
};

// =============================================================================
// Channels == 8 (A2-Full)
//
// Reproduces what a2_fast's Eigen expressions compute, including the per-tap
// partial that is summed into the running total only at the end of the tap, and
// the mixin's separate multiply and add. See the header comment for the full
// order.
// =============================================================================

/// Frames per conv tile. a2_fast's association needs the running total `z` and
/// the current tap's partial `t` live at once, which is 2 x 8 x (tile/4) vector
/// registers; the measured curve peaks at 8 and falls off at 16.
///
/// Both architectures agree here, which is worth saying because at C=3 they do
/// not. The ARMv7 ladder over 2/4/8/12/16/32 is
/// 1.049x/1.126x/1.255x/1.135x/0.899x/0.822x -- the same peak, reached from a
/// very different place: tile 8 at C=8 needs 35 registers on a machine with 16
/// and already spends 1.96 memory operations per FMA. It does not fit by a
/// factor of two and still wins, so what is being measured past that point is
/// how gracefully the spilling degrades, which no register count predicts.
///
/// x86-64 takes 4, and here the compilers disagree. Milliseconds for the
/// reference render at 64-frame blocks on an i5-8500T, over 4/8/16: GCC 13.3
/// 755/742/789, Clang 18.1 731/903/941. GCC is indifferent between 4 and 8;
/// Clang is a fifth slower at 8. At 4 the two accumulator sets are sixteen
/// registers between them -- still more than the machine has once an input and
/// a weight are loaded, but the narrowest this kernel goes, and so the width
/// that leaves a compiler the least spill traffic to schedule well or badly.
/// MSVC 19.44 sides with Clang, on thinner evidence: 1023 ms at 8, and 939 ms
/// at 4 with the four head chains below, which are part of that difference.
    #if defined(NAM_A2_PLANAR_X86)
constexpr int kFullTile = 4;
    #else
constexpr int kFullTile = 8;
    #endif
constexpr int kFullVecs = kFullTile / 4;

    #if defined(NAM_A2_PLANAR_X86)
/// Groups of four chains in a 32-frame eight-lane tile: one runs an output
/// channel at a time, two run a pair. (The 16- and 8-frame tiles always run
/// two groups; see tile8.)
      #if defined(_MSC_VER) && !defined(__clang__)
constexpr int kFullWideGroups32 = 1;
      #else
constexpr int kFullWideGroups32 = 2;
      #endif
    #endif

/// Independent head chains. The head is a 128-deep serial FMA chain per frame,
/// so it is latency-bound rather than throughput-bound; running eight chains at
/// once costs nothing in registers and nothing in exactness, because each chain
/// still covers its own frames in a2_fast's own order.
///
/// "Costs nothing in registers" is an AArch64 statement. Eight chains is eight
/// live accumulators plus the two weight vectors, which on ARMv7 is ten of
/// sixteen before a single input is loaded, and the sweep there chose one chain.
///
/// x86-64 runs four. The gain over one chain is small -- 2% to 5% of the whole
/// kernel, on GCC 13.3 and Clang 18.1 alike, at 32- and 256-frame blocks -- but
/// it had the same sign in every pairing measured, and eight was no better.
    #if defined(NAM_A2_PLANAR_A32)
constexpr int kFullHeadVecs = 1;
    #elif defined(NAM_A2_PLANAR_X86)
constexpr int kFullHeadVecs = 4;
    #else
constexpr int kFullHeadVecs = 8;
    #endif

class A2PlanarFull : public DSP
{
  static constexpr int C = 8;
  using Ring = PlanarRing<C>;

public:
    #if defined(NAM_A2_PLANAR_X86)
  /// \param wide Run the eight-lane kernels on blocks long enough for them.
  A2PlanarFull(const std::vector<float>& weights, double expected_sample_rate, bool wide)
  : A2PlanarFull(weights, expected_sample_rate)
  {
    _wide = wide;
  }
    #endif

  A2PlanarFull(const std::vector<float>& weights, double expected_sample_rate)
  : DSP(/*in_channels=*/1, /*out_channels=*/1, expected_sample_rate)
  , _w(parse_weights<C>(weights))
  , _prewarm_samples(planar_prewarm_samples())
  {
    // Head weights as C contiguous floats per tap, so a tap's whole weight row
    // is two vector loads addressed by lane.
    _head_w.assign(static_cast<size_t>(kHeadKernelSize) * C, 0.0f);
    for (int k = 0; k < kHeadKernelSize; k++)
      for (int b = 0; b < C; b++)
        _head_w[static_cast<size_t>(k) * C + b] = _w.head_w[k][b];

    // layer1x1 transposed: [i*C + j] is the weight from bottleneck j to output i,
    // so one output's whole row is two contiguous vector loads instead of eight
    // scalar broadcasts. Identical FMAs in an identical order -- only the route
    // the weight takes to the instruction changes.
    _l1x1t.assign(static_cast<size_t>(kNumLayers) * C * C, 0.0f);
    for (int li = 0; li < kNumLayers; li++)
      for (int i = 0; i < C; i++)
        for (int j = 0; j < C; j++)
          _l1x1t[(static_cast<size_t>(li) * C + i) * C + j] = _w.layers[li].l1x1_w[static_cast<size_t>(j) * C + i];
  }

  ~A2PlanarFull() override = default;

  int GetPrewarmSamples() override { return _prewarm_samples; }

  void prewarm() override
  {
    if (_has_cached_prewarm_state)
    {
      PrewarmFromCache();
      return;
    }
    DSP::prewarm();
    CacheStateAsPrewarmed();
  }

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override
  {
    if (num_frames > GetMaxBufferSize())
      SetMaxBufferSize(num_frames);
    const int N = num_frames;

    const NAM_SAMPLE* in0 = input[0];
    NAM_SAMPLE* out0 = output[0];

    float* cond = _cond.data();
    for (int f = 0; f < N; f++)
      cond[f] = static_cast<float>(in0[f]);

    // Rechannel straight into layer 0's ring.
    _rings[0].prepare(N);
    for (int c = 0; c < C; c++)
    {
      float* dst = _rings[0].write_ptr(c);
      const float wc = _w.rechannel_w[c];
      int f = 0;
      for (; f + 4 <= N; f += 4)
        vst1q_f32(dst + f, vmulq_n_f32(vld1q_f32(cond + f), wc));
      for (; f < N; f++)
        dst[f] = wc * cond[f];
    }
    _rings[0].commit(N);

    // The layers accumulate head_sum straight into the head ring's write window,
    // which removes the block-sized copy the head would otherwise make out of a
    // scratch buffer -- the same trick as writing each residual into the next
    // layer's ring.
    _head_ring.prepare(N);
    float* hs[C];
    for (int c = 0; c < C; c++)
      hs[c] = _head_ring.write_ptr(c);

    // No memset: layer 0 writes head_sum rather than accumulating onto it.
    for (int li = 0; li < kNumLayers; li++)
      dispatch_layer(li, N, hs);

    _head_ring.commit(N);

    head_forward(N);

    const float* head_out = _head_out.data();
    for (int f = 0; f < N; f++)
      out0[f] = static_cast<NAM_SAMPLE>(head_out[f]);
  }

protected:
  void SetMaxBufferSize(const int maxBufferSize) override
  {
    DSP::SetMaxBufferSize(maxBufferSize);

    _stride = maxBufferSize;
    _layer_in.assign(static_cast<size_t>(C) * _stride, 0.0f);
    _cond.assign(static_cast<size_t>(maxBufferSize) + kLoadPad, 0.0f);
    _head_out.assign(static_cast<size_t>(maxBufferSize), 0.0f);

    for (int li = 0; li < kNumLayers; li++)
      _rings[li].reset(_w.layers[li].max_lookback, maxBufferSize);
    _head_ring.reset(kHeadKernelSize - 1, maxBufferSize);
  }

private:
  float* lin(int c) { return _layer_in.data() + static_cast<size_t>(c) * _stride; }

  void dispatch_layer(int li, int N, float* const* hs)
  {
    const bool store_head = (li == 0);
    const bool do_l1x1 = (li != kNumLayers - 1);

    if (_w.layers[li].kernel_size == 6)
    {
      if (store_head)
        layer_forward<6, true, true>(li, N, hs);
      else if (do_l1x1)
        layer_forward<6, false, true>(li, N, hs);
      else
        layer_forward<6, false, false>(li, N, hs);
    }
    else
    {
      if (store_head)
        layer_forward<15, true, true>(li, N, hs);
      else if (do_l1x1)
        layer_forward<15, false, true>(li, N, hs);
      else
        layer_forward<15, false, false>(li, N, hs);
    }
  }

  template <int K, bool StoreHead, bool DoL1x1>
  void layer_forward(int li, int N, float* const* hs)
  {
    Ring& R = _rings[li];
    const PlanarLayerWeights<C>& L = _w.layers[li];

    const float* h[C];
    for (int c = 0; c < C; c++)
      h[c] = R.plane(c);

    int tapb[K];
    for (int k = 0; k < K; k++)
      tapb[k] = R.tap((K - 1 - k) * L.dilation, N);

    Ring* next = nullptr;
    float* d[C];
    if (li + 1 < kNumLayers)
    {
      next = &_rings[li + 1];
      next->prepare(N);
      for (int c = 0; c < C; c++)
        d[c] = next->write_ptr(c);
    }
    else
    {
      for (int c = 0; c < C; c++)
        d[c] = lin(c);
    }

    const float* lt = _l1x1t.data() + static_cast<size_t>(li) * C * C;

    int f = 0;
    #if defined(NAM_A2_PLANAR_X86)
    if (_wide && N >= 8)
      f = wide_run<K, StoreHead, DoL1x1>(L, lt, _cond.data(), h, tapb, N, d, hs);
    #endif
    for (; f + kFullTile <= N; f += kFullTile)
      tile<K, kFullVecs, StoreHead, DoL1x1>(L, lt, h, tapb, f, d, hs);
    for (; f + 4 <= N; f += 4)
      tile<K, 1, StoreHead, DoL1x1>(L, lt, h, tapb, f, d, hs);
    #if defined(NAM_A2_PLANAR_X86)
    // What is left of a block that is not a multiple of four, one frame at a
    // time. Two frames through the four-frame kernel read 0.81x against
    // a2_fast at two-frame blocks under GCC 13.3, and 1.50x this way. Three
    // frames gain less, and gain under every compiler measured.
    for (; f < N; f++)
      frame<K, StoreHead, DoL1x1>(L, h, tapb, f, d, hs);
    #else
    // What is left of a block that is not a multiple of four: two or three
    // frames go through the four-frame kernel, which costs less than running
    // them one at a time.
    if (N - f == 3)
      tile<K, 1, StoreHead, DoL1x1, 3>(L, lt, h, tapb, f, d, hs);
    else if (N - f == 2)
      tile<K, 1, StoreHead, DoL1x1, 2>(L, lt, h, tapb, f, d, hs);
    else if (N - f == 1)
      frame<K, StoreHead, DoL1x1>(L, h, tapb, f, d, hs);
    #endif

    if (next != nullptr)
      next->commit(N);
  }

  /// NVEC x 4 frames. `z` is the running total across taps and `t` the current
  /// tap's partial -- both live at once, because that separation *is* a2_fast's
  /// association. z never reaches memory.
  template <int K, int NVEC, bool StoreHead, bool DoL1x1, int Lanes = 4>
  NAM_A2_PLANAR_INLINE void tile(const PlanarLayerWeights<C>& L, const float* lt, const float* const* h,
                                 const int (&tapb)[K], int f0, float* const* d, float* const* hs)
  {
    float32x4_t z[C][NVEC];
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (int i = 0; i < C; i++)
      for (int v = 0; v < NVEC; v++)
        z[i][v] = zero;

    const float* cw = L.conv_w.data();
    for (int k = 0; k < K; k++)
    {
      const float* wk = cw + static_cast<size_t>(k) * C * C;
      const int base = tapb[k] + f0;
      float32x4_t t[C][NVEC];

    #if defined(NAM_A2_PLANAR_BROADCAST)
      // ARMv7 and x86-64: plain loops over j and i, and the weight broadcast
      // from memory at the point of use. The figures below are ARMv7's.
      //
      // This is the same arithmetic in the same order as the AArch64 form
      // below, written the way a 16-register machine wants it, and the
      // difference it makes is not marginal. Over the reference render, with
      // the fold form here: 12.12 G instructions, 8.33 G memory accesses,
      // 10.58 G cycles, 68.7% of one core. With this one: 9.79 G, 6.34 G,
      // 8.53 G, 55.4%. Nearly a third of the memory traffic was the fold.
      //
      // The accumulators are the whole reason. 16 Q registers cannot hold
      // z[C][NVEC] and t[C][NVEC] at once at any useful tile width, so what
      // decides this kernel is not whether it spills -- it must -- but how well
      // the compiler schedules the traffic it cannot avoid. GCC does that far
      // better for a loop nest it can see the shape of than for a fold of
      // generic lambdas it has to decide to inline first. On AArch64, where the
      // accumulators fit, the same fold costs nothing and buys the by-lane
      // encoding, which is why both forms are here rather than one.
      //
      // Seeding j == 0 with a multiply instead of an FMA against zero is exact
      // either way and saves the zeroing pass, but it is not done here: it
      // needs j as a compile-time value, and having j as a loop counter is
      // worth more than the pass it would save.
      for (int i = 0; i < C; i++)
        for (int v = 0; v < NVEC; v++)
          t[i][v] = zero;

      for (int j = 0; j < C; j++)
        for (int v = 0; v < NVEC; v++)
        {
          const float32x4_t s = vld1q_f32(h[j] + base + 4 * v);
          for (int i = 0; i < C; i++)
            t[i][v] = vfmaq_f32(t[i][v], s, vld1q_dup_f32(&wk[j * C + i]));
        }
    #else
      // Input channel j is unrolled at compile time so that j == 0 can seed the
      // partial with a multiply instead of an FMA against zero. Both are one
      // rounding of w*x, so this is exact either way; it just saves the init.
      const auto do_j = [&](auto jc) {
        constexpr int j = decltype(jc)::value;
        const LaneWeights<C / 4> wv(wk + j * C); // W(0..C-1, j), contiguous
        const float* hp = h[j] + base;
        for (int v = 0; v < NVEC; v++)
        {
          const float32x4_t s = vld1q_f32(hp + 4 * v);
          const auto do_i = [&](auto ic) {
            constexpr int i = decltype(ic)::value;
            if constexpr (j == 0)
              t[i][v] = wv.template mul<i>(s);
            else
              t[i][v] = wv.template fma<i>(t[i][v], s);
          };
          [&]<int... Is>(std::integer_sequence<int, Is...>) {
            (do_i(std::integral_constant<int, Is>{}), ...);
          }(std::make_integer_sequence<int, C>{});
        }
      };
      [&]<int... Js>(std::integer_sequence<int, Js...>) {
        (do_j(std::integral_constant<int, Js>{}), ...);
      }(std::make_integer_sequence<int, C>{});
    #endif

      for (int i = 0; i < C; i++)
        for (int v = 0; v < NVEC; v++)
          z[i][v] = vaddq_f32(z[i][v], t[i][v]);
    }

    post<K, NVEC, StoreHead, DoL1x1, Lanes>(L, lt, h, tapb[K - 1], f0, z, d, hs);
  }

  /// Everything after the conv: bias, mixin, LeakyReLU, head_sum, layer1x1
  /// residual -- in a2_fast's order, with the mixin's multiply and add rounded
  /// separately as Eigen rounds them.
  template <int K, int NVEC, bool StoreHead, bool DoL1x1, int Lanes>
  NAM_A2_PLANAR_INLINE void post(const PlanarLayerWeights<C>& L, const float* lt, const float* const* h, int last_tap,
                                 int f0, float32x4_t (&z)[C][NVEC], float* const* d, float* const* hs)
  {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t slope = vdupq_n_f32(kLeakySlope);
    const float* cond = _cond.data();

    float32x4_t cf[NVEC];
    for (int v = 0; v < NVEC; v++)
      cf[v] = vld1q_f32(cond + f0 + 4 * v);

    for (int i = 0; i < C; i++)
    {
      const float32x4_t b = vdupq_n_f32(L.conv_b[i]);
      const float m = L.mixin_w[i];
      for (int v = 0; v < NVEC; v++)
      {
        float32x4_t a = vaddq_f32(z[i][v], b);
        // Product then add, two roundings, as Eigen rounds them. round_now is
        // what stops the pair being contracted straight back into one vfma; see
        // its definition for which target needs it and why.
        a = vaddq_f32(a, round_now(vmulq_n_f32(cf[v], m)));
        z[i][v] = vbslq_f32(vcltq_f32(a, zero), vmulq_f32(a, slope), a);
      }
    }

    for (int i = 0; i < C; i++)
    {
      float* p = hs[i] + f0;
      for (int v = 0; v < NVEC; v++)
      {
        // The add against +0.0 in the store case is deliberate; see the note in
        // the A2-Lite kernel's post().
        if constexpr (StoreHead)
          store<Lanes>(p + 4 * v, vaddq_f32(zero, z[i][v]));
        else
          store<Lanes>(p + 4 * v, vaddq_f32(vld1q_f32(p + 4 * v), z[i][v]));
      }
    }

    if constexpr (DoL1x1)
    {
      for (int i = 0; i < C; i++)
      {
        const float32x4_t bi = vdupq_n_f32(L.l1x1_b[i]);
        const LaneWeights<C / 4> lw(lt + static_cast<size_t>(i) * C); // L(i, 0..C-1)
        for (int v = 0; v < NVEC; v++)
        {
          // u_i = sum over j in increasing order, from zero.
          float32x4_t u = lw.mul<0>(z[0][v]);
          u = lw.fma<1>(u, z[1][v]);
          u = lw.fma<2>(u, z[2][v]);
          u = lw.fma<3>(u, z[3][v]);
          u = lw.fma<4>(u, z[4][v]);
          u = lw.fma<5>(u, z[5][v]);
          u = lw.fma<6>(u, z[6][v]);
          u = lw.fma<7>(u, z[7][v]);
          const float32x4_t prev = vld1q_f32(h[i] + last_tap + f0 + 4 * v);
          store<Lanes>(d[i] + f0 + 4 * v, vaddq_f32(vaddq_f32(prev, u), bi));
        }
      }
    }
  }

  /// The last frame of a block that is one over a multiple of four. One frame
  /// has no neighbours to share a register with, so this one runs across the
  /// eight channels instead, which is how a2_fast runs every frame. Per channel
  /// it is the tile's operations in the tile's order.
  template <int K, bool StoreHead, bool DoL1x1>
  void frame(const PlanarLayerWeights<C>& L, const float* const* h, const int (&tapb)[K], int f, float* const* d,
             float* const* hs)
  {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t z0 = zero, z1 = zero;

    const float* w = L.conv_w.data();
    for (int k = 0; k < K; k++, w += C * C)
    {
      const int o = tapb[k] + f;
      float32x4_t t0 = zero, t1 = zero;
      for (int j = 0; j < C; j++)
      {
        const float32x4_t s = vld1q_dup_f32(h[j] + o);
        t0 = vfmaq_f32(t0, s, vld1q_f32(w + j * C));
        t1 = vfmaq_f32(t1, s, vld1q_f32(w + j * C + 4));
      }
      z0 = vaddq_f32(z0, t0);
      z1 = vaddq_f32(z1, t1);
    }

    // Bias, then the mixin as a product and a separate add; see post().
    const float32x4_t slope = vdupq_n_f32(kLeakySlope);
    const float cf = _cond[f];
    z0 = vaddq_f32(z0, vld1q_f32(L.conv_b.data()));
    z1 = vaddq_f32(z1, vld1q_f32(L.conv_b.data() + 4));
    z0 = vaddq_f32(z0, round_now(vmulq_n_f32(vld1q_f32(L.mixin_w.data()), cf)));
    z1 = vaddq_f32(z1, round_now(vmulq_n_f32(vld1q_f32(L.mixin_w.data() + 4), cf)));
    z0 = vbslq_f32(vcltq_f32(z0, zero), vmulq_f32(z0, slope), z0);
    z1 = vbslq_f32(vcltq_f32(z1, zero), vmulq_f32(z1, slope), z1);

    float z[C];
    vst1q_f32(z, z0);
    vst1q_f32(z + 4, z1);
    for (int i = 0; i < C; i++)
    {
      if constexpr (StoreHead)
        hs[i][f] = 0.0f + z[i];
      else
        hs[i][f] = hs[i][f] + z[i];
    }

    if constexpr (DoL1x1)
    {
      const float* lw = L.l1x1_w.data();
      float32x4_t u0 = zero, u1 = zero;
      for (int j = 0; j < C; j++)
      {
        const float32x4_t zj = vdupq_n_f32(z[j]);
        u0 = vfmaq_f32(u0, zj, vld1q_f32(lw + j * C));
        u1 = vfmaq_f32(u1, zj, vld1q_f32(lw + j * C + 4));
      }
      float r[C];
      for (int i = 0; i < C; i++)
        r[i] = h[i][tapb[K - 1] + f];
      vst1q_f32(r, vaddq_f32(vaddq_f32(vld1q_f32(r), u0), vld1q_f32(L.l1x1_b.data())));
      vst1q_f32(r + 4, vaddq_f32(vaddq_f32(vld1q_f32(r + 4), u1), vld1q_f32(L.l1x1_b.data() + 4)));
      for (int i = 0; i < C; i++)
        d[i][f] = r[i];
    }
  }

    #if defined(NAM_A2_PLANAR_X86)
  /// Every whole group of eight frames in the block, on 256-bit registers.
  /// Returns how many frames it covered; the four-lane kernels take the rest.
  template <int K, bool StoreHead, bool DoL1x1>
  NAM_A2_PLANAR_AVX static int wide_run(const PlanarLayerWeights<C>& L, const float* lt, const float* cond,
                                        const float* const* h, const int (&tapb)[K], int N, float* const* d,
                                        float* const* hs)
  {
    int f = 0;
    for (; f + 32 <= N; f += 32)
      tile8<K, 4, StoreHead, DoL1x1>(L, lt, cond, h, tapb, f, d, hs);
    if (f + 16 <= N)
    {
      tile8<K, 2, StoreHead, DoL1x1>(L, lt, cond, h, tapb, f, d, hs);
      f += 16;
    }
    if (f + 8 <= N)
    {
      tile8<K, 1, StoreHead, DoL1x1>(L, lt, cond, h, tapb, f, d, hs);
      f += 8;
    }
    // The four-lane code that runs next is not VEX-encoded.
    _mm256_zeroupper();
    return f;
  }

  /// One input channel's products for four chains at once.
  ///
  /// A tile always runs four chains, because that is what keeps the adds from
  /// waiting on each other; what a chain *is* depends on how many frames the
  /// tile has. With NVEC vectors of eight frames, chain c is output c / NVEC
  /// over the frames of vector c % NVEC:
  ///
  ///     NVEC 4   one output,   32 frames
  ///     NVEC 2   two outputs,  16 frames
  ///     NVEC 1   four outputs,  8 frames
  ///
  /// `x` is the input channel's frames and `w` its weight for the first output,
  /// with the next output's `wstep` floats on.
  template <int NVEC>
  NAM_A2_PLANAR_AVX_INLINE static void products(const float* x, const float* w, int wstep, __m256& p0, __m256& p1,
                                                __m256& p2, __m256& p3)
  {
    if constexpr (NVEC == 4)
    {
      const __m256 w0 = _mm256_broadcast_ss(w);
      p0 = _mm256_mul_ps(_mm256_loadu_ps(x), w0);
      p1 = _mm256_mul_ps(_mm256_loadu_ps(x + 8), w0);
      p2 = _mm256_mul_ps(_mm256_loadu_ps(x + 16), w0);
      p3 = _mm256_mul_ps(_mm256_loadu_ps(x + 24), w0);
    }
    else if constexpr (NVEC == 2)
    {
      const __m256 w0 = _mm256_broadcast_ss(w);
      const __m256 w1 = _mm256_broadcast_ss(w + wstep);
      const __m256 s0 = _mm256_loadu_ps(x);
      const __m256 s1 = _mm256_loadu_ps(x + 8);
      p0 = _mm256_mul_ps(s0, w0);
      p1 = _mm256_mul_ps(s1, w0);
      p2 = _mm256_mul_ps(s0, w1);
      p3 = _mm256_mul_ps(s1, w1);
    }
    else
    {
      const __m256 s = _mm256_loadu_ps(x);
      p0 = _mm256_mul_ps(s, _mm256_broadcast_ss(w));
      p1 = _mm256_mul_ps(s, _mm256_broadcast_ss(w + wstep));
      p2 = _mm256_mul_ps(s, _mm256_broadcast_ss(w + 2 * wstep));
      p3 = _mm256_mul_ps(s, _mm256_broadcast_ss(w + 3 * wstep));
    }
  }

  /// tile() and post() at eight lanes: NVEC x 8 frames, 4 / NVEC output
  /// channels at a time.
  ///
  /// The four-lane tile runs the taps outermost and holds all eight outputs'
  /// totals and partials at once, which is sixteen accumulators per vector.
  /// Here the output channels are outermost, so four totals and four partials
  /// are live whatever the tile's width. A lane computes the same thing either
  /// way: output i's chain reads only inputs, never another output.
  ///
  ///     z_i = 0;  per tap k:  t = W_k(i,0) * x_0;  for j = 1..7: t = t + W_k(i,j) * x_j;  z_i = z_i + t
  ///
  /// Seeding the partial with a product rather than adding it to zero is the
  /// AArch64 form's shortcut, and exact for the reason given there, with one
  /// thing to add now that each step rounds on its own: the two can differ in
  /// the sign of a zero partial, and z, which starts at +0.0 and so is never
  /// -0.0, absorbs that in the add.
  ///
  /// The accumulators are named variables rather than arrays indexed in a
  /// loop. MSVC 19.44 leaves a four-trip loop as a loop and its accumulator
  /// array in memory, and the kernel then runs at the speed of the four-lane
  /// one.
  template <int K, int NVEC, bool StoreHead, bool DoL1x1>
  NAM_A2_PLANAR_AVX_INLINE static void tile8(const PlanarLayerWeights<C>& L, const float* lt, const float* cond,
                                             const float* const* h, const int (&tapb)[K], int f0, float* const* d,
                                             float* const* hs)
  {
    constexpr int kOuts = 4 / NVEC;
    constexpr int kGroups = (NVEC == 4) ? kFullWideGroups32 : 2;
    // The activations, kept for the layer1x1 below.
    alignas(32) float zb[C][8 * NVEC];
    const __m256 zero = _mm256_setzero_ps();
    const float* cw = L.conv_w.data();

    for (int i0 = 0; i0 < C; i0 += kOuts * kGroups)
    {
      __m256 z0 = zero, z1 = zero, z2 = zero, z3 = zero;
      [[maybe_unused]] __m256 y0 = zero, y1 = zero, y2 = zero, y3 = zero;
      for (int k = 0; k < K; k++)
      {
        // W_k(i, j) is at [k*C*C + j*C + i].
        const float* wk = cw + static_cast<size_t>(k) * C * C + i0;
        const int base = tapb[k] + f0;
        __m256 t0, t1, t2, t3;
        [[maybe_unused]] __m256 r0, r1, r2, r3;
        products<NVEC>(h[0] + base, wk, 1, t0, t1, t2, t3);
        if constexpr (kGroups == 2)
          products<NVEC>(h[0] + base, wk + kOuts, 1, r0, r1, r2, r3);
        NAM_A2_PLANAR_KEEP_LOOP
        for (int j = 1; j < C; j++)
        {
          __m256 p0, p1, p2, p3;
          products<NVEC>(h[j] + base, wk + j * C, 1, p0, p1, p2, p3);
          t0 = _mm256_add_ps(t0, p0);
          t1 = _mm256_add_ps(t1, p1);
          t2 = _mm256_add_ps(t2, p2);
          t3 = _mm256_add_ps(t3, p3);
          if constexpr (kGroups == 2)
          {
            products<NVEC>(h[j] + base, wk + j * C + kOuts, 1, p0, p1, p2, p3);
            r0 = _mm256_add_ps(r0, p0);
            r1 = _mm256_add_ps(r1, p1);
            r2 = _mm256_add_ps(r2, p2);
            r3 = _mm256_add_ps(r3, p3);
          }
        }
        z0 = _mm256_add_ps(z0, t0);
        z1 = _mm256_add_ps(z1, t1);
        z2 = _mm256_add_ps(z2, t2);
        z3 = _mm256_add_ps(z3, t3);
        if constexpr (kGroups == 2)
        {
          y0 = _mm256_add_ps(y0, r0);
          y1 = _mm256_add_ps(y1, r1);
          y2 = _mm256_add_ps(y2, r2);
          y3 = _mm256_add_ps(y3, r3);
        }
      }
      activate<NVEC, 0, StoreHead>(z0, L, cond, i0, f0, zb, hs);
      activate<NVEC, 1, StoreHead>(z1, L, cond, i0, f0, zb, hs);
      activate<NVEC, 2, StoreHead>(z2, L, cond, i0, f0, zb, hs);
      activate<NVEC, 3, StoreHead>(z3, L, cond, i0, f0, zb, hs);
      if constexpr (kGroups == 2)
      {
        activate<NVEC, 0, StoreHead>(y0, L, cond, i0 + kOuts, f0, zb, hs);
        activate<NVEC, 1, StoreHead>(y1, L, cond, i0 + kOuts, f0, zb, hs);
        activate<NVEC, 2, StoreHead>(y2, L, cond, i0 + kOuts, f0, zb, hs);
        activate<NVEC, 3, StoreHead>(y3, L, cond, i0 + kOuts, f0, zb, hs);
      }
    }

    if constexpr (DoL1x1)
    {
      const int last = tapb[K - 1] + f0;
      for (int i0 = 0; i0 < C; i0 += kOuts * kGroups)
      {
        // L(i, j) is at [i*C + j]. u_i sums over j in increasing order, seeded
        // with the first product as post() seeds it.
        const float* lw = lt + static_cast<size_t>(i0) * C;
        __m256 u0, u1, u2, u3;
        [[maybe_unused]] __m256 v0, v1, v2, v3;
        products<NVEC>(zb[0], lw, C, u0, u1, u2, u3);
        if constexpr (kGroups == 2)
          products<NVEC>(zb[0], lw + kOuts * C, C, v0, v1, v2, v3);
        NAM_A2_PLANAR_KEEP_LOOP
        for (int j = 1; j < C; j++)
        {
          __m256 p0, p1, p2, p3;
          products<NVEC>(zb[j], lw + j, C, p0, p1, p2, p3);
          u0 = _mm256_add_ps(u0, p0);
          u1 = _mm256_add_ps(u1, p1);
          u2 = _mm256_add_ps(u2, p2);
          u3 = _mm256_add_ps(u3, p3);
          if constexpr (kGroups == 2)
          {
            products<NVEC>(zb[j], lw + kOuts * C + j, C, p0, p1, p2, p3);
            v0 = _mm256_add_ps(v0, p0);
            v1 = _mm256_add_ps(v1, p1);
            v2 = _mm256_add_ps(v2, p2);
            v3 = _mm256_add_ps(v3, p3);
          }
        }
        residual<NVEC, 0>(u0, L, h, last, i0, f0, d);
        residual<NVEC, 1>(u1, L, h, last, i0, f0, d);
        residual<NVEC, 2>(u2, L, h, last, i0, f0, d);
        residual<NVEC, 3>(u3, L, h, last, i0, f0, d);
        if constexpr (kGroups == 2)
        {
          residual<NVEC, 0>(v0, L, h, last, i0 + kOuts, f0, d);
          residual<NVEC, 1>(v1, L, h, last, i0 + kOuts, f0, d);
          residual<NVEC, 2>(v2, L, h, last, i0 + kOuts, f0, d);
          residual<NVEC, 3>(v3, L, h, last, i0 + kOuts, f0, d);
        }
      }
    }
  }

  /// One chain's conv total to its activation: bias, then the mixin as a
  /// product and a separate add, then LeakyReLU, as post() has them. Leaves the
  /// activation in `zb` for the layer1x1 and adds it to head_sum.
  template <int NVEC, int Chain, bool StoreHead>
  NAM_A2_PLANAR_AVX_INLINE static void activate(__m256 z, const PlanarLayerWeights<C>& L, const float* cond, int i0,
                                                int f0, float (&zb)[C][8 * NVEC], float* const* hs)
  {
    const int i = i0 + Chain / NVEC;
    const int o = 8 * (Chain % NVEC);
    const __m256 zero = _mm256_setzero_ps();
    __m256 a = _mm256_add_ps(z, _mm256_broadcast_ss(L.conv_b.data() + i));
    a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_loadu_ps(cond + f0 + o), _mm256_broadcast_ss(L.mixin_w.data() + i)));
    a = leaky8(a, zero, _mm256_set1_ps(kLeakySlope));
    _mm256_store_ps(zb[i] + o, a);
    float* p = hs[i] + f0 + o;
    // The add against +0.0 in the store case is deliberate; see post().
    if constexpr (StoreHead)
      _mm256_storeu_ps(p, _mm256_add_ps(zero, a));
    else
      _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), a));
  }

  /// One chain's layer1x1 sum to the next layer's input: (input + u) + bias.
  template <int NVEC, int Chain>
  NAM_A2_PLANAR_AVX_INLINE static void residual(__m256 u, const PlanarLayerWeights<C>& L, const float* const* h,
                                                int last, int i0, int f0, float* const* d)
  {
    const int i = i0 + Chain / NVEC;
    const int o = 8 * (Chain % NVEC);
    const __m256 prev = _mm256_loadu_ps(h[i] + last + o);
    _mm256_storeu_ps(d[i] + f0 + o, _mm256_add_ps(_mm256_add_ps(prev, u), _mm256_broadcast_ss(L.l1x1_b.data() + i)));
  }

    #endif // NAM_A2_PLANAR_X86

  /// Head rechannel: K=16, dilation 1, eight channels down to one, plus bias and
  /// scale. a2_fast runs 128 sequential FMAs per frame; here the same 128 FMAs
  /// cover four frames at a time, and kFullHeadVecs of those chains run
  /// independently.
  void head_forward(int N)
  {
    int hb[kHeadKernelSize];
    for (int k = 0; k < kHeadKernelSize; k++)
      hb[k] = _head_ring.tap(kHeadKernelSize - 1 - k, N);

    const float* p[C];
    for (int c = 0; c < C; c++)
      p[c] = _head_ring.plane(c);

    const float* hw = _head_w.data();
    const float scale = _w.head_scale;
    const float32x4_t bias = vdupq_n_f32(_w.head_b);
    float* out = _head_out.data();

    int f = 0;
    #if defined(NAM_A2_PLANAR_X86)
    if (_wide && N >= 8)
      f = head_wide<C>(p, hb, hw, C, &_w.head_b, &_w.head_scale, out, N);
    #endif
    for (; f + 4 * kFullHeadVecs <= N; f += 4 * kFullHeadVecs)
    {
      float32x4_t y[kFullHeadVecs];
      for (int u = 0; u < kFullHeadVecs; u++)
        y[u] = bias;
      for (int k = 0; k < kHeadKernelSize; k++)
      {
        const LaneWeights<C / 4> w(hw + static_cast<size_t>(k) * C);
        const int base = hb[k] + f;
        for (int u = 0; u < kFullHeadVecs; u++)
        {
          const int o = base + 4 * u;
          y[u] = w.fma<0>(y[u], vld1q_f32(p[0] + o));
          y[u] = w.fma<1>(y[u], vld1q_f32(p[1] + o));
          y[u] = w.fma<2>(y[u], vld1q_f32(p[2] + o));
          y[u] = w.fma<3>(y[u], vld1q_f32(p[3] + o));
          y[u] = w.fma<4>(y[u], vld1q_f32(p[4] + o));
          y[u] = w.fma<5>(y[u], vld1q_f32(p[5] + o));
          y[u] = w.fma<6>(y[u], vld1q_f32(p[6] + o));
          y[u] = w.fma<7>(y[u], vld1q_f32(p[7] + o));
        }
      }
      for (int u = 0; u < kFullHeadVecs; u++)
        vst1q_f32(out + f + 4 * u, vmulq_n_f32(y[u], scale));
    }
    for (; f + 4 <= N; f += 4)
    {
      float32x4_t y = bias;
      for (int k = 0; k < kHeadKernelSize; k++)
      {
        const LaneWeights<C / 4> w(hw + static_cast<size_t>(k) * C);
        const int o = hb[k] + f;
        y = w.fma<0>(y, vld1q_f32(p[0] + o));
        y = w.fma<1>(y, vld1q_f32(p[1] + o));
        y = w.fma<2>(y, vld1q_f32(p[2] + o));
        y = w.fma<3>(y, vld1q_f32(p[3] + o));
        y = w.fma<4>(y, vld1q_f32(p[4] + o));
        y = w.fma<5>(y, vld1q_f32(p[5] + o));
        y = w.fma<6>(y, vld1q_f32(p[6] + o));
        y = w.fma<7>(y, vld1q_f32(p[7] + o));
      }
      vst1q_f32(out + f, vmulq_n_f32(y, scale));
    }
    if (f < N)
    {
      // The last one to three frames: one more four-frame chain, keeping only
      // the block's own lanes. A frame on its own is the same chain, so this is
      // never slower than running them one at a time.
      float32x4_t y = bias;
      for (int k = 0; k < kHeadKernelSize; k++)
      {
        const LaneWeights<C / 4> w(hw + static_cast<size_t>(k) * C);
        const int o = hb[k] + f;
        y = w.fma<0>(y, vld1q_f32(p[0] + o));
        y = w.fma<1>(y, vld1q_f32(p[1] + o));
        y = w.fma<2>(y, vld1q_f32(p[2] + o));
        y = w.fma<3>(y, vld1q_f32(p[3] + o));
        y = w.fma<4>(y, vld1q_f32(p[4] + o));
        y = w.fma<5>(y, vld1q_f32(p[5] + o));
        y = w.fma<6>(y, vld1q_f32(p[6] + o));
        y = w.fma<7>(y, vld1q_f32(p[7] + o));
      }
      float last[4];
      vst1q_f32(last, vmulq_n_f32(y, scale));
      std::copy(last, last + (N - f), out + f);
    }
  }

  void PrewarmFromCache()
  {
    for (int li = 0; li < kNumLayers; li++)
      RestoreRingFromCache(_rings[li], _cached_layer_state[li]);
    RestoreRingFromCache(_head_ring, _cached_head_state);
  }

  void CacheStateAsPrewarmed()
  {
    for (int li = 0; li < kNumLayers; li++)
      CacheRingState(_rings[li], _cached_layer_state[li]);
    CacheRingState(_head_ring, _cached_head_state);
    _has_cached_prewarm_state = true;
  }

  PlanarWeights<C> _w;
  int _prewarm_samples = 0;
    #if defined(NAM_A2_PLANAR_X86)
  /// Run the eight-lane kernels on blocks long enough for them.
  bool _wide = false;
    #endif

  std::vector<float> _head_w;
  std::vector<float> _l1x1t;

  std::array<Ring, kNumLayers> _rings;
  Ring _head_ring;

  std::array<std::array<float, C>, kNumLayers> _cached_layer_state{};
  std::array<float, C> _cached_head_state{};
  bool _has_cached_prewarm_state = false;

  std::vector<float> _layer_in;
  std::vector<float> _cond;
  std::vector<float> _head_out;
  int _stride = 0;
};

} // namespace

bool a2_planar_runs_wide()
{
    #if defined(NAM_A2_PLANAR_X86)
  static const bool wide = cpu_runs_wide();
  return wide;
    #else
  return false;
    #endif
}

bool a2_planar_selects_wide(int channels)
{
    #if defined(NAM_A2_PLANAR_X86)
  if (!a2_planar_runs_wide())
    return false;
  if (channels == 8)
    return true;
  if (channels != 3)
    return false;
      #if defined(_WIN32)
  // Under Windows' x64 emulation, A2-Lite is faster on four lanes at every
  // block size measured, and A2-Full on eight. See the header.
  static const bool translated = translated_on_arm64();
  return !translated;
      #else
  return true;
      #endif
    #else
  (void)channels;
  return false;
    #endif
}

std::unique_ptr<DSP> create_a2_planar_model(int channels, std::vector<float> weights, double expected_sample_rate)
{
  const bool wide = a2_planar_selects_wide(channels);
  return create_a2_planar_model(channels, std::move(weights), expected_sample_rate, wide);
}

std::unique_ptr<DSP> create_a2_planar_model(int channels, std::vector<float> weights, double expected_sample_rate,
                                            bool allow_wide)
{
    #if defined(NAM_A2_PLANAR_X86)
  const bool wide = allow_wide && a2_planar_runs_wide();
  if (channels == 3)
    return std::make_unique<A2PlanarLite>(weights, expected_sample_rate, wide);
  if (channels == 8)
    return std::make_unique<A2PlanarFull>(weights, expected_sample_rate, wide);
    #else
  // No second width on ARM, and nothing of it in the ARM build: this is the
  // code that was here before there was one.
  (void)allow_wide;
  if (channels == 3)
    return std::make_unique<A2PlanarLite>(weights, expected_sample_rate);
  if (channels == 8)
    return std::make_unique<A2PlanarFull>(weights, expected_sample_rate);
    #endif
  return nullptr;
}

} // namespace a2_fast
} // namespace wavenet
} // namespace nam

  #endif // NAM_A2_PLANAR
#endif // NAM_ENABLE_A2_FAST
