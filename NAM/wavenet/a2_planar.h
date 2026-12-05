#pragma once

// Planar kernels for the A2 fast path: NEON on AArch64 and ARMv7, SSE2 on
// x86-64, and AVX on the x86-64 processors that have it.
//
// These are drop-in replacements for A2FastModel<3> and A2FastModel<8> that
// produce **bit-identical** output: not "within a tolerance", not "below the
// noise floor" -- the same float32 bits, sample for sample.
//
// The idea in one line: a2_fast keeps the channels of a frame adjacent in
// memory and vectorises across channels; these kernels keep each channel in its
// own plane and vectorise across *frames*, so one SIMD lane runs a2_fast's
// per-frame scalar reduction verbatim. Nothing is reassociated, which is what
// makes the bit-identity claim hold rather than being a lucky accident.
//
// -----------------------------------------------------------------------------
// Where this is active, and where it is not
//
// NAM_A2_PLANAR is defined only when the A2 fast path is being built for an ARM
// target that has fused multiply-add, or for x86-64 at its SSE2 baseline (see
// the x86-64 section for what else it requires). On every other target or flag
// set this header declares nothing, a2_planar.cpp compiles to an object with no
// symbols, the call site in a2_fast.cpp is preprocessed away, and the A2 path
// is byte for byte the code that is there today. There is nothing to regress.
//
// The gate was __APPLE__ && __aarch64__ at first, because Apple Silicon was the
// only place these had been built and measured. It has since been widened
// four times, each time on evidence rather than optimism.
//
// -----------------------------------------------------------------------------
// At a glance
//
// The promoted kernel is a2_planar in every case: one engine, six
// configurations. What varies is the tile width, how a weight reaches the
// multiplier, and -- at C=8 -- the shape of the conv loop.
//
//   target     submodel      C  tile  weights    C=8 conv loop
//   ------------------------------------------------------------------
//   AArch64    A2-Lite       3    32  by-lane    --
//   AArch64    A2-Full       8     8  by-lane    fold over lambdas
//   ARMv7      A2-Lite       3     8  broadcast  --
//   ARMv7      A2-Full       8     8  broadcast  plain loop nest
//   x86-64     A2-Lite       3     8  broadcast  --
//   x86-64     A2-Full       8     4  broadcast  plain loop nest
//   x86-64 /8  A2-Lite       3    16  broadcast  --
//   x86-64 /8  A2-Full       8    32  broadcast  output channel outermost
//
// The last two rows are not a seventh and eighth configuration of that engine
// but a second set of kernels in front of it: eight lanes instead of four, on
// the x86-64 processors that have AVX, chosen when the model is built. They
// have a section of their own below.
//
// "by-lane" is vfmaq_laneq_f32, which encodes the lane in the instruction;
// "broadcast" is vld1q_dup_f32 at the point of use, because ARMv7 has no
// by-element FMA at all, and x86-64 at this baseline has no FMA of any kind.
// The sections below say why the remaining two columns differ, and no
// difference was inherited -- each was measured on the part.
//
// The speed, all of it bit-identical to a2_fast over a full render:
//
//   part                  submodel      C  vs a2_fast  conditions
//   ------------------------------------------------------------------
//   Apple M2              A2-Lite       3       2.00x  see note
//   Apple M2              A2-Full       8       2.47x  see note
//   Cortex-A76 (Pi 500)   A2-Lite       3       2.87x  block 32
//   Cortex-A76 (Pi 500)   A2-Full       8       2.40x  block 32
//   Cortex-A17 (RK3288)   A2-Lite       3       1.47x  block 32, 1416 MHz
//   Cortex-A17 (RK3288)   A2-Full       8       1.42x  block 32, 1416 MHz
//   Core i5-8500T         A2-Lite       3       3.33x  block 32, MSVC 19.44
//   Core i5-8500T         A2-Full       8       1.59x  block 32, MSVC 19.44
//   Core i5-8500T         A2-Lite       3       2.13x  block 32, GCC 13.3
//   Core i5-8500T         A2-Full       8       1.67x  block 32, GCC 13.3
//   Core i5-8500T         A2-Lite       3       2.16x  block 32, Clang 18.1
//   Core i5-8500T         A2-Full       8       1.99x  block 32, Clang 18.1
//   Core i7-8700B         A2-Lite       3       2.02x  block 32, Apple clang 17
//   Core i7-8700B         A2-Full       8       1.46x  block 32, Apple clang 17
//
// The x86-64 rows name the compiler because there the compiler moves the
// figure as much as a change of part would. See the x86-64 section below.
// They are the four-lane kernels, which is what an x86-64 part without AVX2
// runs. Both parts in them have it and now run eight lanes: the i5-8500T
// reads 3.8x to 5.8x there, tabulated in the eight-lane section, and the
// i7-8700B has not been measured again.
//
// The M2 rows are carried from the Apple Silicon campaign these kernels came
// out of, and have not been re-measured since; every other row is a direct
// measurement of the code as it stands. The i7-8700B rows are bench_a2_planar
// on a hosted Mac, two seconds of audio a pass and bit-identical over them
// rather than over the full render. The A76 rows are at a 32-frame block,
// which is why they do not match the 2.13x/2.94x quoted just below -- same
// code, different block size, not a discrepancy.
//
// Note the inversion. On the M2 the wide model wins bigger; on both ARM parts
// the narrow one does. That is the same architectural story as the tile widths
// further down, and the reason none of this travels between targets by
// assumption.
// -----------------------------------------------------------------------------
//
// AArch64 generally:
//
//   * Bit-identity holds off Apple. The property it leans on is the compiler
//     contracting a*b+c into an FMA inside a2_fast's *own* 3-channel branch,
//     which is a toolchain behaviour, not an architectural one. Checked on a
//     Cortex-A76 (Raspberry Pi 500, Ubuntu 24.04) under GCC 13, and on Neoverse
//     N2 under GCC 14 and Clang 18: both submodels bit-identical to a2_fast,
//     max|diff| exactly zero, over a full render.
//
//   * The speed holds too, though the shape of the win is not the same. On an
//     M2: 2.47x on A2-Full and 2.00x on A2-Lite. On a Cortex-A76: 2.13x and
//     2.94x. Faster on both parts, on both submodels. (At a 32-frame block the
//     A76 reads 2.40x and 2.87x; see the table above.)
//
// ARMv7-A with NEON and VFPv4 (see the caveats below, which are load-bearing):
//
//   * Measured on a Rockchip RK3288 (quad Cortex-A17, ASUS Tinker Board), GCC
//     13.3, clock-pinned to 1416 MHz, over the same 523,808-frame render. Both
//     submodels bit-identical to a2_fast, max|diff| exactly zero.
//
//   * A2-Full 78.79% -> 55.63% of one core and A2-Lite 12.29% -> 8.36% at
//     32-frame blocks (1.416x and 1.470x). Smaller than the AArch64 wins, and
//     on this part that is the difference between one instance per core with
//     nothing left over and one with room for the rest of a signal chain.
//
// __aarch64__ specifically, rather than a spelling that would also catch MSVC's
// _M_ARM64. That is deliberate and is the one part of the old gate worth
// keeping: MSVC at /fp:precise does not contract a*b+c into an FMA, so the
// reference branch it would be compared against computes something else, and
// bit-identity -- the whole claim -- would not hold. clang-cl on ARM64 defines
// __aarch64__ and is fine.
//
// The ARMv7 arm of the gate additionally requires __ARM_NEON and
// __ARM_FEATURE_FMA, and both are load-bearing rather than defensive:
//
//   * Without NEON there is no kernel at all.
//   * Without FMA, Eigen stops defining EIGEN_VECTORIZE_FMA and selects the
//     non-fused vmlaq_f32 for every pmadd, which changes a2_fast's *own* C=8
//     arithmetic. The kernels would then be bit-identical to a reference that
//     is no longer there. -mfpu=neon alone reaches that state; -mfpu=neon-vfpv4
//     is what makes the comparison meaningful.
//
// -----------------------------------------------------------------------------
// Three caveats on ARMv7, stated here rather than buried
//
//   1. **Bit-identity rests on FPSCR.FZ.** AArch32 Advanced SIMD is
//      *unconditionally* flush-to-zero for single precision, while the VFP
//      scalar code these kernels are compared against honours the FZ bit. The
//      two agree bit-for-bit only when the host has FZ set -- which audio hosts
//      usually do, and which a host application is under no obligation to do. If
//      FZ is clear and a denormal reaches a layer, the NEON kernel and the
//      scalar reference will differ. This is the one condition under which the
//      claim above is false. AArch64 has no such caveat: there FPCR.FZ applies
//      to scalar and vector alike, so both sides move together.
//
//   2. **The C=8 claim is a GCC claim.** Under clang 18.1.3 on this target
//      Eigen's gebp_kernel emits non-fused vmla.f32, so a2_fast itself computes
//      different bits (reference checksum -17.478711597881365 under GCC against
//      -17.478718637490147 under clang) and these kernels land 127.5 dB from it
//      rather than at zero. The general honest form of the claim is
//      "bit-identical wherever the reference contracts its own FMAs".
//
//   3. **The C=3 speed is a GCC claim**, for an unrelated reason: clang declines
//      to inline the tile helpers and spills the accumulators the kernel exists
//      to keep in registers, which costs most of the win. Correctness is
//      unaffected; only the speed is.
//
// -----------------------------------------------------------------------------
// x86-64, where the kernels are the same and the arithmetic is not
//
// On ARM the reference fuses every multiply-add, so the kernels do. On x86-64
// built at its SSE2 baseline -- which is what a plugin that has to run on every
// 64-bit machine is built at -- there is no FMA instruction to contract into.
// a2_fast's scalar branch computes round(round(a * b) + c), and Eigen's pmadd
// without EIGEN_VECTORIZE_FMA is padd(pmul(a, b), c), on four-wide packets as
// under NEON. So the order of operations to reproduce is the one the kernels
// already reproduce; only the rounding of each step differs, and it differs in
// the reference too.
//
// That is the whole port. a2_planar.cpp defines the eleven NEON operations the
// kernels are written in on top of SSE2, under their own names, with one
// deliberate exception: vfmaq_f32 becomes a multiply and then an add. No loop
// is duplicated, and the ARM kernels are untouched: GCC and Clang emit the same
// instructions for this file on AArch64 and ARMv7 as they did before it.
//
//   * Measured on a Core i5-8500T under MSVC 19.44 (Windows 11), and under GCC
//     13.3 and Clang 18.1 (Ubuntu 24.04). Both submodels of three models
//     bit-identical to a2_fast under all three compilers, max|diff| exactly
//     zero: over a 523,200-frame render at 32-, 64- and 256-frame blocks, and
//     over shorter ones at block sizes down to a single frame.
//
//   * A2-Lite 3.3x-3.4x under MSVC and 2.1x-2.2x under GCC and Clang; A2-Full
//     1.4x-1.6x under MSVC, 1.5x-1.7x under GCC, 1.8x-2.0x under Clang, across
//     those three block sizes. Under every compiler A2-Full gains most at small
//     blocks, because that is where the reference is slowest. The A2-Lite
//     figure under MSVC is large because the reference it is measured against
//     is slow there, not because the kernel is fast: the kernel's own time is
//     within a few percent of GCC's.
//
//   * Measured again on a Core i7-8700B under Apple clang 17 (macOS 15), which
//     is what opened the gate on macOS: A2-Lite 2.0x-2.1x and A2-Full 1.3x-1.5x
//     across the same three block sizes.
//
//   * Small and odd blocks, 29 sizes from 1 to 1024 frames, under Apple clang
//     17 (i7-8700B), GCC 13.3 (Xeon 6975P-C) and MSVC 19.44 (EPYC 9V74):
//     bit-identical at every size and none slower than a2_fast. A2-Lite gains
//     least at two-frame blocks -- 1.40x, 1.37x and 1.62x in that order -- and
//     A2-Full at the largest, 1.27x, 1.31x and 1.23x. What is left of a block
//     that is not a multiple of four takes its own path on x86-64 to get
//     there; see a2_planar.cpp.
//
// Each term of the gate is there because without it the reference computes
// something else, and the kernels would be bit-identical to code that is no
// longer running:
//
//   * **No AVX, no FMA** (__AVX__, __FMA__). With FMA available the compiler
//     may contract a2_fast's scalar chain and Eigen fuses its pmadd, so
//     a2_fast's own output changes; with AVX Eigen moves to eight-wide packets,
//     whose product paths were not checked against this order. This is also
//     why the eight-lane kernels are selected at run time and not by building
//     with AVX: they are exact only against a reference built without it.
//   * **No fast-math** (__FAST_MATH__, _M_FP_FAST), which licenses the compiler
//     to reassociate the reference.
//   * **Eigen vectorising** (no EIGEN_DONT_VECTORIZE), because the scalar
//     product paths were not checked.
//   * **Not ARM64EC**, which defines _M_X64 and is not x86-64.
//
// There is no flush-to-zero caveat of the ARMv7 kind. MXCSR's FTZ and DAZ bits
// govern scalar and packed SSE alike, so the kernel and the reference move
// together whatever the host has set.
//
// What was not measured: the tile ladders anywhere but the i5-8500T. Those in
// a2_planar.cpp are GCC's and Clang's there, with MSVC timed at each width
// chosen and at one neighbour of it; Apple clang and the AMD part ran the
// widths as chosen.
//
// -----------------------------------------------------------------------------
// x86-64, eight lanes
//
// The four-lane kernels leave half of every register an AVX part has unused.
// The eight-lane ones are the same chains on 256-bit registers: eight frames
// of a channel to a register, a multiply and then an add per term, never
// fused. A lane of vmulps and vaddps is the same IEEE operation as a lane of
// mulps and addps, so each frame's result is the one the four-lane kernel
// computes for it, which is the one a2_fast computes.
//
// What makes that safe to ship is what does not change:
//
//   * **The build.** It stays at the SSE2 baseline, and the gate above still
//     closes if AVX is enabled for it, so the reference is the reference it
//     was. Only the eight-lane functions are compiled for AVX, one by one
//     (a target attribute under GCC and Clang; MSVC needs nothing), in this
//     same translation unit. No second object, no build flags, nothing for a
//     build system to get wrong.
//   * **The four-lane kernels.** They are what runs on every other x86-64
//     part, and on this one for what is left of a block: the eight-lane
//     kernels take whole runs of 32, 16 and 8 frames from the front of it and
//     return how far they got. A block of fewer than eight frames never
//     enters them.
//   * **ARM.** None of this is compiled there.
//
// **Selection** happens once, when a model is built: CPUID says AVX, the
// operating system says it saves the upper halves of the registers (OSXSAVE,
// and XCR0 with the XMM and YMM bits set), and CPUID says AVX2. The kernels
// use no AVX2 instruction; that bit stands in for "256-bit arithmetic is
// worth using here", which CPUID does not otherwise report. It keeps Sandy
// Bridge and Ivy Bridge, AMD's Bulldozer line and Jaguar on four lanes.
//
// One exception, made per model: an x86-64 build that Windows runs translated
// on ARM64 (its x64 emulation, Prism) runs A2-Lite on four lanes. The emulator
// reports AVX2, so the test above passes, but what eight lanes are worth there
// is what it makes of them. On a Snapdragon X Elite (X1E80100) under Windows
// 11 26200, MSVC 19.44, bench_a2_planar over five seconds of audio a pass,
// mean of the three test models, bit-identical throughout:
//
//   block   A2-Lite, eight over four   A2-Full, eight over four
//   ------------------------------------------------------------
//       8                      0.64x                      1.21x
//      16                      0.83x                      1.25x
//      32                      0.86x                      1.52x
//      64                      0.92x                      1.57x
//     128                      0.96x                      1.60x
//     256                      0.96x                      1.59x
//    1024                      0.96x                      1.58x
//
//   * 13 block sizes from 8 to 1024 frames: A2-Lite is slower on eight lanes
//     at every one, for each model on its own (0.97x at best), and A2-Full
//     faster at every one (1.12x at worst, at 12 frames). Below eight frames
//     the two are the same code. So the exception depends on the model and not
//     on the block size, and A2-Full keeps eight lanes under emulation.
//   * Why A2-Lite loses there was not established. What it is not is a
//     difference in output: the four-lane kernels are the ones every x86-64
//     part without AVX2 runs, held to the same reference.
//   * IsWow64Process2 is what tells (see translated_on_arm64() in
//     a2_planar.cpp): it gives ARM64 as the native machine to an emulated
//     process, where GetNativeSystemInfo says AMD64 and CPUID says what the
//     emulator chooses. It is asked once per process, when the first A2-Lite
//     model is built on a processor that can run eight lanes, and on an x86-64
//     machine the native machine it reports is AMD64, so nothing changes there.
//
// a2_planar_runs_wide() says whether the processor can run eight lanes, and
// a2_planar_selects_wide() whether a model of a given width does.
//
// Measured on the Core i5-8500T, bit-identical to a2_fast throughout:
//
//   compiler     submodel   vs a2_fast  vs four lanes  conditions
//   ------------------------------------------------------------------
//   MSVC 19.44   A2-Lite         5.79x          1.74x  block 32
//   MSVC 19.44   A2-Full         4.43x          2.84x  block 32
//   GCC 13.3     A2-Lite         3.83x          1.79x  block 32
//   GCC 13.3     A2-Full         3.87x          2.29x  block 32
//   Clang 18.1   A2-Lite         4.03x          1.88x  block 32
//   Clang 18.1   A2-Full         4.45x          2.27x  block 32
//
//   * 32 block sizes from 1 to 1024 frames under each of the three compilers,
//     bench_a2_planar over one or two seconds of audio a pass: bit-identical
//     at every size, for the model that runs eight lanes and the one that is
//     held to four. From eight frames up the eight-lane model is faster at
//     every size, by 1.1x at the worst (A2-Lite at 15 frames, where seven of
//     them are left to four lanes) and by 2.0x to 2.1x (A2-Lite) and 2.4x to
//     3.1x (A2-Full) at 256 frames and beyond. Below eight frames the two are
//     the same code and read within 2% of each other, bar one reading of 4%
//     in the eight-lane model's favour.
//   * GCC's and Clang's binaries under QEMU as a Nehalem (no AVX) and a Sandy
//     Bridge (AVX without AVX2) run four lanes and nothing else, and as a
//     Haswell run eight; bit-identical in all three, no illegal instruction.
//   * No VEX-encoded instruction outside the eight-lane functions and their
//     helpers, by disassembly, under all three compilers. (MSVC's object has
//     four vpmullq in each of two other functions: its vectoriser's own
//     AVX-512 path, behind its own run-time check, and there without any of
//     this.)
//
// What was not measured, and a reader with the part should: anything from AMD;
// the parts that have AVX2 and execute a 256-bit operation as two 128-bit
// halves (Zen and Zen+, and Intel's E-cores), where eight lanes should be
// level with four rather than ahead of it; Apple clang; an x86-64 build
// running translated under Rosetta 2, which reports AVX2 in its current
// versions as Prism does and may or may not treat eight lanes the way Prism
// does, so the exception above leaves it alone; and the parts with AVX and no
// AVX2, which is why the selection leaves them where they were.
//
// The kernels are shaped by three compilers, and each difference is at the
// point in a2_planar.cpp where it is made: accumulators are named variables
// because MSVC keeps an array of them in memory, the short loops over taps
// and channels are held as loops under GCC because unrolled it loads every
// weight before the first product, and the widest A2-Full tile runs four
// chains under MSVC and eight elsewhere because that is what each was faster
// with.
//
// -----------------------------------------------------------------------------
// What is per-architecture here, and why none of it was inherited
//
// Two things vary by target, and neither changes the output -- only the speed.
//
// **Tile widths**, and the difference is not a small one. They were swept
// separately on each architecture, and the AArch64 values are actively wrong on
// ARMv7: the C=3 ladder peaks at 32 frames on an M2 and at 8 on a Cortex-A17,
// with tile 32 running *slower than a2_fast* there. ARMv7 has 16 Q registers
// against AArch64's 32, and tile 8 is the last rung whose accumulators fit.
//
// **The shape of the C=8 conv loop**, which is the less obvious one and cost
// more to find. The AArch64 form unrolls the input and output channels with a
// fold over generic lambdas, because it needs each index as a compile-time
// value for the by-lane FMA encoding. ARMv7 has no by-lane FMA, so it gains
// nothing from that -- and loses a great deal: with 16 registers the
// accumulators cannot stay resident, and GCC schedules the unavoidable spill
// traffic far better for a plain loop nest than for the fold. The two forms are
// 68.7% and 55.4% of one core on the same part. See the comment at the branch
// itself for the instruction and memory-access counts.
//
// The general lesson, stated because it was learned the expensive way: porting
// these kernels is not a matter of widening the gate and re-sweeping the tiles.
// The first ARMv7 build of this file was bit-identical, passed every
// conformance check, and was still slower than the kernel it was ported from by
// enough to lose most of the win -- and nothing but a measurement on the part
// said so. Re-measure against the reference on the target itself, and do not
// trust a figure carried over from a lab kernel of the same shape.
//
// See A32-PATH.md in the NAMBench repository for the full ladder and the spill
// counts underneath it.
//
// NAM_DISABLE_A2_PLANAR opts out anywhere, which is what makes an A/B
// measurement against the reference a one-flag change.
// -----------------------------------------------------------------------------

#if defined(NAM_ENABLE_A2_FAST)

  #if !defined(NAM_DISABLE_A2_PLANAR)
    #if defined(__aarch64__)
      #define NAM_A2_PLANAR 1
    #elif defined(__arm__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA)
      #define NAM_A2_PLANAR 1
      /// 32-bit ARM: 16 Q registers, no by-element FMA, narrower NEON datapath.
      /// Selects the ARMv7 weight delivery and tile widths in a2_planar.cpp.
      #define NAM_A2_PLANAR_A32 1
    #elif (defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC)))                                           \
      && !defined(__AVX__) && !defined(__FMA__) && !defined(__FAST_MATH__) && !defined(_M_FP_FAST)                     \
      && !defined(EIGEN_DONT_VECTORIZE)
      #define NAM_A2_PLANAR 1
      /// x86-64 at its SSE2 baseline: 16 XMM registers, and no fused
      /// multiply-add -- so the reference rounds every product and every sum
      /// separately, and these kernels do the same. The x86-64 section above
      /// says why each term of this condition is there.
      #define NAM_A2_PLANAR_X86 1
    #endif
  #endif

  #if defined(NAM_A2_PLANAR)

    #include <memory>
    #include <vector>

    #include "../dsp.h"

namespace nam
{
namespace wavenet
{
namespace a2_fast
{

/// \brief Build the planar model for an A2 submodel, on the kernels that
///        a2_planar_selects_wide() picks for it here.
/// \param channels 3 (A2-Lite) or 8 (A2-Full); anything else yields nullptr.
/// \param weights The A2 weight stream, consumed in A2FastModel's order.
/// \param expected_sample_rate Passed through to DSP.
/// \return The model, or nullptr when this channel count has no planar kernel
///         (the caller then falls back to A2FastModel).
std::unique_ptr<DSP> create_a2_planar_model(int channels, std::vector<float> weights, double expected_sample_rate);

/// \brief Build the planar model for an A2 submodel at a lane width of the
///        caller's choosing.
/// \param allow_wide On x86-64, whether the model runs the eight-lane kernels
///        where the processor has them (a2_planar_runs_wide()); false holds it
///        to four lanes. Both widths produce the same bits, so this exists for
///        the tests and the benchmark, which need to reach both whatever the
///        selection is. Ignored on ARM.
/// The other parameters and the return value are as above.
std::unique_ptr<DSP> create_a2_planar_model(int channels, std::vector<float> weights, double expected_sample_rate,
                                            bool allow_wide);

/// \brief Whether the processor and the operating system here can run the
///        eight-lane kernels.
/// \return True on x86-64 parts that report AVX2 and an operating system that
///         saves the YMM state; false on ARM and on every other x86-64 part.
bool a2_planar_runs_wide();

/// \brief Whether a planar model of this width built here runs the eight-lane
///        kernels.
/// \return a2_planar_runs_wide() for supported widths (3 and 8 channels),
///         except for A2-Lite (3 channels) in an x86-64 process that Windows
///         runs translated on ARM64, which is faster on four lanes there.
///         False on ARM and for channel counts with no planar kernel.
bool a2_planar_selects_wide(int channels);

} // namespace a2_fast
} // namespace wavenet
} // namespace nam

  #endif // NAM_A2_PLANAR
#endif // NAM_ENABLE_A2_FAST
