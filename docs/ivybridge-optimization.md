# Ivy Bridge CPU inference optimization

## Goal
Radically improve actual generation throughput of MiniCPM5-15B-A2.5B Q4_K_M on existing CPU-only hardware without sacrificing model correctness. Work on opt/ivybridge, preserve upstream and existing builds. Base revision 6d44fea7edb4770532ca2e11ddb2b9cc37841959 (b13382). Report in Russian to operator; code/comments in English. Never claim unmeasured gains.

## Environment
NixOS, dual Xeon E5-2697 v2, 24 physical cores (HT off), 2 NUMA nodes, 128 GB RAM. AVX, F16C, SSSE3, SSE4.1/4.2; no AVX2/FMA. Local model at /data/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf (8.49 GiB). Existing baseline build build-gcc-lto-mkl/bin with GCC 16.2, -O3 -flto=auto -march=native -fopenmp, MKL 2023.1 GNU-threaded. ldd confirmed expected local libraries. CMake cache GGML_NATIVE=ON and explicit AVX/F16C/SSE42 flags OFF (not proof of missing SIMD). Preserve baseline binaries and use separate experimental build directories. Inspect existing CMakeCache and build.ninja to reproduce compiler/environment; avoid unnecessary large downloads.

## Measurements (tokens/sec)
All values historical, not necessarily identical settings.
- 24 threads, --numa distribute, f16/f16 KV, FA on, b2048 ub512, -lm none: pp512 31.87, tg32 14.69.
- 24 threads, tg128 at depth 0/512/1024/2048/4096, f16/f16: 13.35/11.00/9.56/6.57/4.87.
- q8_0/q8_0 at depth 0/1024/4096: 14.04/12.14/6.22; q8_0/q4_0: 9.57/9.36/7.35; q4_0/q8_0: 9.57/8.56/6.27; q4_0/q4_0: 9.38/8.75/7.03. KV quality not validated.
- q8_0/q4_0, --numa distribute, tg128 at depth 0/4096, thread counts 8:6.42/4.96, 12:9.07/6.45, 16:11.09/7.56, 20:11.99/8.12, 24:9.50/6.96.
- numactl --interleave=all, MKL_DYNAMIC=TRUE, same KV, 20 threads:10.27/8.79; 24:11.30/8.41. One socket 12 threads tg128 9.33/5.02.
- DSpark draft Q8_0, 20 threads, max draft 7 effective, ~49–51% acceptance, actual 7.34–8.15 t/s; no demonstrated benefit, do not prioritize. Baseline real server f16 24 threads 12.17 then 10.09 t/s as context grew.
- On earlier Qwen models GCC LTO MKL was good overall, MKL_DYNAMIC=FALSE badly hurt generation; OpenBLAS/Clang/no OpenMP/NUMA fork did not provide decisive improvement; PGO instrumentation impractically slow. Do not blindly repeat.
- Models on ZFS HDD array; -lm none preferred for predictable loading. No model replacement requested.

## Immediate investigation
perf record -e cycles:u -F 199 -g on llama-bench at depth 4096, n256, 20 threads, interleaved NUMA, q8_0/q4_0 KV, FA on yielded self samples:
flash_attn_ext_tiled 36.63%, ggml_vec_dot_q4_K_q8_K_generic 35.83%, ggml_vec_dot_q6_K_q8_K_generic 15.71%, MKL 2.71%, OpenMP barriers 3.11%. Includes prefill and other phases, not generation-only wall-time. perf_event_paranoid was 2 initially; user temporarily lowered it to 1 or may have restored it; do not alter sysctl yourself.
Source ggml/src/ggml-cpu/arch/x86/quants.c already contains #elif defined __AVX__ implementations of BOTH dot products, with 128-bit integer and 256-bit float operations. Earlier assumption that AVX code is missing was wrong. First inspect disassembly, actual symbol addresses, callers, dispatch tables, compile commands, backend variant and compiler macros. LTO symbol attribution can mislead. Establish whether generic is really executed, including possibility of separate callers. Use nm/objdump, perf annotate, optionally targeted instrumentation with minimal impact. Do not rewrite existing kernels without confirming bottleneck.
Then fix actual dispatch/build issue if present, validate with quantization tests and repeat baseline. If AVX is already active, investigate generic call sites and optimize measured hot loops. Next investigate Flash Attention tiled, KV types, AVX/F16C vectorization and cache/NUMA locality. Consider dedicated microbenchmarks and generation-only profiling. No unsupported ISA, no unsafe numerical shortcuts; check tolerances and model outputs.

## Benchmark protocol
Run baseline and candidate under same conditions, preferably >=3 repeats, record raw outputs, variation, model, commit, flags, CPU affinity, context depth and KV type. Example:
    numactl --interleave=all env MKL_DYNAMIC=TRUE ./build-gcc-lto-mkl/bin/llama-bench -m /data/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -ngl 0 -t 20 -p 0 -n 128 -r 3 -d 0,4096 -ctk q8_0 -ctv q4_0 -fa 1 -b 2048 -ub 512 -lm none
Also measure pp512 and longer contexts if useful. Ensure no concurrent benchmark competing for CPU. Preserve baseline, use separate output directories. Scripts should be reusable and configurable, not hardcode secrets. Use existing tests and compare against generic reference, including edge cases. Keep only measured improvements, document negative results too.

## Agent workflow
Read upstream AGENTS.md if present and follow its instructions. Inspect working tree before editing. Work autonomously in small steps, run tests and benchmarks locally, append findings and next steps to this document after each meaningful stage. Keep logs and scripts in sensible project paths; don't commit model files, build products, credentials, or unrelated changes. Commit focused changes on opt/ivybridge. Do not push automatically unless operator authorizes; never modify upstream/default branch. No sudo, no changes to system configuration, no disabling security or sandbox. If a command requires additional access or dependencies, ask operator for narrowly scoped approval or report blocker. First deliverable is a verified diagnosis of generic vs AVX and comparable baseline; then implement and validate improvements. Continue until a meaningful verified improvement or concrete blocker, and give concise report with commits, metrics, correctness results and next experiment.
