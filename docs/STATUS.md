# SNAX-FORGE Status

Open work: milestones, tasks and open items. What is built, and where its code lives: `docs/ARCHITECTURE.md`; why: `docs/DECISIONS.md`; the artefacts: `docs/CONTRACTS.md`. Done tasks are removed when their milestone closes (D117); their tables are in git history.

Status values: `todo`, `brief` (brief written), `wip`, `done`, `deferred`.

## Milestones

Done: M1, M4a, M3, M4b, M5, X1 (GVSoC learnt in `KULeuven-MICAS/snax-gvsoc-experiment`, which stays a playground), M16 (SNAX-GVSoC checked against snax_cluster's RTL, D123; what it measured in snax-gvsoc's `docs/notes/NOTES.md`), M14 (generation to SNAX-GVSoC and snax_cluster, D111), M13 (the block library, its composition and tier A; the cost tables and the cluster's synthesis; the paper's four workloads and their grids), P1 (the paper's plan, `docs/PAPER.md`). Open, in order (D116):

| Milestone | Content | Status |
|---|---|---|
| P2 | The paper (ISPASS 2027, due 18 Dec 2026) | `wip` |
| M7 | Front ends: NPBench's DaCe sources in tiers, integers first (D113); tier A is done | todo |
| M15 | Tiling: a DMA per tile | todo |
| M9 | `jacobi1d` | todo |
| M11 | Layers: HDC operations (conv2d, softmax and attention are built) | todo |
| M12 | Blocks and models: ResNet, Transformer, NVSA | todo |
| M6 | Contract freeze, when the contracts call for it | todo |
| M8 | Automated DSE over recipes, when sweeps call for it | todo |
| M10 | Cosim of one accelerator (D52) | todo |

M7's tiers interleave with the rest (ARCHITECTURE §8): tiers B, C and P, M15, tier D with the GeMM (M9 inside it), then tier E.

## Later Milestones

The tasks are a first cut; each milestone is planned in a round of its own.

| Milestone | Tasks | Content |
|---|---|---|
| P2 | PAP4 | The paper, every number from a checked-in command (danknight-development's `numbers.py`); the tests checking them follow after the submission |
| M7 | FE1b, FE1c, PACK1, FE1d, FE1e, FE2, FE3 | The tiers of PAPER §6.1 after tier A (D113): FE1b tier B, FE1c tier C, PACK1 tier P (requantization and the int8 kernels left), FE1d tier D, FE1e tier E; FE3 is C2's coverage table. Every target kernel is staged in `kernels/` (`pixi run kernels`) |
| M15 | LOW3b | A tile transform and a DMA per tile, an L2 slice per tile, reductions over tiles (open item 44) |
| M9 | J1 | Stencil BRM with reuse and double buffering (open item 76) |
| M11 | LAY3 | HDC bind, bundle and similarity |
| M12 | BLK2–BLK4 | A ResNet basic block, a Transformer encoder block beyond E2E3's one layer, an NVSA pipeline; JEPA if it adds a case |
| M6 | F1–F3 | Package layout and CI; versioned schemas for every contract (closes open item 1); registries and namespaced attrs |
| M8 | DSE1–DSE5 | Search over recipes; replacement across the BRM library; parameter choices; memory-plan policies (D86); a sweep runner |
| M10 | COS1, COS2 | One accelerator's RTL in place of its model, and the mismatch of its latency and II per BRM (D52) |

## The local RTL check

The local RTL check (D123) runs one program on SNAX-GVSoC and, through snax_cluster's `snax-forge-check`, on vsim, and gives each bundle a verdict: PERFECT, NEAR (a counter's gap beyond its fill or 20 cycles, the larger, up to 10 % of its count, D223), WARNING (up to 15 %) or FAIL. Every bundle below has its `forge data` exact; the cycles are the program window. A run's counters are in its `snax-forge-check` output.

The full set (D195) at its last run, 1 Dec 2026: 20 bundles, 11 PERFECT and 9 NEAR. `matmul_v4` and `matmul_v3`, added to the set since, were last checked in the table after it.

| Bundle | SNAX-GVSoC | vsim | Verdict |
|---|---:|---:|---|
| vecadd_v1_1 at W = 1 (sliced) | 247 | 273 | PERFECT |
| axpy_v1 | 216 | 247 | PERFECT |
| dot_v4 | 422 | 445 | PERFECT |
| mvt_v1_2_2 at W = 8 | 4614 | 4707 | NEAR 0.2 % (open item 65) |
| bicg_v4_1 | 1408 | 1407 | PERFECT |
| vecadd_v1 | 209 | 232 | NEAR |
| rowsum_v2 padded_rows | 363 | 376 | PERFECT |
| matvec_acc_v2 | 5924 | 5944 | PERFECT |
| mvt_v4_1_1 sequential | 12509 | 12593 | NEAR 0.2 % (open item 65) |
| mvt_v5 sequential | 1578 | 1646 | PERFECT |
| mvt_v6 | 899 | 922 | NEAR 0.2 % (open item 65) |
| atax_v4 | 796 | 825 | NEAR (open item 65) |
| gesummv_v1_1 (a one-stream op wider than its input, k from its CSR) | 2454 | 2516 | NEAR 0.8 % (open item 209) |
| gesummv_v2_1 (an axpby, k1 and k2 from their CSRs) | 1372 | 1432 | NEAR |
| gesummv_v4 (a join: two links into one unit, each a buffer of depth 1) | 878 | 896 | PERFECT |
| mlp_int_col3_v1 (a requant, a seed into a new container, a linked one-lane requant, a held link into a seeded bank) | 1414 | 1445 | NEAR 0.2 % (open item 65) |
| gray_blur_threshold_v2 at 16 × 16, W = 8 (the halo on a link, a second linked group, axpbypcz and the threshold's CSR) | 407 | 415 | PERFECT |
| vsum_v1_1 at i8, W = 8 (packed d_out 2) | 158 | 180 | PERFECT |
| dot_v3 at i16, W = 4 (packed d_out 2) | 323 | 354 | PERFECT |
| dot_v3 at i32, W = 2 | 486 | 509 | PERFECT |

Every other design at its last check (2026), the workloads' picks among them:

| Bundle | Checked | SNAX-GVSoC | vsim | Verdict |
|---|---|---:|---:|---|
| mlp_int_v3 at 8 × 16, W_rq 4 (`mlp_array_grid`'s M1 star; the run side) | 12-08 | 1179 | 1184 | FAIL (open item 214) |
| conv2d_int_v1_1 (the seed held in 4 parts, D226) | 12-08 | 537 | 539 | NEAR (open item 65) |
| ds_cnn_v1_2 at C_d = 2, B_w = 2 (the conv's seed held in 2 parts) | 12-08 | 2009 | 1972 | NEAR (open item 65) |
| ds_cnn_v1_3 (the conv's seed held in 2 parts) | 12-08 | 2234 | 2071 | NEAR (open item 65) |
| sep_c32_dw8_pw8x8 (`ds_cnn_v1_2` at H = 25, W = 5, C = 64, N = 12, full data) | 12-08 | 24759 | 24905 | NEAR (open item 65) |
| softmax_exp_int_v1 (the row max held for its row, D227) | 12-07 | 450 | 511 | NEAR (open item 65) |
| mm_tail_int_v2 (a port's type per task both ways, a group on a prefix, D231 · D232) | 12-07 | 501 | 494 | PERFECT |
| encoder_int_v1 under `reuse` (T1, 20 tasks) | 12-07 | 2585 | 2483 | NEAR (open item 65) |
| encoder_int_v2 (T2, 14 tasks) | 12-07 | 1896 | 1873 | NEAR (open item 65) |
| conv2d_int_v1 (the column form: a `Mac` of 16 lanes, x a sliced int32 broadcast, D221's seed) | 12-04 | 552 | 548 | PERFECT |
| conv2d_int_v2 (the row form: x shared over 16 copies, the seed on a copy variable) | 12-04 | 323 | 330 | PERFECT |
| dwconv2d_int_v1 padded_rows (9 lanes over two maps, 8 copies, the [8, 3, 3] beat, D220) | 12-04 | 341 | 353 | PERFECT |
| pwconv2d_int_v2 (the inner array, a pixel tail on pad copies) | 12-04 | 268 | 287 | PERFECT |
| ds_cnn_v1 (five accelerators, the depthwise and pointwise units each over four layers) | 12-04 | 1755 | 1729 | NEAR |
| ds_cnn_v1_1 (one accelerator, its movers shared by five groups, D222's runs) | 12-04 | 2228 | 2066 | NEAR |
| matmul_v4 (the inner array, 8 × 8 dots of 8) | 12-01 | 271 | 279 | PERFECT |
| matmul_v4 tiled | 12-01 | 271 | 279 | PERFECT |
| matmul_v3 (the outer array, a bank `Mac` at 8 copies, A sliced per channel) | 12-01 | 455 | 476 | NEAR (open item 65) |
| gemm_v3 (the inner array, then one axpby) | 12-01 | 417 | 428 | NEAR (open item 65) |
| matmul_v4 interleaved (D219, A and B copied in by 2-D copies) | 12-01 | 299 | 337 | NEAR (open item 65) |
| blur_rows_v1 at 64 × 64, W = 8 (a halo on its reader, H = 1) | 11-30 | 790 | 821 | PERFECT |
| blur_rows_v1 at 64 × 64, W = 1 (a halo behind a slicer, H = 2) | 11-30 | 4375 | 4421 | PERFECT |
| I3, I1 per stage (`gray_blur_threshold_v1`) at W = 1 | 11-30 | 66276 | 66353 | PERFECT |
| I1 at W = 8 | 11-30 | 9395 | 9466 | NEAR |
| I1 at W = 32 | 11-30 | 3309 | 3390 | NEAR 0.2 % (open item 65) |
| I2 chained (`gray_blur_threshold_v2`) at W = 8 | 11-30 | 5285 | 5340 | NEAR (open item 65) |
| I2 at W = 32 | 11-30 | 2238 | 2283 | NEAR 0.2 % (open item 65) |
| M1 shared (`mlp_int_v1`), W = 8 | 11-29 | 14543 | 14597 | PERFECT |
| M1 shared, W = 32 | 11-29 | 5125 | 5173 | NEAR |
| M2 per layer (`mlp_int_v2`), W = 8 | 11-29 | 13963 | 14046 | NEAR |
| M2 per layer, W = 32 | 11-29 | 4504 | 4598 | NEAR 0.1 % (open item 65) |
| M3 chained (`mlp_int_col3_v1`), W = 8, W3 = 8, R3 = 2 | 11-29 | 13677 | 13740 | NEAR |
| M3 chained, W = 32, W3 = 8, R3 = 2 | 11-29 | 4428 | 4490 | NEAR 0.2 % (open item 65) |

## Next Up

After the paper's submission on 18 Dec, CLN5's rounds finish (`claude/cln5-kickoff-2026-12-09.md` in the project); then, each a task of its own:

- **L2V1**: each container the DMA moves drawn in the DFG views as its L2 copy with a DMA edge into L1, and a DMA row in the estimate from the memory plan, $\sum_c (\lceil B_c / 64 \rceil + t_0)$ for a 512-bit DMA and a fixed cost $t_0$ per transfer read from a SNAX-GVSoC run (amends D155), checked against the run's DMA tasks.
- **XBAR1**: an interconnect marker per running accelerator, $u = \sum_s \mathrm{ch}_s / n_{\mathrm{banks}}$ over its streamers' channels, green at $u \le 0.5$, orange up to 1, red above, the thresholds platform fields (D85), a design note (C§6) in the estimate, `design.md` and the editor.
- **DACE2** (open item 130): a `dace_tuned` case in hls-exercises beside `dace`, tuned only with DaCe's own transforms and library expansions, through Vitis, synthesis and power as the other HLS cases.
- M7's tiers B, C and P.

## Open Items

Questions not decided yet, each with what would close it. Numbers are never reused; a closed item is removed, and where it closed is in git history. Next free number: 216.

1. BRM dataflow notation: `affine` and `stream` (D70), frozen in M6.
2. What automated search reads and how a sweep is configured (DSE1, M8).
18. The L1 address map is fixed and word-interleaved, so the design point states no banks; a registered map kind if snax_cluster's differs.
27. Generating a BRM from Chisel, SystemVerilog or HLS sources. Far future.
28. Implementations whose `source` is SystemVerilog or HLS: only `chisel` until one is needed.
33. An MLIR importer that writes `.snaxdfg` directly.
34. A hand-edited `.snaxdfg` runs through the flow (D108) but cannot be replayed or swept, and the design checks' fixes speak of the recipe.
36. Control flow in SNAX-DFG: a sequential `loop` kind and a `branch` kind, registered when a kernel needs them (M9).
37. The expression grammar has `+ - * //`, `>>` (D228), `max`, `min` and casts; branches need comparisons.
38. The DMA moves a container as contiguous whole beats (D105) and a `transpose` copy inside L1 one element a burst (D182); strided or 2-D transfers to and from L2 when a kernel needs them.
40. Switching runs in the viewer clears the selected cycle.
41. A report glossary, a "where the cycles went" ranking and the knobs' `--set` paths: on hold.
44. Reductions over tiles need partial sums and a final combine; until then no tile loop sits around a `reduce` memlet (LOW3b).
53. A link between two accelerators: amends D12 and D51 and the SNAX shell. Parked (D112).
65. SNAX-GVSoC and the RTL differ by a few cycles past a counter's fill, each NEAR within D223's floor: the streamers' head start before START (snax_cluster's L0 prefetches lines and branch targets, GVSoC's I-cache does not), L1 contention where the two crossbars order requests differently, and the DMA's timing beside a running group. Seen on the shared movers (`mvt_v1_2_2`), the transposed copy (`mvt_v4_1_1`), the seeded bank and fork (`mvt_v6`, `atax_v4`), `bicg_v2_1` under `pipeline`, the MLP's linked layers, the image pipeline's gray groups, the arrays (`matmul_v3`, `gemm_v3`, interleaved `matmul_v4`), the softmax and the encoders, the held conv, and `paper/limits.json`'s ten heaviest points (2 PERFECT, 8 NEAR). Next: a trace of a task's first beats on both, with a waveform on vsim, when a kernel's numbers need it.
67. The core's timing beyond its loads (D125), kept as is (D123): `dmstati` polled every 5 cycles on the RTL against 2 and a SNAX CSR poll 5 against 6; the DMA core's copies a cycle or more faster; atomics to DRAM one access (the exit's barrier about 50 cycles shorter); a store or AMO after a pending L1 load waits here; an L1 load after a DRAM load reaches the crossbar up to 13 cycles early. So the short designs' windows run 14–23 % longer on vsim (snax-gvsoc NOTES.md, "The core and its timing"); the quiet build's sections (D135) compare them section by section.
68. Generation is spread out: snaxgen and Chisel in snax_cluster, clustergen and regtool outputs copied into snax-gvsoc's `sw/` (D126), `snax_hjson` and its timing constants, `snax_forge/gen` with the bundle and the runtime's headers. One generator for the rest when a design needs it.
69. The SNAX crossbar's AXI input is wired but no program sends through it, on either side (snax-gvsoc NOTES.md, "The crossbar and the sparse interconnect").
74. The iDMA through the sparse interconnect as ports, instead of the superbank mux: a snax_cluster design change, for exploration.
75. Sparse granularity above 1: the crossbar supports it, checked against an elaborated RTL module, but no target uses it.
76. Where reuse lives: each loop in the streamer, the accelerator's state or its lanes, every unit described to the level above by r, ports, throughput, latency, state and area. A research direction (PAPER §10); J1 may become jacobi1d in three placements, with jacobi2d.
78. The streamer as an input of its own (amends D84 and D134): the remaining knobs and per-streamer overrides out of the platform, a frozen streamer file as input.
82. SNAX-GVSoC dumps the output regions at exit, so the flow could compare them itself; until then the check is the program's own (D136).
89. snax_cluster fixes, each its own PR there: its testharness leaves the cluster's CSR port undriven (a task-queue CSR, `0x5FE`, `0x5FF`, would hang); its generated SV is not reproducible (`ComplexQueue`'s unseeded queue names, the streamer header's timestamp); `Streamer.scala` lines 188–189 build each `ReaderWriter` from `readerWriterParams(i / 2)` and `(i / 2 + 1)` where `(2 * i)` and `(2 * i + 1)` are meant (GeMMX has one pair, so nothing breaks today); it tests `snax_acc_cfg[0]`'s truthiness, so the schema's `snax_acc_cfg` items carry no defaults.
92. The per-group busy and done pins (D146) into a hardware barrier in the cluster, like `snitch_hw_barrier`, so a core waits on the groups instead of polling: a snax_cluster template change, then SNAX-GVSoC. Parked: snax_cluster leaves them unconnected.
94. A masked last beat, the hardware alternative to padding a tail (D144): a lane-valid mask from a CSR, so a tail needs no pads in the data.
96. The measurements of a linked group: per-unit and per-link events (the converter reads a linked group at its boundary), the run viewer's view of it, bank and port statistics, the export CSV, the area × cycles metric.
99. L2 in SNAX-DFG: containers get a level, and an L2-to-L1 move becomes a DMA copy node placed by a transform, so tiling can choose what moves per tile; today lowering derives the DMAs from the memory plan (D64, D86). With M15's LOW3b and L2V1.
100. Unmapped work on a core: a node no accelerator runs becomes core code, which needs `graph.unbound` (C§6) relaxed; until then the estimate counts it at one cycle per iteration (D155, `UNMAPPED_CYCLES_PER_ITERATION`).
103. A unit with L ≥ 1 on a wire into a consumer with T = 1 could borrow the consumer's test as an L-0 unit does, dropping `mac_jobs_counter` in dot 4–6.
106. A fold reading through a tail a container whose pad words its producer never writes (dot 1 at W_mul = 8, W_sum = 10) needs the program to write the fold's identity there first; `connect.pad` refuses it until then (D144).
108. Several `snax_acc_cfg` entries on one core: the range decoder between entries in place of `snax_acc_mux_demux` and 0x7C6, and `snaxgen.py:620` building every entry; untested since SLOT1. A custom prefix (`--set accelerator_slot=<x>`) is untested past the generator's file names.
109. Overlap of independent accelerators beyond D179's schedules: gathering starts that are not adjacent in the derived order, and the quiet build's power windows of a pipelined run.
115. An ALU SIMD: the `simd` BRM's `op` as an R/W CSR and its op set a design param, once one unit runs several ops (D165, `atax_v1_1`).
116. `gen.span` refuses a unit of span > 1 reading an outer input (a serial unit straight from its streamer); lifted when a kernel needs such a point.
117. Reuse's leftovers (D166): a block and a group of one name (`dot`) are selected together; a collapsed matvec in mvt has no outer loop, so both halves read `A[0:M, 0:N]`; `name_block` is left out of the marks.
118. The run viewer (`pixi run view`) got no new features until the paper; after it, its place beside the DFG views is to be decided.
119. The cost estimate reads the graph only, so a layout pass's padding (`padded_rows`) is not in its memory bytes; the design report and the memory plan count it.
122. A Mac expansion: W multipliers into a W → 1 adder tree and one accumulator as one unit, dropping the second unit's counters from the control unit (Ryan, 10 Nov).
123. Programming the next task while one runs: a design-time option to latch a group's settings at its start, off by default (D168).
124. job_width sized by the flow from the workload's largest JOBS and T; 32 stays the default (D152).
125. `<tag>_peripherals` made optional for minimal-area points, the CSR slots kept and reading 0 (D168).
126. `ReaderWriter` (snax_cluster's Reader and Writer behind one set of TCDM channels) for sharing one mover between a read port and a write port (D169 shares a role's movers only); needs a SNAX-GVSoC model (`UNMODELLED_MOVERS` in `snax_cfg.py`).
130. A tuned DaCe case for E7 (DACE2): `dace_tuned`, only DaCe's own transforms and library expansions; every tuned form computes the right result in C-sim at N = 2048, the lane forms need the kernel restated (hls-exercises `bench/dace_tuned/`).
134. Whether the narrow multiplier (D207) becomes the default; it would change the multiplying blocks' rows of the char tables, rerun with their narrow pairs.
135. snax-forge-experiments' `cluster-breakdown`, `cluster-energy` and `cluster-sweep` no longer reproduce their files (they read the ungated `alone` rows CG5 removed); remove them or point them at the gated tables.
137. A stalled datapath's inputs change without a fire (dot 3's datapath at W = 32 7.7 nJ above W = 16 for the same fires); the refusals are priced since D210, a count of input changes per unit when a figure needs it.
140. The default build waits on the DMA twice at the end, harmless; removed when `main.c` changes for another reason (D202).
142. The slicer and the packer in a synthesized design: cluster synthesis of `vecadd_v1_1` at W = 1 against HWCOST.
143. The core transpose, `data_transpose` by `core` (D182, refused today): 4 × 4 byte tiles in RV32 registers, about 10 000–11 000 cycles at 64 × 64 against the DMA's 10 923.
144. A copy under `serial` and the pipelined schedules (D179) holds the core on the DMA's 3-deep request FIFO, so what overlaps the copy is not measured; the estimate adds `copy_cycles` to every schedule.
146. Short bursts from L1 into DRAM are paced by the testbench's DRAM (B returns 2 per 7 cycles), busy 211 on the RTL against 155 on SNAX-GVSoC (snax-gvsoc NOTES, "The DMA").
147. `mvt_v4_1_1` through the cluster flow (synthesis, gate level, power); the copy alone is measured on the baseline netlist (X95).
152. i16 and i32 for tier A's type presets (`mvt_types`, `bicg_types`, `atax_types`, `gesummv_types`): only `i8` has run.
153. A pattern library for `lift`: stored `.snaxdfg` patterns matched bottom-up instead of importing every kernel a recipe names (0.75 s a process); with the reuse path's leftovers (a sub-recipe's `types` dropped, the span check skipping what it cannot evaluate).
156. A re-read input at N = W reads its one beat every row (bicg's p: loops `[1, 64]`, strides `[32, 0]`); dropping a loop of bound 1 ahead of the stride-0 one would read p once. The expected BUSY_COUNTER's fill leaves out a sliced input's first take (D180).
157. At `--trace stall` the converter pops a sliced input's word at the last firing that names it, where the reader pops it when the slicer takes it, so bicg_v2_1 and bicg_v4 stop at `convert.invariant`.
158. The bank as a memory (D191): a `SyncReadMem` of R rows against the registers built now, once a design needs R beyond what registers make cheap.
159. A carried seed's reader started late (D192) instead of reading the first strip and dropping it, saving M seed reads; needs a reader that starts apart from its streamer set.
160. `vectors.json`'s ShellEndToEndSpec only counts `bicg_v4_1`'s words: its seed reads back q's first strip through L1, which no fixed stream holds.
162. The converter refuses bicg_v4_1 and mvt_v5 sequential at trace level `stall` (the forked readers' FIFO counts; the seeded `Mac`'s seed reader); their recorded runs stay at `beat` and `task`.
163. `sandbox/blocks.py`'s `_outer_of` raises `_NoMatch`, which nothing on `apply_recipe` → `_fuse_outer` catches, so a sub-recipe naming a node outside the region escapes as an exception instead of a refusal.
164. A tailed split interchanged with the loop under it (`rowsum_v2` at M = 6, W = 4) fails the reference check at `interchange_map`; refuse it with its own message, or place the pad lanes so the check passes.
165. atax's one pass beyond the bank: strips of S = R·W columns of y, A read $MN(2 - 1/K)$ times for K strips; needs a fork that passes part of the beats (D196 forks every beat).
166. DATA1, every kernel's inputs uniform over the whole type in every experiment (Ryan's, not scheduled); `--set design.data=full` (D199) does it per run.
167. `GroupRule`'s done for a bank at L 0 comes early; no design reaches it (a bank is a `Mac`, L 1); `UnitDesc` could refuse rows > 1 at L 0.
168. A group reading through L1 what it writes in the same run is estimated as if the read waited for nothing (`atax_v4` before `link A`); LOWER could refuse it or order the reader behind the writer's rows.
170. A fork's buffer comes before the link into its reader (D196), so nothing says a FIFO is needed until `link` is refused; Ryan's later flow flags the branch and offers `link A` on the edge (a new decision).
171. snax_cluster's runtime keeps each hart's stack at the top of L1, but LOWER's layout check counts all of L1; the platform could reserve L1's top for the runtime. Low priority.
176. The TCDM bank logic (about 2 pJ a cycle idle, 5 to 16 running in `dot3_w8_cg`) moves with L1 traffic, so it is neither in the idle floor nor priced per access (D201, X103).
177. A program's window moves with its image: `--set design.data=full` moves code and data, so windows shift by up to ±50 cycles (3.6 %) through I-cache refills; forms closer than about 1 % in cycles are not ranked apart.
180. A 3 × 3 window (a 2-D blur, a stencil) needs line buffers, a row of beats held per row of the window; the halo link (D206) gives one row's neighbours only.
185. At gate level the datapath's int8 char prices are 1.28–1.46 of the netlist on eleven of tier A's thirteen int8 forms, none refitted on tier A; with the bank logic (open item 176) the parts left apart. The banks are counted from the SAIFs (X114), the logic stays in PrimePower's averaged mode (PITFALLS PT7, PT10).
186. `paper/e2e.json`'s `mlp_chain_w1` fails in the generator: a held input is one lane for all, and port b is held for a bank row without being a broadcast. Teach the generator a held input over several lanes, or drop the row.
191. A wire from a fold carries every partial sum, so a unit behind it switches T times a result (D216); gating the wire by its valid in the emitted RTL would stop that, a change to the RTL that needs a decision and the quick set on vsim.
192. The lane-strided layout for a row stencil (each lane a segment of each row, halo words a row): three aligned streams do the row blur with no link, for 12.5 % more L1 at 128 × 128; it needs a kernel of its own (as D208).
196. The DMA's 2-D copies of short rows (D219's interleaved tiles) take about 3.5 cycles a row on SNAX-GVSoC and about 1.5 more on vsim, outweighing what interleaving saves; interleave A and B in L2 too, or fit the DMA's per-burst cost on short rows and price the copy in the estimate.
197. Staggered tiles: A's and B's tiles packed but B's stored k-fastest and started one tile past a bank row, so a firing's two tiles never share a bank group; about 1 090 cycles against tiled's 1 251 at 64³. Needs a tile order in the layout, data.h and placement.
198. Visual wake words (MobileNetV1 at α = 0.25, 96 × 96 × 3) on CONV1's units with only the run-time sizes changed; the weights (about 200 KiB) need a DMA a layer from L2. First step: the estimate over the 26 layers.
199. The depthwise unit's other forms beside CONV1's pick: F1 taps in time (a `Mac` with lanes over channels) and F2 a row of taps in space; F1 tests whether the adder tree's energy saving holds for a 3 × 3 window.
200. F4, a depthwise unit with reuse: three row streams through beat-delay links give the 9 taps from 3 reads; a new block (a spec, a SNAX-GVSoC component, a char row).
201. A weight vector held for a job: the depthwise's 9 tap weights read once per channel tile and held, halving its L1 reads; a new held form and a D-number (D190 holds a scalar).
202. The crossbar's leakage table reads 1.41–1.72× the netlist's inside the cluster, so the design leakage is 1.13–1.28× the netlist's at W = 32; a leakage scale fitted on the cluster netlists would close it.
203. The estimate prices a bank's held, sliced input at a `FifoSlicer` pop every firing, the model once a row (D190); pricing it once a row moves bicg_v4_1's and mvt_v6's snapshots, so it waits for a round that refreshes them.
204. A tailed split over a symbolic range (qmul's 16 columns split by 32) makes `design` raise a `ValueError` in `dfg/pad.py`'s `split_factor` instead of a check's message.
205. A fully linked attention chain: a fork of a unit's output (E to the row sum and to E V), a held input over a link on `SimdLanes`, the array's copies linked into a unit's lanes.
206. `python -m tests.numbers` stops on the fixture `matmul_v4_interleaved` before it writes `tests/estimate/totals.json`; a snapshot is regenerated by running its loop with that fixture skipped.
207. `flow --trace beat` on a design with a typed port (D231) stops at `convert.invariant`: the check counts a typed port's beats against all its channels; it needs the task's `ENABLED_CHANNEL`. The run itself is fine.
209. The estimate leaves out bank conflicts beyond one beat (D155): streams of one array meeting each other (the tiled inner array at 64³, 677 busy cycles against 516), a block's 8 rows on the same banks where an operand's rows are a multiple of 64 bytes (the encoder's array tasks), the DMA against a running group (`gesummv_v2_1`, +16 to +21 cycles), a narrow reader against a wide writer (`gesummv_v1_1`), streams of accelerators running at once on the same banks (bicg_v2 under `pipeline`), and a unit's reader against its own writer under `staggered` (D234; qmul +12 to +20 %). A check by the banks each stream reaches, from its base, strides and row pitch, or an estimate of our own on top of the ideal one.
211. The per-layer split of keyword spotting against OpenGeMM on the run side, left out of the paper: GeMMX is faster on the conv and the pool and classifier, Atelier on a depthwise, the pointwise even.
212. `estimate/bits.py`'s `ctrl_registers` leaves out a held seed's control registers (about 34 bits a held unit, D226), so the KWS designs' control area is that low; adding them moves `paper/data/kws_grid.csv`'s area a little.
214. The RTL check fails at `mlp_int_v3` 8 × 16, W_rq 4 (`mlp_array_grid`'s M1 star): its layer-2 multiply counts 24 cycles on the RTL against 17 on SNAX-GVSoC, data exact, the netlist's counters equal the RTL's; likely the array's x broadcast meeting a bank conflict SNAX-GVSoC does not see.
215. On the netlist of the MLP's array designs three TCDM banks are read twice more than on the RTL, past `ram_compare`'s allowance (experiments PITFALLS Q14); cycles, counters and power windows are equal. Not looked into.

## Sync Reminders

- After every change done with Claude, update this file and log any design change in `docs/DECISIONS.md` (rules at its top).
- When a milestone closes, compact `docs/DECISIONS.md` and remove the milestone's done tasks from this file (D117).
