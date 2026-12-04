# SNAX-FORGE Status

Open work: milestones, tasks and open items. What is built, and where its code lives: `docs/ARCHITECTURE.md`; why: `docs/DECISIONS.md`; the artefacts: `docs/CONTRACTS.md`. Done tasks are removed when their milestone closes (D117); their tables are in git history.

Status values: `todo`, `brief` (brief written), `wip`, `done`, `deferred`.

## Milestones

Done: M1, M4a, M3, M4b, M5, X1 (GVSoC learnt in `KULeuven-MICAS/snax-gvsoc-experiment`, which stays a playground), M16 (SNAX-GVSoC checked against snax_cluster's RTL, D123; what it measured in snax-gvsoc's `docs/notes/NOTES.md`), M14 (generation to SNAX-GVSoC and snax_cluster, D111). Open, in order (D116):

| Milestone | Content | Status |
|---|---|---|
| M13 | The block library: basic blocks, their composition (D112) and dot's six variants; M7's tier A; BASE1's forge side | `wip` |
| M7 | Front ends: NPBench's DaCe sources in tiers, integers first (D113); tier A is in M13 | todo |
| M15 | Tiling: a DMA per tile | todo |
| M9 | `jacobi1d` | todo |
| M11 | Layers: conv2d, softmax and attention, HDC operations | todo |
| M12 | Blocks and models: ResNet, Transformer, NVSA | todo |
| P1 | Paper plan, alongside | `wip` |
| P2 | Paper draft | todo |
| M6 | Contract freeze, when the contracts call for it | todo |
| M8 | Automated DSE over recipes, when sweeps call for it | todo |
| M10 | Cosim of one accelerator (D52) | todo |

M7's tiers interleave with the rest (ARCHITECTURE §8): tier A inside M13, then tiers B, C and P, M15, tier D with the GeMM (M9 inside it), then tier E.

## Later Milestones

The tasks are a first cut; each milestone is planned in a round of its own.

| Milestone | Tasks | Content |
|---|---|---|
| P1 | PAP3 (`done`), PAP2 (`brief`), BASE1, BASE2 | PAP3 chose the ISPASS 2027 paper's experiments and the order of the work (PAPER §6, Next Up). PAP2: related work after the reading, DSAGEN and OverGen first (PAPER §8.4). BASE1 and BASE2 (E2) are not run as tasks: a sentence or two in PAPER §3 from the times the runs log anyway |
| M13 | B0 to VIEW3, TIERA1 to TIERA4, SNB1 (`done`, below); track A: E4S1; track D: E2E1–E2E5; track E: GEMM1, CONV1, SMAX1; after the paper: L2V1, XBAR1, DACE2 | Its tasks, below (M13) |
| M7 | KER0 (`done`), FE1b, FE1c, PACK0 (`done`), PACK1, FE1d, FE1e, FE2, FE3 | The tiers of PAPER §6.1 after tier A (D113), which M13 does. KER0 staged every target kernel in `kernels/`, not linked to the flow (`kernels/README.md`, `pixi run kernels`). FE1b is tier B; FE1c tier C; PACK0 packed int32 and int8 into 64-bit words with NumPy's arithmetic (D142–D144); PACK1 keeps tier P: requantization and the int8 kernels PACK1a (M13) leaves out; FE1d tier D; FE1e tier E. FE3 is C2's coverage table |
| M15 | LOW3b | A tile transform and a DMA per tile, an L2 slice per tile, reductions over tiles (open item 44) |
| M9 | J1 | Stencil BRM with reuse and double buffering (see open item 76) |
| M11 | LAY1–LAY3 | conv2d tiled on a MAC-array BRM; softmax and attention with several BRMs; HDC bind, bundle and similarity |
| M12 | BLK2–BLK4 | A ResNet basic block, a Transformer encoder block, an NVSA pipeline; JEPA if it adds a case |
| P2 | PAP4 | The paper, every number from a checked-in command; the tests checking them follow after the submission |
| M6 | F1–F3 | Package layout and CI; versioned schemas for every contract (closes open item 1); registries and namespaced attrs |
| M8 | DSE1–DSE5 | Search over recipes; replacement across the BRM library; parameter choices; memory-plan policies (D86); a sweep runner |
| M10 | COS1, COS2 | One accelerator's RTL in place of its model, and the mismatch of its latency and II per BRM (D52) |

## M13

Done, each in git history:

| Task | What it gave | D-numbers |
|---|---|---|
| B0 | The block library's flow pieces: cluster headers per design point, MatMul and Transpose, maps over several parameters | — |
| B1 | `accelerator.json` as the one description (C§10), per-group CSRs and pins | D145–D148 |
| B1x | dot 2–6 and matvec 1–6 as one accelerator each, linked units under one control unit | D112, D147, D149, D150 |
| CLN2 | The clean-up after B1x; the local RTL check (`forge-set`) | — |
| VIEW2 | The SNAX-DFG editor (`edit-dfg`) and the ideal estimate | D55, D72, D73, D155 |
| SPAN1 | A unit reads at every span; `design.serial_one_lane` | — |
| SYN1 | forge's 48 points on Nangate 45 and 15 nm beside hls-exercises (`results/forge_vs_hls.md`) | — |
| CTRL1 | The csr as the interface; nested group counting | D152, D153 |
| CHAR1 | Each block emitted alone (`Emit --block`, `gen-block`) and characterized; the cost model | D154 |
| CHAR1b | The cost model in snax-forge (`snax_forge/char/<tech>.json`), in the estimate and the views (C§13, C§14) | — |
| DRY1 | `examples/dryrun/1_vecmul.md` | — |
| DRY1-2 | `examples/dryrun/2_dot_1.md` | — |
| SLOT1 | A design's accelerators as streamer sets of one snax_cluster entry, run in series | D123, D157, D158 |
| DRY1-3 | `examples/dryrun/3_dot_2_6.md`, dot 2–6 against SYN2 | D98 |
| B2 | relu, axpy, rowsum 2: one `simd` BRM over `SimdLanes`, CSR scalars, the in-place write, `padded_rows`, `fuse_seed` | D68, D82, D86, D102, D149, D150, D161–D163 |
| RAM1 | SRAM area and energy per access from CACTI 7 at 45 nm, a lookup table and macros | — |
| STRM1 | The streamer's reader and the TCDM interconnect priced over their parameters | — |
| REUSE1 | A recipe as the unit of reuse: `lift`, `apply_recipe`, `name_block` | D164–D166 |
| CTRL2 | The settings in the csr, read live by the control unit | D168 |
| PORT1 | Shared movers behind a data-side mux (`share_ports`); `snax-forge-check`'s four verdicts | D85, D123, D169 |
| HWCOST | A design's cost in six parts from snax-forge-experiments' tables (`import-costs`) | D167 |
| CSYN1 | The HLS comparison (`results/compare/`); a design to a synthesized cluster (`pixi run cluster rtl\|syn\|gls`) | D123 |
| CORE1 | One Snitch core drives the DMA and the accelerator; run tests; the quiet build | D131, D135, D170, D171 |
| CLN3 | Housekeeping; TOOL.md as the command reference | — |
| PWR1 | The synthesized cluster's dynamic energy per component and section | D135 |
| PWR2 | dot_v3 at W = 2 to 32 through the cluster flow beside HWCOST | — |
| CG1 | Clock gating in the cluster's synthesis | — |
| CG2 | HWCOST's block tables from gated blocks | — |
| CG3 | The gated cluster over W; clock-gated synthesis the only basis | — |
| CG4 | HWCOST on the clock-gated tables | D154, D172 |
| PACK1a | int8, int16 and int32 presets; a narrow output packed by a `FifoPacker` | D113, D142, D143, D173–D175 |
| CG6 | The HLS points synthesized clock-gated | — |
| CG5 | forge's accelerators and `xbar_mix` gated; `char.json` the gated block table | — |
| CHAR2 | The char blocks at every width pair; the lookup at a block's width pair | D176 |
| GE1 | The dynamic energy (`--energy`); the crossbar priced by input kind | D177, D178 |
| VIEW3 | The DFG page as a flat graph laid out by ELK | D185 |
| TIERA1 | mvt's forms at 64 × 64 (`examples/dryrun/4_mvt.md`): schedules, the slicer, the DMA's transposed copy, the broadcast and seeded `Mac`, recipes named by version | D163–D165, D179, D180, D182–D184, D186–D188 |
| TIERA2 | bicg's forms and the one pass over A for bicg and mvt (`examples/dryrun/5_bicg.md`): the fork, the bank, the hold, carried and seeded seeds | D154, D172, D177, D189–D194 |
| CLN4 | A lean base before atax: snax-gvsoc's `forge/`, the RTL fixtures and the recorded runs one design per integration feature at their smallest sizes, `forge-set` quick and full by feature; composite tests per design, a refusal table per package, the rest cut to the coverage bar, with each composite's estimate and profile and every recipe's estimate totals checked against snapshots; dead code out; the documents cut to what holds; the markings guarded | D195 |
| TIERA3 | atax's forms and one group reading A once (`examples/dryrun/6_atax.md`): the dependence ordered by LOWER, the DMA's copy at int8, t held over a link, a fork's buffered branch | D176, D196, D197 |
| TIERA4 | gesummv's forms (`examples/dryrun/7_gesummv.md`): `factor_out` moves each scale past its sum, the axpby with both scalars from CSRs, x read once by two chains; a one-stream op at an opType wider than its input; a shared mover priced per user in the run; tier A done | D198 |
| E4S1 | §C's data: `pixi run paper` over `paper/forms.json` (tier A's forms) and `paper/limits.json` (on mvt: layout with `mvt_v4`, and two engines with `mvt_v5_3`, `mvt_v5` at int64 in place of `bicg_v2`, over W and the banks) into `paper/data/`, run on SNAX-GVSoC with full-range inputs, the heaviest `limits` points on vsim; SNAX-GVSoC's crossbar to 256 inputs, `l1.max_xbar_inputs` raised by `--set` past SNAX's 128; the figures in danknight-development; bicg's DMA-copy form (`bicg_v1_2`, as atax's `atax_v1_2`) in `forms.json`, so mvt, bicg and atax each show one | D199, D85, D182 |
| SNB1 | The Snitch-only baseline (E11): tier done, untiered and tier A as hand-written C on `rv32ima` Snitch clusters of 1, 5 and 9 cores (snax_cluster's `snitch-forge/`), synthesized gated with the macros, cycles on the RTL and energy at gate level for dot, matvec, mvt and atax (snax-forge-experiments' `snb`); track D's programs come with track D | — |


CLN4's sizes, before and after:

| What | Before | After |
|---|---:|---:|
| snax-gvsoc `forge/`, lines (folders) | 38 464 (48) | 6 942 (11) |
| recorded runs `tests/run/fixtures/`, lines (runs) | 14 635 (7) | 6 340 (4) |
| RTL fixtures, lines (designs) | 1 245 (35) | 571 (13) |
| `tests/**/*.py`, lines | 31 356 | 20 675 |
| `snax_forge/**/*.py`, lines | 37 326 | 37 205 |
| docs: STATUS, CONTRACTS, DECISIONS, TOOL, ARCHITECTURE, PAPER, characters | 121 043, 139 144, 55 476, 32 110, 17 787, 29 605 | 36 151, 92 567, 39 848, 24 517, 13 490, 29 256 |
| `examples/dryrun/`, characters | 118 125 | 84 994 |

To do, in four tracks, each task in its own thread, branch and PR (the ROAD1 plan, 16 Nov 2026). Each task runs in a clone set of its own, so tasks in parallel never share `out/`, a GVSoC build or snax_cluster's imported bundles:

- **Track A, tier A and E4** (snax-forge, snax-gvsoc where a task changes the model): done (TIERA1–4, E4S1). **JOIN1** (D215, plan `claude/join1-plan-2026-11-29.md`, branch `ry/join1`), wip: a unit fed by two links, gesummv's two row sums linked into one axpby at one lane (`gesummv_v4`, one group, 513 busy cycles in the estimate against `gesummv_v3_1`'s 578 at `W_add` = 1). The rule in snax-gvsoc and snax-forge, the recipe and its fixture are in, and the DFG viewer draws the join as one group (the axpby's map on the row loop, its reads as links, no slicers). The Chisel `GroupRule` takes the join with SnaxGroupRule's reasons (a fork of links, two links into one input), every existing design's SV unchanged byte for byte; `GroupCasesSpec` runs the 78 group cases, the seven `join_*` cycle for cycle, `GroupJoinSpec` drives random joins against `GroupModel`, and `ShellJoinSpec` takes gesummv's group with a plain add through the shell (the fixture-driven specs have no model of the axpby's CSR scalars, so gesummv_v4 stays out of the RTL fixtures, as axpy_v1). snax-gvsoc's `make regress` passes with gesummv_v4's counters and traces; the flow at N = 64, W = 8 runs 878 cycles with 0 errors, its group's counter 517 against the estimate's 513; the join1 set on vsim gives every `forge data` exact, 5 PERFECT and 1 NEAR ("The local RTL check"). A join behind a fork never ends when one branch into it holds no beat and another from the same fork does: LOWER refuses it, saying to give the first link a depth of 1 (D215). E7's point over wires (513 cycles on the ports, gesummv's pick on cycles) cost 1.09 × XLS's control + datapath energy: the axpby switched on every partial sum of the sums' accumulators. `gesummv_v4`'s links are now buffers of depth 1 (`D`, 0 for wires), and the estimate prices a unit behind a wire from a fold per partial sum (D216; `dot_v4`, `dot_v5`, `matvec_v4`, `matvec_v5` move 3 to 8 %, in no paper set). E7's point at `D` = 1 (514 cycles on the ports, 0 errors, PERFECT on vsim) is gesummv's pick: on control + datapath 1.17 × XLS's area, 0.83 × its energy, 1.004 × its cycles, against `gesummv_v3_1`'s 3.57 ×, 0.81 ×, 1.023 × (snax-forge-experiments `results/compare/e7/`). §B's text and §C's forms are next.
- **Track B, costs** (snax-forge-experiments, snax-forge's `char`; Nangate 45 nm only): E4's energy axis reads `--energy` or the static estimate. COST2 done (D200, D201). CSYN2 done (D202; snax-forge-experiments X104–X110): tier A's 17 points at gate level, clock-gated on the lstp macros. Cycles within 3.6 % and area within 2 % of the netlist; with the design's leakage every level picks the same design per kernel (COST2's pipelined forms in mvt and bicg); dynamic energy follows the trends but is 0.57–0.82 of the netlist's over the program window, the gap the idle floor, the unpriced L2 ↔ L1 transfers (open item 179) and the refused-request price (open item 137); figures in snax-forge-experiments' `results/initial_findings/`. **COST3** (plan `claude/cost3-plan-2026-11-27.md`; D204, D205, D210, snax-forge-experiments X111–X115, X121, X122): a refused request at a fraction of a grant, measured on the streamer and interconnect blocks alone (each reader's `r_refused`, 0.07–0.26 of a lane's grant; the interconnect 0.0018 of an access), the streamers', crossbar's and DMA's idle floor, the DMA's L2 ↔ L1 transfers and the copy's engine on the DMA alone, the floor and transfers fitted on all 32 cluster netlists (12 kernels) with each kernel left out in turn as the check, the netlist's banks counted from the SAIFs; SNAX-GVSoC's program-window dynamic energy is 0.91–1.08 of the netlist's on tier A (0.54–1.07 before) and 0.90–1.10 on the other kernels, the six pairs within 2.1 points and every tier A kernel's top-1 the netlist's. COST3 done: `paper/`'s forms, limits and e2e rows and the energy runs under snax-forge-experiments' `ge/` are priced with it. On `e2e.csv` the floor now separates the MLP mappings, which were within 1 % before: at W = 8 the shared one is 2–3 % below per-layer and chained, at W = 1 by 10–14 %. `paper/`'s dynamic columns cover the program's windows (`EnergyRun.program`).
- **Track C, the Snitch-only baseline** (snax_cluster, snax-forge-experiments; E11): SNB1 done; its track D programs (its R12) come with track D.
- **Track D, end to end** (snax-forge; after track A, best effort, cut from the bottom; each case sized to fit L1, shortcuts allowed for what is not built):
  1. **E2E1**: an MLP at batch 1 (matvec, bias add, relu, matvec) and E2E4's image pipeline, with the blocks they need (plan `claude/e2e1-plan-2026-11-27.md`; branches `ry/e2e1-blk` for the blocks, `ry/e2e1-mlp` for the MLP, `ry/e2e1-img` for the image pipeline). The importer keeps a narrowing `astype` of a computed value as its own nest and a SIMD body may write a narrower output its values fit (D203); `simd`'s options requant, axpbypcz and threshold bind on the imported bodies, which `fuse_map` fuses as a tree, and are built: `SimdLanes`' three options in Chisel (a port `c` at three streams, `d`, `lo`, `hi`, `k3`) and SNAX-GVSoC, checked against NumPy's vectors, the unit cases and a three-input shell case. The halo link (D206) is built as a block, `HaloLink` in Chisel and SNAX-GVSoC, with its catalogue entry and vectors; placing it in a design is C2's. A5 measured the five SimdLanes forms the workloads use (requant at d 1024 and 512, gray's and the blurs' axpbypcz, threshold) in snax-forge-experiments (its X116, X117) and imported them into `char/nangate45.json`; the lookup prices a `HaloLink` by its flops alone (`wires`). The int8 packer at 2 and 4 lanes in is measured too, so every narrow output is priced (at W ≥ 8 the lanes fill a word and need no packer). Phase A is done. The MLP's kernels are written: `mlp_int` (every layer in the row form's layout) and `mlp_int_col3` (layer 3 in the column form's, D208), the shift 10 for both layers at both sizes, the biases over ±2¹⁵ on full-range data too (D209); both equal a loop over Python ints at 64-64-64-32 and 256-256-128-16 and import with the activations int8. The three sets are recipes in `recipes/dl/` at 64-64-64-32, W = 8: `mlp_int_v1` (one seeded `dot_v2` group and one requant, each shared over the layers), `mlp_int_v2` (a group per layer, each requant linked behind its fold at one lane) and `mlp_int_col3_v1` (layer 3 the seeded column form's bank, a2 linked into its held input); `fuse_seed` now also takes a bias add into a new container (D163). They replay, design, lower and generate, and the three sets run on SNAX-GVSoC with 0 errors (on full-range data too). The estimate at 256-256-128-16 (16 classes, so layer 3's bank rows are whole words) over W = 1–32 is `paper/e2e.json`: the three sets take the same cycles within 3 % at each W and M1 has the smallest design. The six picks (each set at W = 8 and 32) run on SNAX-GVSoC with 0 errors, every counter within 10 % of the estimate, and on vsim with every `forge data` exact, PERFECT or NEAR ("The local RTL check"); the MLP as a plain C program (snax_cluster's `snitch-forge/mlp_int`) runs on the Snitch-only clusters' RTL at 1, 5 and 9 cores with 0 errors (snax-forge-experiments' `snb rtl`); its gate level (G1) runs in one night with the image pipeline's, after the image's RTL check. The image pipeline's kernel is written: `gray_blur_threshold` (planar R, G, B of ROWS × COLS; T the interior, (ROWS − 2) × (COLS − 2); t a CSR scalar, drawn over 110–146 on full-range data so that T keeps both values) equals a loop over Python ints at 64 × 64 and 128 × 128 and imports with Y, X and V uint8. The halo link is placed by a recipe step, `halo_read` (D211): one stream of y, from a streamer or a link, cut into the row blur's three taps, the last H windows flushed by the link itself; the design checks, the task list, `accelerator.json` (`halos`), the estimate and the viewer take it. I1 is `recipes/image/gray_blur_threshold_v1` (four `simd` units through L1, each row padded to whole words), I2 `gray_blur_threshold_v2` (gray linked into the row blur's halo, the column blur into the threshold), and `blur_rows_v1` the row blur alone: at 64 × 64 they replay and design at W = 1–32 (I1 16134 cycles at W = 1 down to 505 at W = 32 in the estimate). The halo's fill and flush are the group rule's in the twin, SNAX-GVSoC and Chisel (the shared group and shell cases), and the row blur alone runs on SNAX-GVSoC at 64 × 64, W = 1, 8 and 32, with 0 errors and its counter equal to the estimate's, and PERFECT on vsim at W = 1 and 8 (C2b). I1 (W = 8 and 1) and I2 (W = 8) run on SNAX-GVSoC at 64 × 64, on full-range data too, with 0 errors, every group counter within 0.8 % of the estimate and the run's dynamic energy within 7 % of the static estimate's; I2 at 16 × 16, W = 8 is PERFECT on vsim, a halo's module is always `<tag>_<name>_halo`, and `blur_rows_v1_w1` and `gray_blur_threshold_v2` are forge/ fixtures (C2c). At 128 × 128 the estimate gives I1 65 030 cycles at W = 1 down to 2033 at W = 32 and I2 half that, 32 518 down to 1019, with less design at every W (`paper/e2e.json`, 12 image rows beside the MLP's 18, C3). The 12 run on SNAX-GVSoC with 0 errors and every group counter within 0.8 % of the estimate; each window is about 1220–1280 cycles over the estimate, the DMA's loads and store about 1045 of them, so its share grows from 1.6 % (I1, W = 1) to 47 % (I2, W = 32) and I2's lead over I1 falls from 1.96× to 1.48× (C4a). Ryan's picks: I1 and I2 at W = 8 and W = 32, and I3 (I1 at W = 1); Fig. 13 takes them (danknight-development's `workload_front.py`), beside `image_w_sweep.py`, the twelve over W, parked for the discussion. The five picks run on vsim with every `forge data` exact, I3 PERFECT and the others NEAR (open item 193), I2 at 16 × 16 joins the full set (20 bundles, 11 PERFECT and 9 NEAR, "The local RTL check"), and the pipeline as a plain C program (snax_cluster's `snitch-forge/gray_blur_threshold`) runs on the Snitch-only clusters' RTL at 1, 5 and 9 cores with 0 errors (snax-forge-experiments' `snb rtl`, C4b); Fig. 13 has both workloads beside the cores (danknight-development, C5). Next, Ryan's review of phase C, then G1's gate level for both workloads in one night.
  2. **E2E2**: a small conv2d.
  3. **E2E3** (plan `claude/e2e3-plan-2026-12-04.md`, branch `ry/e2e3`), wip: one transformer encoder layer (E5), not a decode head: four heads of attention over L tokens with I-BERT's integer softmax, then the FFN, at L 32, D 64, F 256 (check size L 8, D 32, F 64). Two sets on GEMM1's inner array: T1 every product's tail and every softmax step a task through L1, T2 the requant linked behind the array and the softmax as two linked groups per head; GeMMX runs the layer's matmul shapes. The kernel `encoder_int` is written: it equals a loop over Python ints at both sizes and imports with q, kᵀ, v and the activations int8 and E int16, the graph equal to the reference on the kernel's and on full-range data. The grammar takes a right shift by a value (D220), and the importer reads sympy's powers and floors. The inner array takes E at int16 against V at int8 (the design checks pass). The softmax's blocks bind and run in the reference: `accumulate` folds with max as well as add, its op set from the tasklet; `simd` has `iexp`, `qmul` and `rqadd`, and `recip` on its own implementation, `chisel_pipelined`, 4 stages until its synthesis (D221); `simd` may read an input more than once (iexp's p · p). The catalogue (`hw/chisel/blocks.json`) does not list max or the four ops yet, so `gen-rtl` refuses them. Next, the blocks in Chisel and SNAX-GVSoC, and `requant`'s d and lo by CSR.
  4. **E2E4**: an image pipeline (grayscale, blur, threshold; E12).
  5. **E2E5**: a ResNet basic-block slice (conv, requantize, relu, skip add; E6).
- **Track E, three more kernels** (snax-forge, snax-gvsoc; agreed 1 Dec 2026, `claude/next-kernels-2026-12-01.md`; each in its own thread, in this order), so §C's exploration also runs on what readers expect:
  1. **GEMM1** (plan `claude/gemm1-plan-2026-12-01.md`, branch `ry/gemm1`), wip: gemm as written and `matmul` as its block, on a 2-D array composed from tier A's blocks, the array chosen by which loops run in space (D217: the innermost spatial loop the lanes, each spatial loop outside it a level of copies). In the sandbox, the reference, the streamers and the estimate: `matmul_v3` (the outer array) and `matmul_v4` (the inner array, 8 × 8 dots of 8) at 16 × 24 × 32 take 194 and 25 cycles against the column form's 1 538 (`examples/dryrun/8_gemm.md`); The design checks refuse a beat whose contiguous run is part of a word (B's tile at N_u < 8 in int8), LOWER derives the streamers' copy × lane spatial strides, and `accelerator.json` gives each copied unit its copy levels and each port its beat map (CONTRACTS, "Accelerator RTL spec"); `--set memory.passes.layout=tiled` stores the array's operands in 8 × 8 tiles, GeMMX's layout (D218), each beat 8 consecutive words. SNAX-GVSoC and the Chisel take copies: a datapath per copy under the group's one control unit (`SnaxCopies`; the Chisel's `Copies` module `<tag>_<unit>` of `<tag>_<unit>_copy`s), routed by the beat maps as wires, a buffer per copy, a slicer or packer per channel. snax-gvsoc's regress passes with `forge/`'s `matmul_v4`, `matmul_v4_tiled` and `matmul_v3` (16³, R = 2), and the Chisel's specs with the group cases' four copy cases, `CopiesRandomSpec` and the RTL fixtures `matmul_v4` and `matmul_v3`; the flow at 16 × 24 × 32 counts 32 busy cycles row-major and 31 tiled against the estimate's 25 (expected BUSY_COUNTER 28), data exact. `paper/gemm.json` ran on SNAX-GVSoC at 64³, all 14 points data exact (`paper/data/gemm.csv`): the inner array at 512 multiply-adds a cycle, tiled, takes 1251 cycles and 376.9 nJ against the column form's 33 346 and 1132.9 nJ, and against 1747 cycles and 386.6 nJ row-major (its group 677 busy cycles against 1168; padded 673). Row-major beats meet the 2-way (A, B) and 8-way (C) bank conflicts the plan foresaw, padding leaves C 4-way; tiled meets none inside a beat, but A's and B's tiles still share a bank group in a quarter of the firings, which `--set memory.passes.layout=interleaved` removes (D219: A's tiles on the even groups, B's on the odd ones): its group runs 515 busy cycles (2 stall_in) against tiled's 677, but its two 2-D copies, a 64-byte burst a tile, take 649 cycles against tiled's 197, so its window is 1482 cycles and 380.6 nJ against tiled's 1251 and 376.9 nJ (open items 195, 196). The gemm1 set, with the interleaved inner array at 16 × 24 × 32, passed on vsim, every `forge data` exact (below).
  2. **CONV1**: conv as a gemm by implicit im2col on GEMM1's array, beside a specialized conv unit (the halo link, the rows above and below as aligned streams, the weights held), on one TinyML model's depthwise-separable layers.
  3. **SMAX1**: integer softmax alone as a composite (its forms: three passes, the max linked, a running max), a general `IDiv` and a monolithic softmax block as a contrast, on the blocks E2E3 builds (max fold, `iexp`, `recip`, `qmul`); E2E3 reopened E5.
- **After the paper**:
  - **L2V1**: each container the DMA moves drawn in the DFG views as its L2 copy with a DMA edge into L1, and a DMA row in the estimate from the memory plan, $\sum_c (\lceil B_c / 64 \rceil + t_0)$ for a 512-bit DMA and a fixed cost $t_0$ per transfer read from a SNAX-GVSoC run, added to the total (amends D155), checked against the run's DMA tasks. The graph-level copy node stays open item 99.
  - **XBAR1**: an interconnect marker per running accelerator, $u = \sum_s \mathrm{ch}_s / n_{\mathrm{banks}}$ over its streamers' channels, green at $u \le 0.5$, orange up to 1, red above, the thresholds platform fields (D85), a design note (C§6) in the estimate, `design.md` and the editor (vecmul: W = 4 green, 8 orange, 16 red).
  - **DACE2** (open item 130): a `dace_tuned` case in hls-exercises beside `dace`, tuned only with DaCe's own transforms and library expansions, then through Vitis, synthesis and power as the other HLS cases (E7).

## The local RTL check

The local RTL check (D123) runs one program on SNAX-GVSoC and, through snax_cluster's `snax-forge-check`, on vsim, and gives each bundle a verdict: PERFECT, NEAR (a counter's gap beyond its fill up to 10 % of its count), WARNING (up to 15 %) or FAIL. Cycles are the window, then the `forge counter`s in brackets. The full set (D195) at E2E1 C4b (2026-12-01; snax-forge `ry/e2e1-img` at `e2c68396` with the round's changes, SNAX-GVSoC `2a0db5ea`, snax_cluster `ry/e2e1-img` at main's `ed89492c`, the RTL built in image `c5db84ad7bce`), 20 bundles, every `forge data` exact, 11 PERFECT and 9 NEAR; the 17 of TIERA4's close (C1, 2026-11-25) give its windows and counters on both, to the cycle, gesummv_v4 those of JOIN1 R4b, mlp_int_col3_v1 those of E2E1 B4 and gray_blur_threshold_v2 those of E2E1 C2c:

| Bundle | SNAX-GVSoC cycles | vsim cycles | Verdict |
|---|---:|---:|---|
| vecadd_v1_1 at W = 1 (sliced) | 247 (68) | 273 (68) | PERFECT |
| axpy_v1 | 216 (19) | 247 (19) | PERFECT |
| dot_v4 | 422 (133) | 445 (133) | PERFECT |
| mvt_v1_2_2 at W = 8 | 4614 (517, 11, 3240, 8) | 4707 (517, 11, 3249, 11) | NEAR 0.2 % (open item 128) |
| bicg_v4_1 | 1408 (1030) | 1407 (1030) | PERFECT |
| vecadd_v1 | 209 (19) | 232 (16) | NEAR, 0.0 % beyond the fill |
| rowsum_v2 padded_rows | 363 (131) | 376 (131) | PERFECT |
| matvec_acc_v2 | 5924 (1027, 4099) | 5944 (1027, 4099) | PERFECT |
| mvt_v4_1_1 sequential | 12509 (514, 517) | 12593 (518, 517) | NEAR 0.2 % (open item 138) |
| mvt_v5 sequential | 1578 (518, 516) | 1646 (518, 516) | PERFECT |
| mvt_v6 | 899 (519) | 922 (515) | NEAR 0.2 % (open item 65) |
| atax_v4 | 796 (526) | 825 (523) | NEAR, 0.0 % beyond the fill (open item 169) |
| gesummv_v1_1 (a one-stream op wider than its input, k from its CSR) | 2454 (528, 534, 528, 517, 11) | 2516 (522, 534, 528, 517, 11) | NEAR 0.8 % (open item 175) |
| gesummv_v2_1 (an axpby, k1 and k2 from their CSRs) | 1372 (533, 517, 11) | 1432 (533, 514, 11) | NEAR, 0.0 % beyond the fill |
| gesummv_v4 (a join: two links into one unit, each a buffer of depth 1) | 878 (518) | 896 (518) | PERFECT |
| mlp_int_col3_v1 (a requant, a seed into a new container, a linked one-lane requant, a held link into a seeded bank) | 1414 (543, 524) | 1445 (543, 520) | NEAR 0.2 % (open item 183) |
| gray_blur_threshold_v2 at 16 × 16, W = 8 (the halo on a link, a second linked group, axpbypcz and the threshold's CSR) | 407 (38, 31) | 415 (38, 31) | PERFECT |
| vsum_v1_1 at i8, W = 8 (packed d_out 2) | 158 (11) | 180 (11) | PERFECT |
| dot_v3 at i16, W = 4 (packed d_out 2) | 323 (132) | 354 (132) | PERFECT |
| dot_v3 at i32, W = 2 | 486 (260) | 509 (260) | PERFECT |

GEMM1's set `gemm1` (D195), the quick set and the arrays at 16 × 24 × 32, at GEMM1 R5 (2026-12-01; snax-forge `ry/gemm1` at `7fc84e7a`, SNAX-GVSoC `551c9059`, snax_cluster main at `7db0f88d`, the RTL built in image `c5db84ad7bce`), 9 bundles, every `forge data` exact, 6 PERFECT and 3 NEAR; the quick set's five give TIERA4's windows and counters above on both, to the cycle. The arrays are the first 2-D spatial streamers on the RTL: their CSR writes on vsim (core 0's trace) are LOWER's bounds and strides.

| Bundle | SNAX-GVSoC cycles | vsim cycles | Verdict |
|---|---:|---:|---|
| vecadd_v1_1 at W = 1 (sliced) | 247 (68) | 273 (68) | PERFECT |
| axpy_v1 | 216 (19) | 247 (19) | PERFECT |
| dot_v4 | 422 (133) | 445 (133) | PERFECT |
| mvt_v1_2_2 at W = 8 | 4614 (517, 11, 3240, 8) | 4707 (517, 11, 3249, 11) | NEAR 0.2 % (open item 128) |
| bicg_v4_1 | 1408 (1030) | 1407 (1030) | PERFECT |
| matmul_v4 (the inner array, 8 × 8 dots of 8) | 271 (32) | 279 (32) | PERFECT |
| matmul_v4 tiled | 271 (31) | 279 (31) | PERFECT |
| matmul_v3 (the outer array, a bank `Mac` at 8 copies, A sliced per channel) | 455 (194) | 476 (196) | NEAR, 0.0 % beyond the fill (open item 65) |
| gemm_v3 (the inner array, then one axpby) | 417 (32, 51) | 428 (32, 48) | NEAR, 0.0 % beyond the fill (open item 65) |
| matmul_v4 interleaved (D219, A and B copied in by 2-D copies, GEMM1 R5b) | 299 (25) | 337 (27) | NEAR, 0.0 % beyond the fill (open item 65) |

JOIN1's set (D195), the quick set and gesummv_v4 with its links at depth 1, at JOIN1 R4b (2026-11-30; snax-forge `ry/join1` at `36e30d2b`, SNAX-GVSoC `62ffae6a`, snax_cluster main at `ed89492c`, the RTL built in image `c5db84ad7bce`), 6 bundles, every `forge data` exact, 5 PERFECT and 1 NEAR; the quick set's five give TIERA4's windows and counters above on both, to the cycle, and gesummv_v4 R3's windows over wires (878, 896) with its counter one cycle more on both (517 at R3):

| Bundle | SNAX-GVSoC cycles | vsim cycles | Verdict |
|---|---:|---:|---|
| vecadd_v1_1 at W = 1 (sliced) | 247 (68) | 273 (68) | PERFECT |
| axpy_v1 | 216 (19) | 247 (19) | PERFECT |
| dot_v4 | 422 (133) | 445 (133) | PERFECT |
| mvt_v1_2_2 at W = 8 | 4614 (517, 11, 3240, 8) | 4707 (517, 11, 3249, 11) | NEAR 0.2 % (open item 128) |
| bicg_v4_1 | 1408 (1030) | 1407 (1030) | PERFECT |
| gesummv_v4 (a join: two links into one unit, each a buffer of depth 1) | 878 (518) | 896 (518) | PERFECT |

E2E1's set (D195) and the quick set at E2E1 B4 (2026-11-29; snax-forge `ry/e2e1-mlp` at `6b65231e` with the set added, SNAX-GVSoC `9d60efad`, snax_cluster `ry/e2e1-mlp` at main's `baf87858`, the RTL built in image `c5db84ad7bce`), 12 bundles, every `forge data` exact. The e2e1 set is `mlp_int_col3_v1` at its defaults and the six picks of `paper/e2e.json` at 256-256-128-16 on full-range data, 1 PERFECT and 6 NEAR; the quick set's five, 4 PERFECT and 1 NEAR, give TIERA4's windows and counters above on both, to the cycle:

| Bundle | SNAX-GVSoC cycles | vsim cycles | Verdict |
|---|---:|---:|---|
| mlp_int_col3_v1 (a requant, a seed into a new container, a linked one-lane requant, a held link into a seeded bank) | 1414 (543, 524) | 1445 (543, 520) | NEAR 0.2 % (open item 183) |
| M1 shared (`mlp_int_v1`), W = 8 | 14543 (8198, 34, 4101, 17, 261) | 14597 (8198, 34, 4101, 17, 261) | PERFECT |
| M1 shared, W = 32 | 5125 (2054, 10, 1026, 5, 69) | 5173 (2054, 10, 1029, 5, 69) | NEAR, 0.0 % beyond the fill |
| M2 per layer (`mlp_int_v2`), W = 8 | 13963 (8317, 4109, 261) | 14046 (8315, 4109, 261) | NEAR, 0.0 % beyond the fill |
| M2 per layer, W = 32 | 4504 (2123, 1034, 69) | 4598 (2128, 1035, 69) | NEAR 0.1 % (open item 183) |
| M3 chained (`mlp_int_col3_v1`), W = 8, W3 = 8, R3 = 2 | 13677 (8322, 4105) | 13740 (8323, 4105) | NEAR, 0.0 % beyond the fill |
| M3 chained, W = 32, W3 = 8, R3 = 2 | 4428 (2126, 1033) | 4490 (2134, 1033) | NEAR 0.2 % (open item 183) |

The row blur's halo and the quick set at E2E1 C2b (2026-11-30; snax-forge `ry/e2e1-img` at `4dfe50af` with the round's changes, SNAX-GVSoC `e4e00b66`, snax_cluster main at `ed89492c`, the RTL built in image `c5db84ad7bce`), 7 bundles, every `forge data` exact, 6 PERFECT and 1 NEAR; the quick set's five give TIERA4's windows and counters above on both, to the cycle:

| Bundle | SNAX-GVSoC cycles | vsim cycles | Verdict |
|---|---:|---:|---|
| blur_rows_v1 at 64 × 64, W = 8 (a halo on its reader, H = 1) | 790 (515) | 821 (515) | PERFECT |
| blur_rows_v1 at 64 × 64, W = 1 (a halo behind a slicer, H = 2) | 4375 (4101) | 4421 (4101) | PERFECT |

I2 at E2E1 C2c (2026-11-30; snax-forge `ry/e2e1-img` at `dfaa85ec` with the round's changes, SNAX-GVSoC `2a0db5ea`, snax_cluster main at `ed89492c`, the RTL built in image `c5db84ad7bce`), 1 bundle, its `forge data` exact, PERFECT; the round changed the emitted RTL only in a halo's module name, so the quick set was not run again:

| Bundle | SNAX-GVSoC cycles | vsim cycles | Verdict |
|---|---:|---:|---|
| gray_blur_threshold_v2 at 16 × 16, W = 8 (a halo fed by a link, a second linked group) | 407 (38, 31) | 415 (38, 31) | PERFECT |

The image pipeline's picks in E2E1's set (D195) at E2E1 C4b (2026-11-30; as the full set above), at 128 × 128 on full-range data, 1 PERFECT and 4 NEAR, every `forge data` exact (0 errors in 15 876 words); the set's I2 at 16 × 16 gives C2c's numbers above, to the cycle, and its MLP bundles passed at B4. The SNAX-GVSoC windows are C4a's (`paper/data/e2e.csv`), to the cycle; the counters are gray, row blur, column blur and threshold for I1, the two linked groups for I2:

| Bundle | SNAX-GVSoC cycles | vsim cycles | Verdict |
|---|---:|---:|---|
| I3, I1 per stage (`gray_blur_threshold_v1`) at W = 1 | 66276 (16389, 16389, 16132, 16131) | 66353 (16389, 16389, 16132, 16131) | PERFECT |
| I1 at W = 8 | 9395 (2052, 2051, 2016, 2018) | 9466 (2052, 2051, 2019, 2018) | NEAR, 0.0 % beyond the fill |
| I1 at W = 32 | 3309 (516, 515, 504, 506) | 3390 (512, 515, 507, 506) | NEAR 0.2 % (open item 193) |
| I2 chained (`gray_blur_threshold_v2`) at W = 8 | 5285 (2050, 2020) | 5340 (2054, 2020) | NEAR, 0.0 % beyond the fill (open item 193) |
| I2 at W = 32 | 2238 (514, 508) | 2283 (518, 508) | NEAR 0.2 % (open item 193) |

The full set's earlier designs no longer in it (D195), as TIERA2 C2 last measured them (all 26 of that set `forge data` exact, 17 PERFECT and 9 NEAR):

| Bundle | SNAX-GVSoC cycles | vsim cycles | Verdict |
|---|---:|---:|---|
| vecadd_v1_1 | 216 (19) | 247 (19) | PERFECT |
| vsum_v1_1_2 | 156 (11) | 192 (11) | PERFECT |
| dot_v1 | 251 (19, 19) | 266 (16, 19) | NEAR, 0.0 % beyond the fill |
| dot_v1_1 | 303 (19, 19) | 300 (19, 17) | NEAR, 0.0 % beyond the fill |
| matvec_v3 at i8, W = 8 (packed) | 1325 (1028) | 1345 (1028) | PERFECT |
| vsum_v1 | 222 (67) | 263 (65) | NEAR, 0.0 % beyond the fill |
| rowsum_v3 | 223 (67) | 234 (67) | PERFECT |
| vecmul_v1_1_1 | 209 (19) | 232 (16) | NEAR, 0.0 % beyond the fill |
| dot_v2 | 422 (133) | 445 (133) | PERFECT |
| dot_v3 | 419 (132) | 439 (132) | PERFECT |
| dot_v5 | 425 (136) | 445 (136) | PERFECT |
| dot_v6 | 425 (137) | 445 (137) | PERFECT |
| dot_v7 | 300 (16, 67) | 321 (19, 65) | NEAR, 0.0 % beyond the fill |
| matvec_v1 | 2822 (1027, 1027) | 2866 (1024, 1027) | NEAR, 0.0 % beyond the fill |
| matvec_v5 | 3353 (2101) | 3397 (2101) | PERFECT |
| matvec_v6 | 3308 (2057) | 3349 (2057) | PERFECT |
| matvec_acc_v1 | 2835 (1024, 1027) | 2880 (1027, 1027) | NEAR, 0.0 % beyond the fill |
| relu_v1 | 163 (18) | 191 (18) | PERFECT |
| rowsum_v2 | 357 (129) | 387 (134) | NEAR 2.3 % (open item 129) |

## Next Up

The ISPASS 2027 plan (PAP3, PAPER §6), as ROAD1 set it on 16 Nov: tier A and SNB1 are done, E4S1 now, track D after it. Then, as each lands:

| Step | Waits for | Gives |
|---|---|---|
| E4: the composition sweeps (E4S1) | tier A, GE1's energy and CHAR2's tables (all done) | C3 |
| E7: forge's best engine per kernel against Vitis opt, Bambu and XLS at int8, W = 8: the basic blocks, dot, tier A (HCMP1, snax-forge-experiments X118; matvec's column form is refused at int8 by `connect.pack`, its lanes down A's columns) | tier A's forms on `dot_v3` rows, as dot's pick (`mvt_v6_1`, `bicg_v4_2`, `atax_v3_1`, `atax_v4_1`, `gesummv_v3_1`, its axpby at `W_add` lanes), measured beside the `dot_v2` forms; the narrow multiplier (D207) on; `gesummv_v4` (the join, D215, its links at depth 1) gesummv's pick | the engines against HLS (§B) |
| E1: mvt, bicg, atax and gesummv on vsim, from tier A's rounds (the dry runs 4 to 7) | tier A (done) | C4, C5 |
| E11: the Snitch-only clusters against forge's (SNB1) | SNB1, CSYN1 and PWR1 (done) | cluster PPA, the Snitch baseline |
| E5, E6 and E12: the end-to-end cases (E2E1–E2E5) | track A | where the cycles go per case |
| gemm, conv and softmax in §C (GEMM1, CONV1, SMAX1) | track A (done) | level 3+ forms beside tier A; softmax for E5 |

Dates: 20 Nov, track A's target (fine if it slips); 27 Nov, the softmax gate (missed, so E2E3, E5, moved to future work; SMAX1 reopens it); 4 Dec, the abstract's result sentence from E4; 11 Dec, the abstract and the data freeze (figure fixes only after it); 12–18 Dec, writing. PAPER §2 and §3 are written alongside.

## Open Items

Questions not decided yet. Numbers are never reused; a closed item is removed, and where it closed is in git history. Next free number: 198.

1. BRM dataflow notation: `affine` and `stream` (D70), frozen in M6.
2. What automated search reads and how a sweep is configured (DSE1, M8).
4. Stream as a proposer for DNN-shaped workloads, and bank conflicts from the memory passes (D86) in an estimate of our own, on top of the ideal one (D155). Parked.
18. The L1 address map is fixed and word-interleaved, so the design point states no banks; a registered map kind if snax_cluster's differs.
27. Generating a BRM from Chisel, SystemVerilog or HLS sources. Far future.
28. Implementations whose `source` is SystemVerilog or HLS: only `chisel` until one is needed.
33. An MLIR importer that writes `.snaxdfg` directly.
34. A hand-edited `.snaxdfg` runs through the flow (D108) but cannot be replayed or swept, and the design checks' fixes speak of the recipe.
36. Control flow in SNAX-DFG: a sequential `loop` kind and a `branch` kind, registered when a kernel needs them (M9).
37. The expression grammar has `+ - * //`, `>>` (D220), `max` and `min`, constant casts to the output's or the op's type and value casts (`int32(x)`, a kernel's `astype`, D143 · D175): branches need comparisons.
38. The DMA moves a container as contiguous whole beats (D105), and a `transpose` node's copy inside L1 one element a burst (D182); strided or 2-D transfers to and from L2 when a kernel needs them.
40. Switching runs in the viewer clears the selected cycle.
41. A report glossary, a "where the cycles went" ranking and the knobs' `--set` paths: on hold.
44. Reductions over tiles need partial sums and a final combine; until then no tile loop sits around a `reduce` memlet (LOW3b).
50. SNAX-GVSoC's speed on large runs, from the times the runs log (E2 is a sentence or two in PAPER §3); timing-only runs and extrapolation only if it is too slow for C1.
53. A link between two accelerators: amends D12 and D51 and the SNAX shell. Parked (D112).
54. Which kernels take PolyBench's SMALL in a 128 KiB L1 (M13 tier A); the NumPy tolerance for float sums waits for the float pass (D113).
65. Instruction fetch: snax_cluster's L0 prefetches the next line and taken branches' targets, GVSoC's I-cache does not, so SNAX-GVSoC misses more lines for fewer cycles each (tens of cycles in fixed-cost phases); a forge counter depends on the core's timing between the streamer's and the accelerator's start writes, so it is compared with care (D123). Modelled when a kernel's numbers need it. The streamers' head start before START is the same kind of gap: GEMM1's outer array (matmul_v3, 194 against 196 on vsim), gemm_v3's axpby (51 against 48) and the interleaved inner array (25 against 27) are NEAR within their fill.
66. Atomics to DRAM are one access on SNAX-GVSoC, a read-modify-write on the RTL testbench, so the exit's barrier is about 50 cycles shorter here. Outside the cluster.
67. The core's own timing beyond its loads (D125): `dmstati` polled every 5 cycles on the RTL against 2, a SNAX CSR poll 5 against 6, the DMA core's copies a cycle or more faster (snax-gvsoc NOTES.md, "The core and its timing"). Kept as is (D123).
68. Generation is spread out: snaxgen and Chisel in snax_cluster (the wrappers, `streamer_csr_addr_map.h`), clustergen and regtool outputs copied into snax-gvsoc's `sw/` (D126), `snax_hjson` and its timing constants, `snax_forge/gen` with the bundle and the runtime's cluster headers. One generator for the rest when a design needs it.
69. The SNAX crossbar's AXI input is wired but no program sends through it, on either side (snax-gvsoc NOTES.md, "The crossbar and the sparse interconnect").
70. On SNAX-GVSoC a store or AMO after a pending L1 load waits for the load's data; the RTL sends it. No measured loop has one.
71. An L1 load after a DRAM load reaches the crossbar up to 13 cycles early; the core's timing is right, and no streamer request meets it yet.
74. The iDMA through the sparse interconnect as ports, instead of the superbank mux: a snax_cluster design change, for exploration.
75. Sparse granularity above 1: the crossbar supports it, checked against an elaborated RTL module, but no target uses it.
76. Where reuse lives: each loop in the streamer, the accelerator's state or its lanes, every unit described to the level above by r, ports, throughput, latency, state and area. A research direction (PAPER §10); J1 may become jacobi1d in three placements, with jacobi2d.
78. The streamer as an input of its own (amends D84 and D134): the remaining knobs and per-streamer overrides out of the platform, a frozen streamer file as input.
82. SNAX-GVSoC dumps the output regions at exit, so the flow could compare them itself; until then the check is the program's own (D136).
86. A custom prefix (`--set accelerator_slot=<x>`) is untested past the generator's file names, and nothing checks that the entry's name starts with `snax_forge`; several entries on one core are open item 108.
88. snax_cluster tests `snax_acc_cfg[0]`'s truthiness for an accelerator and clustergen writes schema defaults into the config, so the schema's `snax_acc_cfg` items carry no defaults.
89. snax_cluster's testharness leaves the cluster's CSR port undriven, so a task-queue CSR (`0x5FE`, `0x5FF`) would hang; its own PR.
90. snax_cluster's generated SV is not reproducible (`ComplexQueue`'s unseeded queue names, the streamer header's timestamp); its own PR.
91. vsum's window over N (64 to 4096) has no per-element gap: SNAX-GVSoC and the RTL differ by at most 16 cycles (2.2%), their slopes' ratio 0.996, with `forge counter` equal. Kept as is (D123).
92. The per-group busy and done pins (`<group>_busy_o`, `<group>_done_o`, D146) into a hardware barrier in the cluster, like `snitch_hw_barrier`, so a core waits on the groups instead of polling their STATUS: a snax_cluster template change, then SNAX-GVSoC to match. Parked: snax_cluster leaves them unconnected (Verilator `PINMISSING`, Questa `vopt-2718`).
94. A masked last beat, the hardware alternative to padding a tail (D144): a lane-valid mask from a CSR, so a tail needs no pads in the data.
96. The measurements of a linked group: per-unit and per-link events (the converter reads a linked group at its boundary) and the run viewer's view of it (the cluster view's mover arrows find no unit, a mover's instance being a member and the answer's unit the group); bank and port statistics, the export CSV, the area × cycles metric.
97. dot 1's row form at 16 × 512 does not fit: tmp0 needs 132 KiB of the 128 KiB L1, so it runs at 8 × 512.
99. L2 in SNAX-DFG: containers get a level (L2 or L1), and an L2-to-L1 move becomes a DMA copy node placed by a transform, so tiling can choose what moves per tile; today lowering derives the DMAs from the memory plan (D64, D86). The copy inside L1 exists (`transpose`, D182); the L2 level and the load nodes remain, with M15's LOW3b.
100. Unmapped work on a core: a node no accelerator runs is run by a core, its tasklet turned into C, which needs `graph.unbound` (C§6) relaxed and lowering to emit core code. Until then the estimate counts it at one cycle per iteration (D155, `UNMAPPED_CYCLES_PER_ITERATION`), which a measured core value could replace.
103. A unit with L ≥ 1 on a wire into a consumer s with T = 1 could borrow s's test as an L-0 unit does, with g_s + popcount(v_k) ≠ R_s (its results in flight counted), dropping `mac_jobs_counter` in dot 4–6.
106. A fold reading through a tail a container whose pad words its producer never writes (dot 1 at W_mul = 8, W_sum = 10: tmp0's 2048 words written, 2050 read) needs the program to write the fold's identity there before the fold's task; `connect.pad` refuses it until then (D144).
108. Several `snax_acc_cfg` entries on one core: the range decoder between entries in place of `snax_acc_mux_demux` and 0x7C6, and `snaxgen.py:620` building every entry; untested since SLOT1 drops the multi-ALU cluster.
109. Overlap of independent accelerators, left after D179's schedules: gathering starts that are not adjacent in the derived order (an independent accelerator after a dependent one waits for the latter's data), and the quiet build's power windows of a pipelined run (open item 140).
112. A buffer link's energy against SYN2: dot 2's `tmp0` buffer, which loads every beat, is 1.59× (nangate45) and 1.49× (nangate15) high against CHAR1's `link/d1_w8` stream point, not explained.
115. An ALU SIMD: the `simd` BRM's `op` as an R/W CSR, its op set a design param, so a design pays only for the ops it can select; worth it once one unit runs several ops, a unit bound at several nodes (D165, `atax_v1_1`).
116. `gen.span` refuses a unit of span > 1 reading an outer input (a serial unit straight from its streamer: vsum or rowsum 1 on `chisel_serial` at W > 1, the beat held for span cycles); lifted when E7 or a kernel needs such a point.
117. Reuse's leftovers (D166): a block and a group of one name (`dot`) are selected together; a collapsed matvec in mvt has no outer loop, so both halves read `A[0:M, 0:N]` and the transpose shows one level down or by its mark; `name_block` is left out of the marks (it takes any node).
118. The run viewer (`pixi run view`: banks, interconnect, transactions) is kept working but gets no new features until after the paper (Ryan, 6 Nov 2026); the DFG views (`view-dfg`, `edit-dfg`) stay first.
119. The cost estimate reads the graph only, so a layout pass's padding (`padded_rows`: rowsum 2's 8 × 65 words against 8 × 64) is not in its memory bytes; the design report and the memory plan do count it.
120. mvt at 40 × 40 on vsim: under heavy bank conflicts (half 2 at W = 8, `padded_rows`) a counter on the RTL is 4 cycles under SNAX-GVSoC's, past its fill, likely the two crossbars resolving collisions differently; and the layouts' window differences are smaller than the model's window error (−4.0% to +4.8%), so three of five layout pairs rank the other way on the RTL (open item 65). E1 ranks on counters as well as windows, or compares designs further apart; both looked at again if E1's mvt points depend on them.
122. A Mac expansion: W multipliers into a W → 1 adder tree and one accumulator as one unit. Splitting both of dot's maps at W and `fuse_map` give one node that nothing binds today (`mac` keeps one partial per lane, D150; `accumulate` takes a reduce tasklet only); one unit would drop the second unit's counters from the control unit, which its cost would show (Ryan, 10 Nov).
123. Programming the next task while one runs: a design-time option to latch a group's settings at its start, off by default (D168); if built, JOBS counts down so its copy is its counter, and one copy of T per unit whose T comes from a JOB_BEATS.
124. job_width sized by the flow from the largest JOBS and T of the target workload, a design-exploration knob; one job_width of 32 stays the default (D152), like for like with the HLS tools' u32.
125. `<tag>_peripherals` made optional for minimal-area points, the CSR slots kept and reading 0 (D168).
126. `ReaderWriter` (snax_cluster's `readerWriter/ReaderWriter.scala`: a full Reader and Writer behind one set of TCDM channels, the writer first each cycle, no mode bit) for sharing one mover between a read port and a write port (D169 shares a role's movers only); needs a SNAX-GVSoC model (`UNMODELLED_MOVERS` in `snax_cfg.py`).
127. snax_cluster's `streamer/Streamer.scala` lines 188–189 build each `ReaderWriter` from `readerWriterParams(i / 2)` and `(i / 2 + 1)`, where `(2 * i)` and `(2 * i + 1)` are meant: a second pair would take the first pair's parameters (GeMMX has one pair, so nothing breaks today).
128. SNAX-GVSoC's shared movers (D169) run a dot task 6 to 19 cycles under the unshared twin, beyond the fill, while the RTL gives the shared and unshared designs the same counters within a cycle (mvt_v1_2_2 at W = 4 and 8, mvt_v2_2 at W = 8; at 64 × 64 also W = 4 `padded_rows`, half 1 1026 against 1032, and mvt_v1_2_2 at W = 8 contiguous, 3240 against 3249). Suspects: the masked writer and the crossbar component's per-cycle order of events; first check the beat and stall traces of a dot task, shared against unshared. Open item 139 is its reverse.
129. One core's program timing on SNAX-GVSoC against the RTL (D170): the windows of the short designs run 14 to 23 % longer on vsim (28 to 41 cycles), and SNAX-GVSoC starts a group 10 cycles after its streamer at the first start after `snrt_dma_wait_all()` where the RTL does not (rowsum_v2 contiguous: 129 against 134, NEAR 2.3 %). Likely the core's DMA instructions and waits (open item 67); the quiet build's sections (D135), run on both, compare them section by section.
130. A tuned DaCe case for E7: beside `dace`, a `dace_tuned` case built only from DaCe's own transforms and library expansions, no hand-written C++, pragmas or edits to generated code: dot by `MapReduceFusion` at W = 1 and a `Dot` node with `FPGA_Accumulate` at W > 1, axpy by fusion and an `Axpy` node, vsum and rowsum at W = 1 only (`Reduce`'s FPGA expansion refuses vectors), relu left out unless a NumPy rewrite vectorizes. Every tuned form computes the right result in C-sim at N = 2048; the lane forms need the kernel restated (`np.dot`, vector-typed arrays), which the paper says. Experiments in hls-exercises `bench/dace_tuned/`.
132. Tier A at int8, left: the fold type of `@` and `np.dot` (the operands', so a sum that wraps, D143 · D175), mvt's transposed read by the core (open item 143), the outputs the paper needs, mvt's reuse recipes off `matvec_v2_1` if matvec_v2 is ever removed, and E4's int8 W sweep (dot_v3 crosses the 32-bank bound at W = 128 at int8, 16 at int64: W up to 256 needs 67 crossbar inputs).
134. Whether the narrow multiplier (D207) becomes the default: E7's int8 probe measures dot 3 both ways. As the default it would change the multiplying blocks' rows of the char tables (CHAR2), which would be rerun with their narrow pairs.
135. snax-forge-experiments' `cluster-breakdown`, `cluster-energy` and `cluster-sweep` no longer reproduce their files: they read the forge points' ungated `alone` rows, which CG5 removed; `breakdown.json` and `energy.json` hold the dot 3 hwcost from before CHAR2 and D178 (control 0.4 % low, the crossbar at the read-write price). `ge-check` reads `hwcost/` directly instead.
137. A stalled datapath's inputs change without a fire: at W = 32 dot 3's cluster datapath is 7.7 nJ above W = 16 for the same fires, and `mvt_contiguous_w8` 8.6 nJ above `mvt_padded_w8` (the same netlist, refusals the only difference). The refusals themselves are priced since D210; a count of input changes per unit, if E4's figure needs it.
138. One simulator counts a task at exactly its ideal cycles (the group rule's, no fill) and the other 1 to 4 past the fill: mvt_v4 `padded_rows` (W = 8 half 1 521 on vsim against 514), mvt_1's `vsum` tasks, the shared dot forms at W = 8 `padded_rows`, mvt_v3_1 `padded_rows` serial (515 against 521), mvt_v4_1 and mvt_v4_1_1 contiguous half 1 (514 against 518); not the seeded fold, nor A's type. The question is what gives a task's streamers their head start before START on one simulator and not on the other; a stall trace of half 1 at W = 8 padded would tell.
139. A one-bank column read (D86, contiguous) or two overlapped reads of A ordered differently on the RTL: at W = 4 the unshared dot forms run 3807 on vsim against 3785; mvt_v3_1's half 2 serial at W = 8 2998 against 3249 (NEAR 7.6 %), where mvt_v3 on the shared set is 3249 on both; bicg_v1 contiguous `pipeline` 3309 against 3263, padded 557 and 534 against 550 and 559 (NEAR 3.9 %); bicg_v2 `sequential` 532 against 523; atax_v2 (contiguous) half 2 524 on vsim against 532, 5 beyond its fill (NEAR 0.9 %), `mac_a` refused 128 times on SNAX-GVSoC. The RTL's ordering depends on which crossbar inputs ask; first check the stall traces of half 2 at W = 4, mvt_v1_2 against mvt_v1_2_2, on both.
140. Closed by D202 (a pipelined program's quiet build keeps the default build's waits and marks the program window), but for one part: the default build waits on the DMA twice at the end, harmless, left until `main.c` changes for another reason.
142. The slicer and the packer in synthesized designs: cluster synthesis of `vecadd_v1_1` at W = 1 and the in-design check against HWCOST, later.
143. The core transpose, `data_transpose` by `core` (D182, refused today): 4 × 4 byte tiles transposed in RV32 registers, about 10 000–11 000 cycles at 64 × 64, against the DMA's 10 923; extra information for the paper.
144. A copy under `serial` and the pipelined schedules (D179) sits where a load of its destination would, but the core is held by the DMA's 3-deep request FIFO while it issues the copy's 64 two-dimensional copies (about 170 cycles each), so what overlaps the copy is not measured; the estimate adds `copy_cycles` to every schedule for now. With the trace off, `report/run.md` gives the DMA's total busy, not the copy's own cycles.
146. Short bursts from L1 into DRAM are paced by the testbench's DRAM: B returns 2 per 7 cycles and at most 8 writes wait for theirs, `s-l1l2 64x1 B p64` busy 211 on the RTL against 155 on SNAX-GVSoC (snax-gvsoc NOTES, "The DMA").
147. `mvt_v4_1_1` through the forge cluster flow (synthesis, gate level, power, snax-forge-experiments), once its design is settled; the copy alone is measured on the baseline netlist (X95).
152. i16 and i32 for the type-preset kernels of tier A: `mvt_types`, `bicg_types`, `atax_types` and `gesummv_types` define the presets, only `i8` has run; their forms at `i16` and `i32` on SNAX-GVSoC and vsim, at the widths the bank bound allows.
153. A pattern library for `lift`: today `matches` searches the import of every kernel some recipe is written on (12, imported through DaCe once per process, 0.75 s) and finds neither bicg nor mvt on itself (`lift … at=` does). Proposed: stored `.snaxdfg` patterns in a base set and opt-in extension sets, matched bottom-up, a later chain joining through a container an earlier one reads; with the reuse path's leftovers (a sub-recipe's `types` dropped without a word, the span check skipping spans it cannot evaluate) and the bank form as a matvec recipe (seeded too, D194). Brainstormed after TIERA3, atax giving the matcher one more case. gesummv's halves share x, a read two chains take (as bicg's A): the same case; `matches` finds both halves at int64 and at `i8`.
155. The estimate's check on accelerators that run at once (D179's note) adds their words a cycle against the bank count, not which banks they reach: bicg_v2 at int64 under `pipeline` reads 25 words a cycle over 32 banks (no note) and loses 44–63 % on SNAX-GVSoC, the column form's strip of A on the same 8 banks for its 64 beats; padded, 618 and 692 (+20 %, +35 %), the RTL the same. A check by the banks each stream reaches (from its base, strides and the row pitch, as D86 counts a column's banks) would name such pairs.
156. A re-read input at N = W reads its one beat again every row: LOWER gives bicg's p the loops `[1, 64]` with strides `[32, 0]`, so the streamer's repeat (a temporal stride 0 on loop 0) does not apply and p's 4 words are read 64 times on banks 0–3, where A's rows 8k start, A waiting under the dynamic priority (bicg_v3 72 against the rule's 67, 78 on vsim). Dropping a loop of bound 1 ahead of the stride-0 one would read p once. Beside it: the expected BUSY_COUNTER's fill leaves out a sliced input's first take (D180).
157. The converter's queue counts of a sliced input at its unit's head (D180), at `--trace stall`: `_words` pops a reader's word at the last firing that names it, where the reader's queue pops when the slicer takes it, so bicg_v2_1 and bicg_v4 at `stall` stop at `convert.invariant` (`mul_a lane 0: fifo counts ...`). Meanwhile a stall trace leaves the sliced head out (`--trace stall:mul_a,mul_b,mac_b,sum_out,mac_out,dma` on bicg_v4).
158. The bank as a memory (D191): a `SyncReadMem` of R rows read one cycle early, the `Mac`'s latency 2, against the registers built now; a choice of the bind once a design needs R beyond what registers make cheap. Not started.
159. A carried seed's reader started late (D192) instead of reading the first strip and dropping it: started by the control unit about CARRY jobs into the run, it would save M seed reads (32 words, about 3 % of `bicg_v4_1`'s L1 reads). It needs a reader of a streamer set to start apart from the others, which neither snax_cluster's streamer nor SNAX-GVSoC's has; for when the streamer changes anyway.
160. `vectors.json` gives each port's array in memory order, which ShellEndToEndSpec streams beat by beat; a strided reader (`bicg_v4_1`'s strips, its seed read back through L1) or a re-read one on a padded array (`atax_v4`'s x at N = 8) needs each port's order too, or the spec the streamer's loops, before its goldens are checked on the wrapper.
161. bicg_v2_1 at W = 16 under `pipeline`: s's counter is 272 on vsim against 267 on SNAX-GVSoC, 2 beyond its fill of 3 (NEAR 0.7 %); on SNAX-GVSoC s's 10 stall_in cycles are where its reader of A is refused, 13 of 15 times a lane by q's reader of A. The RTL's 5 more cycles are not placed (no trace of its readers' refusals); next check a waveform of the two A readers' requests and grants on vsim.
162. The converter refuses two recorded designs at trace level `stall` while their `task` and `beat` levels convert: bicg_v4_1 (the fork, the bank and the carried seed) at every size tried, "mul_a lane 0: fifo counts ... its words visible minus popped give ..." (the forked readers' FIFO counts against their grants), and mvt_v5 sequential at 16 × 16 and 64 × 64, "mac_x2_seed's beat -1 granted as [None, ...]" (the seeded `Mac`'s seed reader). Their recorded runs (`tests/run/fixtures/`) are at `beat` and `task` until the stall check takes them.
163. `sandbox/blocks.py`'s `_outer_of` raises `_NoMatch`, a plain `Exception`, which nothing catches on `apply_recipe` → `_fuse_outer`: a sub-recipe's `fuse_map` naming a node outside the region would escape the session's refusal handling instead of coming back as a refusal (found by reading; not run).
164. A tailed split interchanged with the loop under it (`rowsum_v2` at M = 6, W = 4) fails the reference check at `interchange_map` ('y' differs); either `interchange_map` refuses a tailed split with its own message, or the pad lanes are placed so the check passes.
165. atax's one pass beyond the bank: strips of S = R·W columns of y, only the first a one pass (t needs whole rows), t written to L1 there and read back by the others, so A is read $MN(2 - 1/K)$ times for K strips; the first strip's FIFO takes only that strip's beats, a fork that passes part of the beats (D196 forks every beat). At one strip a design needs D ≥ N/W and R = N/W.
166. DATA1, every kernel's inputs uniform over the whole type in every experiment (Ryan's, not scheduled); forge's small per-kernel ranges remain the default, `--set design.data=full` (D199) draws them over the whole type for the runs that need it (E4S1, CSYN2). At the full int8 range `atax_types`' y wraps at int32 ($|y| \le MN \cdot 2^{21}$), exact modulo $2^{32}$ on NumPy, SNAX-GVSoC and the RTL alike.
167. `GroupRule`'s done for a bank at L 0 is early: the sink's `g + 1 = JOBS` holds on each of the last job's ROWS giving firings, so the run ends at the first of them (`GroupHoldForkSpec` keeps its bank at L 1–2). A bank is an accumulating `Mac`, L 1, so no design reaches it; `UnitDesc` could refuse rows > 1 at L 0, or done count the bank's last row.
168. A group that reads through L1 what it writes in the same run is estimated as if the read waited for nothing: `atax_v4`'s steps after `fork_read A` and after `link A` (the `Mac` reads t from L1 while the vsum writes it) give 515 and 514 cycles against 523 once t is linked. LOWER could refuse a group reading a container it writes, or order the reader behind the writer's rows (open item 53).
169. The one-group atax points on vsim are NEAR within their fill (TIERA3 B4): `atax_v4` at D = 10 and 8 and at W = 32, R = 2 run 523, 649 and 133, the estimate exactly and 3 under SNAX-GVSoC, whose streamer fill the RTL hides for the forked A; `atax_v3` runs 526 against 523, 3 over; `atax_v2_1_1`'s Mac 514 against 516. A trace of the streamers' first beats on both, as open item 65 asks, would say whose fill differs.
170. A fork's buffer comes before the link into its reader (D196), so nothing in the graph says a FIFO is needed until `link tmp1` is refused. Ryan's later flow: `link` into a forked reader allowed, the state flagged as a design problem on that branch (a buffer of at least T beats), its fix `link A` offered on the edge; a new decision, as that state has no estimate.
171. snax_cluster's runtime keeps each hart's stack and thread-local data at the top of L1 (`start.S`, `init_stack`), but LOWER's layout check counts all of L1 (`Layout.check`): a design that fits can overwrite the stack on the RTL. The platform could reserve L1's top for the runtime and the check refuse a layout reaching it. Low priority, a cluster matter; tier A's sizes stay well below (gesummv at int64 runs at 32 × 32 for it).
173. The estimate leaves out the DMA's bank conflicts with a running group (D155): `main.c` starts the first dot of `gesummv_v2_1` and then loads B, whose copy wins banks from the dot's readers, +16 cycles at W = 8 and up to +21 at W = 32 against the estimate; the second dot, which nothing overlaps, is within 0–2, and `gesummv_v3`, which loads everything first, gives 518 against 517. Equal on vsim, so the model has it. With open item 4 and L2V1's DMA row.
174. Two NEARs beyond the fill on gesummv, both L1 contention where SNAX-GVSoC and the RTL differ by a few cycles: `gesummv_v2_1_2` (1.1 %), the first dot 524 on SNAX-GVSoC against 533 on vsim, its shared readers losing fewer requests to B's DMA in the model; `gesummv_v2_1` at W = 32 under `pipeline` (1.3 %), the two dots side by side 154 and 139 against 159 and 143.
175. The estimate leaves out a group's own L1 bank conflicts between a narrow reader and a wide writer (D155, open item 4): `gesummv_v1_1`'s scales read A at int8 on one channel and write it at int32 on four, 528 cycles against an expected 514 on SNAX-GVSoC, none of the refusals the DMA's. NEAR at 0.8 % beyond the fill on `gesummv_v1_1` and `gesummv_v1_1_1`: each simulator gives one scale 522 and the other three 528, not the same one, the reader's and writer's bank phase moved by a few cycles of start time.
176. The TCDM bank logic (the banks' wrappers and their request paths, about 2 pJ a cycle idle and 5 to 16 running in `dot3_w8_cg`) moves with L1 traffic, so it is neither in the fixed parts' idle floor nor priced per access (D201, X103): a lower bound on memory. It stays in the rest, not priced, until after the paper (CSYN2); CSYN2 checked the gate-level picks against COST2's, and they hold.
177. A program's window moves with its image, not only its work: with `--set design.data=full` an output that is all zeros on the kernel's data moves from `.bss` to `.data` and `.text` shifts, so boot, the DMA and the configuration windows each move by about ±10 cycles (I-cache refills) and some BUSY_COUNTERs by up to 6. Across the 21 `paper/forms.json` points the windows moved by −26 to +51 cycles (up to 3.6 %), the firings and dynamic energy by under 0.05 %. Forms closer than about 1 % in cycles are reported as the same; a check of a `full` run takes a `kernel` reference from the same commit or a 4 % margin.
178. `paper/limits.json`'s ten heaviest points on vsim (snax-forge `af57bf1`, SNAX-GVSoC `554a315`, snax_cluster main at `baf87858`, `design.data=full`): 2 PERFECT, 8 NEAR, data errors 0. mvt contiguous: tmp0 8–13 below past its fill (W = 16 260 against 271, W = 32 251 against 264); mvt padded: tmp2 9–16 above (W = 16 288 against 272, W = 32 264 against 255), so the RTL pays a little more for conflicts in padded rows; bicg pipelined worst 1.7 % (W = 16 s 469 against 458). Windows are 23–61 cycles longer on vsim. The figure's gaps hold: contiguous against padded within 2.2 % (W = 16 1 728 against 1 690), 16 against 64 banks equal for mvt (96) and 6 apart for bicg (192 against 198). The 32-bank rows at W = 8 on vsim too: `mvt_contiguous_w8` PERFECT (4 657 against 4 629), `bicg_pipeline_contiguous_w8` NEAR 0.0 % (1 614 against 1 561, q 844 against 843, s 734 against 737, both within the fill); the bank steps 16 → 32 → 64 save 51 and 45 cycles on SNAX-GVSoC against 48 and 48 on vsim (mvt), 180 and 12 against 174 and 24 (bicg pipelined). Since the set's two-engine row became `mvt_v5_3` (`mvt_v5` at int64, in place of `bicg_v2`), its pipelined contiguous points on vsim (snax-forge `147f5420`, SNAX-GVSoC `7734e64d`, snax_cluster main at `7db0f88d`): W = 8 NEAR 1.0 % (1 619 cycles against 1 589; the dot group 841 against 851, the `Mac` 745 against 735), W = 16 NEAR 2.9 % (1 280 against 1 243; 449 against 436, 465 against 449), data errors 0. The RTL shares the banks between the two engines a little differently: at W = 8 ten cycles move from the dot group to the `Mac`, at W = 16 both are 13–16 cycles slower.
180. A 3 × 3 window (a 2-D blur or a stencil) reads rows above and below as well as a row's neighbours: the halo link (D206) gives only the neighbours in one row, so the rows need line buffers, a row of beats held per row of the window, not designed yet.
181. The MLP on a 2-D GeMM array (E2E1's sets are matvecs): at batch 1 a layer is one matvec, so an array of rows pays off only with several inputs batched or a layer's outputs split over its rows. Waits for the array to exist.
182. A configurable requant: `SimdLanes`' requant bakes d, lo and hi (D161), so one unit serves one shift and clamp, and `share` refuses layers whose shifts differ (D165). A CSR pin per slot (`dCsr`, `loCsr`, `hiCsr`, as `kCsr`) costs a variable shifter (about 160 muxes a lane at int32) and register comparators; other requant forms (round to nearest, a fixed-point multiplier and shift) come with a workload that needs them.
183. The MLP's linked layers differ beyond their fill on vsim by a few cycles (E2E1 B4): layer 1 at W = 32 runs 2128 against SNAX-GVSoC's 2123 on M2 and 2134 against 2126 on M3, where the DMA copies the later layers' weights while layer 1 runs; the small `mlp_int_col3_v1`'s layer 2 runs 520 against 524. At most 0.2 % beyond the fill, NEAR. Suspects: the DMA's timing beside a running group (open item 67) and the streamers' head start (open item 65).
185. At gate level the model's banks are averaged PrimePower's (X75), which takes a macro's request and write enable as independent and puts the DMA's writes 34–67 % under their price (snax-forge-experiments PITFALLS PT7); COST3 counts the banks from the SAIFs (X114), and one time-based PrimePower run (`mvt_column_cg`) agrees with the counts within 0.5 % while putting the logic's clock pins 25 % under averaged mode (PITFALLS PT10); the logic stays averaged. After that the parts left apart are the datapath's int8 char prices (1.28–1.46 of the netlist on eleven of tier A's thirteen int8 forms, none refitted on tier A) and the bank logic (open item 176).
186. `paper/e2e.json`'s `mlp_chain_w1` (M3 chained at W = 1) fails in the generator: port b is held for a bank row but is not a broadcast, and a held input is one lane for all for now. Its row in `e2e.csv` is `flow failed`; either the generator learns a held input over several lanes or the row leaves the set (E2E1).
191. A wire from a fold carries every partial sum, so a unit behind it switches T times a result (D216); a buffer of depth 1 holds the result for a cycle a job. Gating the wire by its valid in the emitted RTL (an AND a bit) would hold it at no cycle; it changes the RTL, so it needs a decision and the quick set on vsim.
192. The lane-strided layout for a stencil along the row: lane l owns a segment of each row and word k holds pixel k of every segment, plus halo words a row, so a pixel's right neighbours sit in the same lane of the next words and three aligned streams do the row blur with no link. It costs 12.5 % more L1 at 128 × 128 (25 % at 64 × 64), and the image arrives and leaves in that layout, so it needs a kernel of its own (as a weight layout does, D208). E2E1 places the halo link (D206) instead; kept for later.
193. The image pipeline's gray groups differ by one cycle beyond their fill on vsim (E2E1 C4b): I1's gray at W = 32 runs 512 against SNAX-GVSoC's 516, and I2's gray-and-row-blur group 2054 against 2050 at W = 8 and 518 against 514 at W = 32, each 4 against a fill of 3; the threshold's and the blurs' counters are equal or within their fill. At most 0.2 %, NEAR. Suspects as item 183's: the DMA's timing beside a running group (open item 67) and the streamers' head start (open item 65); the gray group reads three streams at once.
194. Leakage in §C's energy: at the cost tables' 10 ns clock (D201) a run's leakage over its window is 0.8–2× its dynamic energy on `paper/limits.json` (mvt at int64), so the total follows the cycles: padded rows and the pipelined schedule come out cheaper, W past 8–16 and 64 banks dearer. Scaled to 2 ns (500 MHz) it is 17–39 % of the dynamic energy and the same trends hold, weaker. Whether the paper's energy should count leakage, and at which clock, needs the cluster synthesized at a faster clock (its leakage, and whether it closes timing), then perhaps a new decision beside D201; until then §C's figures stay dynamic. At snax-forge-experiments' 10 ns (X2, where `fmax_mhz` is a lower bound) every cluster netlist reaches only 119–123 MHz, its critical path in the Snitch core (`pc_q` to `instret_q`, reg2reg, 8.0–8.3 ns), while the accelerators alone reach 143–670 MHz (median 210), the crossbars 284–839 and the streamers 227–508; a sweep of the clock target on one cluster finds where it closes.
195. The estimate sees bank conflicts inside a beat at most (D155, its `bank_bound`), not an array's streams colliding with each other. At 64³ the tiled inner array (`matmul_inner_512_tiled`) meets no conflict inside a beat, yet its group runs 677 busy cycles against the expected 516 (513 + the fill), 164 of them stall_in: A's tile (8 words) falls on bank group k_t mod 4 and B's on n_t mod 4, so in 128 of 512 firings both read the same 8 banks, and each of C's 64 write beats covers all 32 banks. The window (1251) adds the DMA's L2 copies (405 busy cycles) and the core's control. Proposed: the estimate takes a group's beats' banks from LOWER's addresses and adds a cycle a firing whose streams share a bank beyond its words (about 128 + 64 here), and a placement pass interleaves two operands' tiles in one region (A's tile i at word 16 i, B's at 16 i + 8), so their bank groups never meet.
196. The DMA's 2-D copies of short rows: D219's interleaved tiles come in by a 2-D copy, a 64-byte tile a row. On SNAX-GVSoC at 64³ each takes about 3.5 cycles a row against the 1-D copy's 1.75 a beat (A 338 cycles against 112, B 311 against 85), and on vsim (matmul_v4 interleaved at 16 × 24 × 32, 20 rows) the window is 38 cycles over SNAX-GVSoC's against the tiled twin's 8, so the RTL takes about 1.5 cycles a row more still than the iDMA model fitted on longer bursts (D121). The copies outweigh the 162 cycles interleaving saves the group. Ways out: interleave A and B in L2 too (data.h writes them as one array, one 1-D copy), or fit the model's per-burst cost on short 2-D rows and price the copy in the estimate.
197. Staggered tiles, a layout for later: keep A's and B's tiles packed (one 1-D DMA copy each, unlike D219's interleaving) but store B's tiles with k fastest (tile n_t · K_t + k_t, as A's m_t · K_t + k_t already is) and start B one tile past a multiple of a bank row from A. Both tiles of a firing then follow k_t through the bank groups with a fixed offset and never share one, when K / K_u is a multiple of the bank groups (4 at 64-byte tiles). Expected at 64³, 512: the group near 515 cycles as interleaved, the copies as tiled, the window near 1 090 against tiled's 1 251. Needs a tile order in the layout, data.h writing B in it, and placement offsetting B. Left for later in GEMM1 (13 % on the window, a case narrow to this bank geometry).

## Sync Reminders

- After every change done with Claude, update this file and log any design change in `docs/DECISIONS.md` (rules at its top).
- When a milestone closes, compact `docs/DECISIONS.md` and remove the milestone's done tasks from this file (D117).
