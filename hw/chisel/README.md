# SNAX-FORGE Chisel datapaths

The hardware side of SNAX-FORGE: a hand-written library of datapaths and the group control unit, their chiseltest specs, and `Emit`, which elaborates a design point's accelerator from its `accelerator.json` (C§10) or one catalogue block alone. It is a project of its own: nothing here imports `snax_forge/`, and the Python side calls it only through `pixi run gen-rtl` and `gen-block`. The datapaths are the reference implementations of the BRMs (`simd` names `SimdLanes`, `accumulate` `TreeAccumulate`, `lane_accumulate` `LaneAccumulate`).

## Why these versions

Scala 2.13.14, Chisel 6.4.0, chiseltest 6.0.0 — identical to `snax_cluster/hw/chisel`. Generated datapaths are meant to sit inside a SNAX shell next to the hand-written streamer, so a Chisel version skew between the two trees buys nothing and costs a bad afternoon.

The JVM comes from pixi (`sbt` on conda-forge drags in an openjdk). Chisel and FIRRTL jars are *not* conda packages: sbt resolves them from Maven Central on first build, and Chisel 6 additionally downloads the `firtool` binary through `firtool-resolver`. Both land in the Coursier cache under `~/.cache/coursier`, so the first `chisel-test` takes minutes and later ones take seconds. That is expected, not a hang.

## Layout

```
hw/chisel/
├── build.sbt
├── project/{build.properties,plugins.sbt}
├── .scalafmt.conf                      # copied verbatim from snax_cluster
├── blocks.json                         # the datapath catalogue (D130, D147)
└── src/
    ├── main/scala/snax/forge/
    │   ├── Emit.scala                  # elaboration entry point and catalogue; --describe, --spec, --block
    │   ├── Datapaths.scala             # the datapath registry (blocks.json)
    │   ├── IntType.scala               # NumPy's integer types as Chisel lanes (D143)
    │   ├── ctrl/                       # GroupCtrl and its control model GroupRule
    │   ├── datapath/                   # SimdLanes, TreeAccumulate, Mac, SerialAccumulate, LaneAccumulate, LinkBuffer, HaloLink
    │   ├── shell/                      # accelerator.json, <tag>_csr, _ctrl, _datapath (a copied unit's Copies), a shared set's port mux, the wrapper
    │   ├── RepoPaths.scala             # out/hw and repository paths
    │   ├── elementwise/                # the typed ALU lane, the ops
    │   └── stream/                     # FifoSlicer (a sliced input, D180), FifoPacker (a packed output, D174)
    └── test/
        ├── scala/snax/forge/           # one spec per module, plus a model; shell/ for the accelerator
        └── resources/
            └── rtl/<design>/           # the fixtures' vectors.json (accelerator.json from forge/)
```

## A design point's accelerator (D130)

Two files are the boundary with the Python side:

- `blocks.json`, checked in, is the datapath catalogue (C§10): per datapath its params with types and limits, ports, latency, span, register bits (`flops`), pins and the rule that fills the params from a unit's ports. The registry `Datapaths` holds the same and builds them; `DatapathsSpec` checks `Emit --describe` equal to it.
- `accelerator.json`, per design point, is written by `snax_forge/gen/` and checked by `gen/rtl.py` against `blocks.json`. `Emit --spec accelerator.json [--out DIR]` reads its accelerators ⊃ groups ⊃ units as one shell (`AcceleratorSpec`, D157) and builds `<tag>_shell_wrapper` (`shell/`) into `DIR/sv/`, one file per module, with `DIR/emitted.json`.

The modules, whose behaviour C§10 states:

| Module | Class | Holds |
|---|---|---|
| `<tag>_csr` ⊃ `<tag>_peripherals` | `AccCsr`, `AccPeripherals` | the CSRs by offset on ReqRspManager's protocol (D130), each at its width (D152); START a strobe; JOBS, each JOB_BEATS and each scalar as wires to the control units and datapaths, read live (D168); a busy group's writes held until E + 1; STATUS's sticky done; PORT_MUX_SEL (D169); the BUSY_COUNTERs in the peripherals |
| `<tag>_ctrl` ⊃ `<tag>_<group>_ctrl` | `AccCtrl`, `GroupCtrl`, `GroupRule` | per group the start, the empty run, busy, the done pulse and pin around `GroupRule`, snax-gvsoc's SnaxGroupRule (D147) with nested counters and no product (D153); a group of several chains (D189) a JOBS and an output per chain, its forked inputs' units firing together, done when every chain is |
| `<tag>_datapath` | `AccDatapath` | per unit its datapath in `<tag>_<unit>`, per buffer a `LinkBuffer` in `<tag>_<link>`, wired by the links; data and the control units' pins only |
| `<tag>_<set>_port_mux` | `PortMux` | per set whose groups share its movers: pure wires selected by PORT_MUX_SEL, snax-gvsoc's `SnaxPortMuxRule` with no fatal case |

- Only the outer ports reach the wrapper, which splits each Decoupled port: its data to its unit's datapath, its valid and ready to its group's control unit. A forked input is one reader: its data and valid to each of its units, its ready the AND of theirs. A shared set's outer ports are its movers, reached through the port mux.
- `pixi run gen-rtl DESIGN_POINT` checks and elaborates (`docs/TOOL.md` section 3), running `Emit` with java on hw/chisel's runtime classpath, which sbt exports once into `target/emit-classpath-<hash>.txt`, again after a change under `src/main/` or to `build.sbt`.
- The fixtures in `src/test/resources/rtl/<design>/` are snax-gvsoc's `forge/` designs at forge/'s sizes (`FORGE_FIXTURES` in `tests/helpers.py`; not axpy_v1 and rowsum_v2_padded, which the specs that drive every fixture have no model for) and three a spec needs that `forge/` does not hold: vsum_v1 (`ShellCasesSpec`'s fold wrapper), vsum_v1_1_1 (`ShellPackedSpec`'s sum) and dot_v1_2 (`ShellEndToEndSpec`'s port mux run). A design of one accelerator task holds `vectors.json`, one of several a README only; their `accelerator.json` and streamer hjsons are read from `forge/<design>/` (a spec that needs one cancels without the submodule), the three others keep them beside. `tests/gen/test_rtl.py` checks them byte for byte. Refresh one with:

```bash
pixi run sandbox recipes/reduce/vsum_v1.json --out out/sandbox/vsum_v1
pixi run design out/sandbox/vsum_v1/2_bind.snaxdfg --platform platforms/snax_forge.json --out out/design/vsum_v1
pixi run gen-rtl out/design/vsum_v1/design_point.json --fixture hw/chisel/src/test/resources/rtl/vsum_v1
```

A forge/ design takes its `--set` values from `FORGE_FIXTURES` (a recipe param on the sandbox step, a `memory.` or `design.` path on the design step). `vectors.json` gives every port's values in its streamer's order (a strip at a time, a window, a re-read), and an output's `pads`, the places a pad copy writes into a tail's padding, which no spec checks. bicg_v4_1's seed reads back q's first strip through L1, which no fixed stream holds, so ShellEndToEndSpec counts its words and ShellRandomSpec checks its values.

The specs on the fixtures:

| Spec | Checks |
|---|---|
| `ShellEmitSpec` | one emit each: the wrapper's ports are the template's for its streamer hjson plus the group pins; the hierarchy is `bundle.json`'s `modules` (C§11); `emitted.json` lists every file |
| `ShellCasesSpec` | vecadd's, vsum's and the row blur's wrappers through snax-gvsoc's shell cases (below) |
| `ShellEndToEndSpec` | `main.c`'s CSR writes with an always-ready streamer: the goldens and counter of `vectors.json`, each port's values in its streamer's order and an output's pads skipped (bicg_v4_1's and mvt_v6's two outputs, A's one reader for both chains; the arrays `matmul_v4`, `matmul_v3` and keyword spotting's units, D217 and D220; the conv's strided window, D221's seeds, the pointwise's pad copies); dot_v1_2's two tasks through its port mux; the linked dot 4 at N 8 and 16 on random data against NumPy and snax-gvsoc's group cases |
| `CtrlRegistersSpec` | every `<tag>_<group>_ctrl`'s registers, by name and bits, equal to `ctrl_registers.json` (from `util/ctrl_regs.py --json`, which `tests/estimate/test_bits.py` keeps current) |
| `TwoGroupsSpec` | each of matvec_acc_v2's groups (`mul`, `sum`) on its own |
| `ShellPackedSpec` | a packed outer output (D174): vsum_v1_1_1's sum changed by hand to int32 at d_out 2, its 64-bit writer and its words over 3 jobs, the last short |
| `ShellSlicedSpec` | a sliced outer input (D180): the fixture vecadd_v1_1_w1 (a and b at int32 d_in 2, out d_out 2), its 64-bit readers and 3 jobs from 2 words each, the last short, into 2 words |

### One block alone

`Emit --block NAME --params JSON --out DIR` (C§10) checks the params (`Datapath.check`) and builds `make(params)` as the top module with an asynchronous reset, as inside the wrapper; `pixi run gen-block LIST.json` runs a list of them in one java call. The reset comes from `DatapathModule.asyncTop`, which `emitBlock` sets around the construction, so no block, builder or wrapper changes. `NAME` may also be a stream block of `Emit.streamBlocks` (`FifoPacker`, `FifoSlicer`), its params checked in `Emit` and built with `RequireAsyncReset`.

- `BlockEmitSpec`: a block of every datapath (Mac in its three forms and seeded, SimdLanes at every form, the encoder's ops, d, lo and hi from pins and pipelined over stages (the pin `adv`, then registered), TreeAccumulate and SerialAccumulate at max, SerialAccumulate at lanes 1 and 8, LinkBuffer at depth 1 and 2), its ports against `blocks.json`'s live ports and pins, every flop on `posedge clock or posedge reset`; FifoPacker at int32, int16 and int8 (d_out 2, 4, 8), at int32 byte for byte the packer in ShellPackedSpec's wrapper; FifoSlicer at one word of int32 (1 lane), int16 (1, 2) and int8 (1, 2, 4), at int32 byte for byte the slicer in ShellSlicedSpec's wrapper.
- `BlockInShellSpec`: the block alone byte for byte equal to the module inside the accelerator (dot_v4's Mac); dot_v4's TreeAccumulate differs only where firtool folds its constant `first`.
- `BlockFlopsSpec`: a block of every datapath at random params per seed (the Mac in its three forms and seeded; SimdLanes at every op over 0 to 3 stages, recip at 0, 1, 2, 4 or 8, d, lo and hi baked or from pins; the folds at add or max), its declared register bits equal to its `flops`.

## The shared cases

The specs read snax-gvsoc's cases from the folders four variables name; without one, its spec is canceled. CI's chisel job sets all four to the submodule's folders, and a local run does the same:

    SNAX_GVSOC_UNIT_CASES=$PWD/gvsoc/snax-gvsoc/tests/snax/unit/cases \
    SNAX_GVSOC_GROUP_CASES=$PWD/gvsoc/snax-gvsoc/tests/snax/group/cases \
    SNAX_GVSOC_DATAPATH_VECTORS=$PWD/gvsoc/snax-gvsoc/tests/snax/datapath \
    SNAX_GVSOC_SHELL_CASES=$PWD/gvsoc/snax-gvsoc/tests/snax/shell/cases \
    pixi run -e hw chisel-test

- `UnitCasesSpec` (`SnaxUnitCases`): a group controller with its datapath through the one-unit cases: the start line's JOBS and JOB_BEATS, every cycle's input valids and output ready, the run lines and every result (axpy's cases at op axpby, k1 and k2 baked or on their pins, a CSR's value; a case with `fold lanes` on `LaneAccumulate`, each lane its own sum, rowsum 2's `lane_fold_rowsum`; axpbypcz, requant and threshold at the case's `optype`, each slot baked or on its pin, `axpbypcz_k1_csr` and `threshold_k_csr`); a case whose L and II no catalogue datapath has runs the controller alone.
- `GroupCasesSpec` (`SnaxGroupCases`): `GroupCtrl` alone through the group cases (dot 2–6 at C§10's formulas, backpressure, an input gap, JOBS 0, the fold's seed: two folds unseeded, the first or both seeded, a late seed on a fold, on a SerialAccumulate and on a Mac; the output packer, `pack_*`, and the input slicer, `slice_*` (a seeded Mac's broadcast input among them), through `GroupCtrl` with a `FifoPacker` and `FifoSlicer`s wired as the wrapper wires them; bicg's one pass, `fork_*`, two chains on a forked input with a JOBS and a ready per output, D189; the banks, `bank_*`, a held input and seeded banks among them, the seed needed and ready on each of a job's first ROWS firings, D191, D190, D194; gesummv's join, `join_*`, both dot rows into one unit over wires or buffers, D215; the halo, `halo_*`, the row blur's taps from its reader or from gray's link, D211; the copies, `copy_*`, D217, through `CopiedGroup`, `GroupCtrl` beside the real `<tag>_datapath` with each unit a `Copies` module, every push against its copies' results): every cycle's outer valids and readies (a forked input's on each of its units), each input's ready (a sliced input's word taken), each unit's fire and give, each buffer's occupancy, each halo's load and zero, busy, a pack case's word sent, and the run lines; at the end a pack case's words; each case twice, its Ts fixed and from JOB_BEATS (wires held through the run).
- `DatapathVectorsSpec` (`SnaxDatapathVectors`): every catalogue datapath on the NumPy vectors of `vectors.txt`, as snax-gvsoc's `tb.cpp` reads them; a `set` line pokes a CSR slot's pin (SimdLanes' `k`, `k1`, `k2`, `k3`) before its step.
- `ShellCasesSpec` (`SnaxShellCases`): vecadd's and vsum's `<tag>_shell_wrapper` through the `SnaxShell` cases, which snax-gvsoc's `tb.cpp` checks `snax_shell.hpp`'s rule against: every access's result (a write's cycle, a read's value) and, every cycle, the group's STATUS from the busy and done pins; a case with JOB_BEATS runs on the fold, one with a unit's scalar CSRs (`K1:32`, `K1_LO K1_HI`) on vecadd's wrapper turned into axpy's unit, those CSRs after JOBS, one with `inputs 3` on vecadd's wrapper turned into a three-input unit at axpbypcz (a port `c` on a third reader), one with `halo T W` on the row blur's wrapper (its taps from a halo link on its reader, through a slicer with `din`), its pushed elements against `outs` (the `words` lines are snax-gvsoc's alone).

## Tests

Every module has a spec; the random ones drive it with seeded random data, configurations, Decoupled gaps and stalls (`Source` and `Sink` hold valid and bits until fire) and compare it every cycle with a Scala model written from the documented behaviour, never from the Chisel code:

| Spec | Random | Model |
|---|---|---|
| `SimdLanesSpec` | in, op and out types, lanes, every op, data; one input at int32 and int64, add, sub, mul, min and max, k random and at the edges (0, -1, the type's min and max), or from its pin, the out type; axpby at int32, int64 and int64 with an int16 `b`, k1 from its pin or baked, k2 from its pin or unset, lanes, data; requant (int32 and int16 into int8, uint32 into uint8), axpbypcz (uint8 at uint16, int32, int32 into int8) and threshold (uint8 at int16, uint16, int32 into int8) at 1, 4 and 8 lanes, the slots at the type's ends (k at its min and max, lo = hi, d 1 and the largest power of two the type holds) and random, each CSR slot written again every three beats; the worked lanes | `ElementwiseModel`, NumPy's rule (D143), b the constant k; axpby's `k1 * a + k2 * b` at the op type, wrapping; `NamedModel`, the options in values: requant `min(max(a // d, lo), hi)`, axpbypcz `(k1 a + k2 b + k3 c) // d`, threshold `hi` where `a - k + 1`, wrapped, is at least 1 |
| `SimdLanesEncoderSpec` | the encoder's ops: iexp over int8 scores below a row's max (a fifth above) at int32 into int16 and at int16, uint8 and int8 at int64 with random k; recip at int32 (k 2^23, random or from its pin; a negative, zero and at the ends) at stages 0, 1, 4 and 8, at int8, uint16 and int16 at int32 from its pin; qmul, rqadd and requant at the encoder's types and others, d, lo and hi baked or from pins rewritten every few beats; plain ops over 1 to 5 stages under random `adv`; names and refusals; the worked lanes (iexp 686 and 343, recip 8168, qmul 16) | `Model`, from the definitions in values: iexp's floor and shift, 0 at z ≥ w, unshifted at z < 0; recip's floor, 0 at a = 0; the clamps' `min(max(q, lo), hi)`; a pipelined output the model's value `stages` advances back (recip's in-flight results unchecked when k's pin changes, which a busy group never does) |
| `TreeAccumulateSpec` | in and out types, lanes, data, `fire` and `first`; seeded (D163) at 1, 2 and 4 lanes, a seed each cycle; at max, its name and per seed int8 into int8, int32 into int32 and random types at 1, 2, 4 and 8 lanes, seeded and not | lane sums from each `first`, each lane cast to the out type (the docstring); seeded, a `first` fire starts from seed + the beat's sum; matvec_acc's worked example, 6 then 10; at max the larger of the beat's max and acc (seeded, the seed's) |
| `MacSpec` | the three forms (accumulating, plain, plain with `regOut`), 2, 4, 8 lanes, int64/int32 signed and unsigned, a wider out type, data and enables; seeded (D187) at 1, 2, 4 and 8 lanes, random types, a seed each cycle | per lane p = cast_out(cast_op(a)·cast_op(b)), s ← first ? p : s + p, or p + c (C§10); seeded, a `first` fire starts from seed + p |
| `LaneAccumulateSpec` | 1, 4, 8 lanes, int32 → int32, int32 → int64, int64 → int64, data, jobs of random T, fires spread over random gaps (no gaps, 30 % or 70 %) | per lane x = cast_out(a), s ← first ? x : s + x on fire, held otherwise (C§10); each job's sums after its last fire |
| `SerialAccumulateSpec` | 1, 2, 4, 8 lanes, in and out types, data, `read`, `lane`, `first`; seeded (D163) at 1, 2 and 4 lanes, jobs of random T and gaps, a seed each; at max, its name, jobs and random reads at int8 into int8, int32 into int32 and random types, seeded and not | acc ← (first ∧ lane 0) ? x_lane : acc + x_lane (C§10); seeded, the job's first beat's last lane adds the seed; at max acc ← (first ∧ lane 0) ? x : max(acc, x), the seed's too |
| `LinkBufferSpec` | depth 1, 2, 4, lanes, types, data, loads and takes as a ring | slot wslot loaded, slot rslot out (C§10) |
| `HaloLinkSpec` | T 2, 3 and 5 at W 1, 2, 4, 8 and 32 on uint8, and at W 4 on int32, random beats and loads, every tap every cycle; the worked examples (W 4, 1 and 2 at T 3, 3 and 5, W 8 at T 3 as bit slices, W 4 into axpbypcz as a blur); SNAX-GVSoC's 200 beats at W 8, T 3 | `HaloModel` (D206): H = ⌈(T − 1)/W⌉ beats held, tap t lane l the element l + t of the held beats then the input, a shift on load |
| `GroupCtrlSpec` | chains of 1, 2 and 3 units, half in a shuffled unit order, L ∈ {0, 1, 2}, II ∈ {1, 2}, span ∈ {1, 2, 4}, T ∈ {1..4} fixed or from JOB_BEATS, 0–2 outer inputs, depth ∈ {0, 1, 2}, J ∈ {0, 1, 3}, T 0 (JOBS and the Ts on their wires, drawn again only while idle), starts while busy, input valids, output stalls, job_width 3 or 32; again with seeded units (D163), a seed's valid at random | `GroupModel`, SnaxGroupRule (`snax_group.hpp`): a seeded unit's first beat waits for its seed, which its firing takes |
| `GroupForkSpec` | 2 or 3 chains of 1–2 units on forked inputs (D189): every head's first input forked, now and then a second fork of two heads; L ∈ {0, 1, 2}, II ∈ {1, 2}, the second unit's span ∈ {1, 2, 4}, T ∈ {1, 2, 4} fixed or from JOB_BEATS, depth ∈ {0, 1, 2}, each chain's JOBS so the heads fire alike, now and then a JOBS or a T 0, starts while busy, reader valids, output stalls, job_width 6 or 32; again with seeded units | `GroupModel` with forks, as snax-gvsoc's `snax_group_rule.py`: a fork's units fire together, the cycle decided again with the units held whose fork is split |
| `GroupJoinSpec` | gesummv's join (D215): two rows, each a mul (L 0–1) on a wire into a sum (L 1–2, one T for both, fixed or from JOB_BEATS), both sums into one unit (L 0–1) over a link each of depth 0 or 1, x forked to the muls or now and then read twice; JOBS, T, now and then 0, starts while busy, reader valids, output stalls, job_width 6 or 32 | `GroupModel`, the joined unit's input a beat when every link offers one; at each run's end every unit's firings and the joined unit's results in order, the same result of both rows a firing |
| `GroupHoldForkSpec` | atax's shape: a head into a middle unit (a wire or a buffer) into a bank of R = 2 or 4 rows over a held link of depth 1 or 2, the bank's own input or the head's first forked to it through a fork link of depth T_h·T_m to + 3; L, T fixed or from JOB_BEATS, ROWS 1 to R, JOBS, seeded banks, JOBS or T 0, starts while busy, reader valids, output stalls, job_width 6 or 32 | `GroupModel` with banks, held links and fork links, as snax-gvsoc's `snax_group_rule.py`: a held link taken at a row's first firing, the fork held while its ring is full and its consumer does not pop |
| `GroupHaloSpec` | a halo (D211) on a unit (L 0–1, II 1–2, T 1–2 fixed or from JOB_BEATS) fed by its reader (its first or second of two inputs) or by a producer (L 0–2) over a wire or a buffer of 1–2, now and then a sink after it over a wire or a buffer; H 1–3, JOBS 1–6, a JOBS or T 0, starts while busy, reader valids, output stalls, job_width 4 or 32 | `GroupModel` with halos, as snax-gvsoc's `snax_group_rule.py`: N + H loads a run counted against N, a fill load needing the source and no room, the flush's loads zero and no pop |
| `GroupHoldBeatsSpec` | a lane-wise unit (L 0, 1 or 4) with its second outer input held without a bank (D225), alone or into a fold (L 0–2, T ∈ {1, 2, 4, 8} fixed or from JOB_BEATS) over a wire or a buffer of 1–2; HOLD_BEATS H ∈ {2, 3, 4, 8} on its wire, back-to-back runs of random JOBS, gaps of either input, output stalls, job_width 4 or 32 | `GroupModel` with a unit's HOLD_BEATS: its held input needed and taken (its ready) where its firings mod H = 0 |
| `GroupFoldSpec` | chains of 1–3 units, half in a shuffled unit order, L ∈ {0, 1, 2}, T ∈ {1, 2, 3, 4, 8} fixed or from JOB_BEATS, depth ∈ {0, 1, 2}, back-to-back runs of random JOBS (held on the wires through a run), input valids, output stalls, job_width 4 or 32 | `GroupModel`'s done cycle, pushes and class: the nested counters (`GroupRule`'s rules) |
| `GroupRuleSettingsSpec` | chains of 1–3 units, L ∈ {0, 1, 2}, T fixed or from JOB_BEATS, depth ∈ {0, 1, 2}, JOBS and JOB_BEATS from {0, 1, 2, 3, 5} on their wires, held through a run, job_width 3, 8 or 32; JOBS 255 of T 255 at job_width 8 (a unit at L 0, one at L 1, a head counting over its consumer's T) | `GroupModel` cycle by cycle: the counters' shared `+ 1` at its top value, the empty run tested on the wires |
| `GroupDescSpec` | a chain listed out of order; bicg's two chains on a fork; gesummv's join, one chain, and its firing counts; atax's held link and fork link; a fork of links, two links into one input, a cycle, two chains no fork joins, a fork onto a fed unit, of one unit or of span 2, a link to no unit or on an outer input, an unfed input; a held link not a buffer into a bank, a fork link of depth 0, into its own fork or onto a fed input; a halo on a reader or a link, and one on no unit, a second, H 0, span 2, no outer input or no in-edge | the order, head, owner, outputs and chains, and SnaxGroupRule's reasons (`configure()`) |
| `AccCsrRandomSpec` | 1 to 3 groups of 0, 1 or 2 folds (a JOB_BEATS each), each unit with no scalar, a K1 of 8, 16 or 32 bits or K1_LO and K1_HI, job_width and busy_counter_width from 1 to 32; a shared set's PORT_MUX_SEL after the last group's CSRs or none; reads, writes and starts in and out of range, `rsp` and each start's ready, each group's busy and done pulse | the protocol in `AccCsr`'s docstring: a busy group's writes held until idle, JOBS and each JOB_BEATS on `settings`, each scalar's register on `scalars`, PORT_MUX_SEL never held, read back and on `portMuxSel` |
| `PortMuxSpec` | shared sets of 2 or 3 groups, 1 to 3 reader and 1 to 3 writer movers of 1 to 4 channels, users on some movers only and narrower than their mover; the select over all its values, data, valids and readies every cycle; and dot_v1_2's, mvt_v1_2_2's and ds_cnn_v1_1's sets; a run of n words (1 to 3 k, at stride 8 and 64 bytes) on a reader and a writer of 1 × 3 × k (k 3 and 11) beside a full-width user, with the program's nested strides and ENABLED_CHANNEL (D222) | the data-side mux as above (D169): every output each cycle, and every valid unchanged when the readies flip; for a run, AddressGenUnit's split (snax-gvsoc's `snax_agu.hpp`): word i read from i · t, a write changing exactly the run's words |
| `AccPeripheralsSpec` | 1 to 3 groups, BUSY_COUNTER of 1, 2, 3 or 8 bits, starts and busy runs of 0 to 20 cycles as a control unit gives them | cleared by the accepted start, + 1 per busy cycle, saturating: E − a after a run |
| `ShellScalarSpec` | axpy's shell at int32 and int64, k1 (and k2) from its CSRs: a random k per run written as `main.c` does, then START, random data | K1's offset and width (K1_LO and K1_HI at 64 bits); NumPy's `k1 * a + k2 * b` at the k last written |
| `ShellJoinSpec` | gesummv's one group with a plain add for its axpby (no CSR scalar), through the shell: int8, int16 or int32 at 64 bits a beat, the sums' links of depth 0 or 1, runs of M rows of T beats back to back, empty runs, data, streamer gaps and stalls (none on a seed's first wrapper) | each row's two dot products added at int32, two to a word; every reader's beats; BUSY_COUNTER `GroupModel`'s busy cycles without gaps or stalls |
| `ShellBroadcastSpec` | a seeded Mac's shell, `b` a broadcast input (D186) from its reader (junk above its lane) or through its slicer: types, lanes 1 to 8, JOBS and JOB_BEATS, data, streamer gaps and stalls | every lane takes `b`'s one lane; job j's lane l is seed + Σ a·b at the output's type |
| `CopiesRandomSpec` | a copied group (D217): 1 to 3 levels of 2 or 3 copies, 1, 2 or 4 lanes of int16, a SimdLanes add, sub or mul at latency 0 or pipelined over 1 or 4 stages (its registers on the control unit's `adv`, `GroupCtrl` running it at L 1 or 4) alone or into a TreeAccumulate (T 1–3) over a link of depth 0 or 1, each input's beat map drawn (shared levels, a broadcast, the distributed levels and the lanes in a random order), JOBS 1–4, input valids, output stalls; through `CopiedGroup` | each copy runs the datapath's model on the elements its beat map gives it; each push the model's beat, its copies' lanes at its map's elements |
| `CopiesSpecRefusalSpec` | forge/'s `matmul_v4` and `matmul_v3` read, then edited | their copy levels and beat maps; snax-forge's and snax-gvsoc's refusals in their words: a beat map missing, of the wrong length or without copies, an output shared by copies, a beat with a gap (`gen.beat`), a group not copied alike (`gen.group`), a halo on a copied unit (`gen.halo`) |
| `ShellRandomSpec` | per fixture: J, T, empty runs, data at its types, streamer gaps and stalls, polled or held starts; bicg_v3's rows and the two chains' T; atax_v4's ROWS, rows of A and JOBS; conv2d_int_v1's JOBS and taps (a seeded Mac, its a a sliced broadcast, linked into a requant) | the datapath models (bicg_v3's q = A p and s = Aᵀ r, both outputs; atax_v4's t = A x held a row and y = Aᵀ t; the conv's requant of seed + Σ a · b); STATUS and BUSY_COUNTER as C§10 states them |
| `FifoSlicerSpec`, `FifoPackerSpec` | types, words, lanes, data, input gaps, output stalls; the slicer into the packer; the slicer under random `enable` and `clear`, a reader early, a short last word then a clear, `enable` low mid-run; the packer's runs ended by `last`, a short word zero above, `clear` between runs | the element order of D142 (the docstrings); snax-gvsoc's `SnaxSlicer` (D180) and `SnaxPacker` (D174) |

The random specs run one test per seed of `Seeds` (scalatest names it "seed N"); `SNAX_FORGE_SEED=N pixi run -e hw chisel-test` runs only seed N. Each suite runs in a forked JVM of its own, a fork per CPU and at most 8 at a time (`build.sbt`), so the slowest suite (ShellRandomSpec) bounds the run.

Waveforms: `SNAX_FORGE_VCD=1 pixi run -e hw chisel-test` writes each test's to `hw/chisel/test_run_dir/<test name>/<module>.vcd`, e.g. vecadd's end to end at `test_run_dir/the_shell_wrapper_end_to_end_should_give_vecadds_goldens_and_its_counter/ShellHarness.vcd`.

Package root is `snax.forge`, matching `snax.streamer` / `snax.xdma` in snax_cluster.

Elaborated SystemVerilog goes to `out/hw/` (gitignored). RTL is never committed — the Scala is the source of truth here, as the SDFG is on the Python side.

## Tasks

| Command | Does |
|---|---|
| `pixi run -e hw chisel-compile` | compile Scala only |
| `pixi run -e hw chisel-test` | run the chiseltest specs (with the case folders above) |
| `pixi run -e hw chisel-gen` | elaborate everything to `out/hw/*.sv`; `-- --describe` prints the catalogue, `-- --spec accelerator.json` builds an accelerator, `-- --block NAME --params JSON --out DIR` one catalogue block alone |
| `pixi run -e hw chisel-fmt` | scalafmt in place |
| `pixi run -e hw chisel-check` | fail if unformatted (CI uses this) |
| `pixi run -e hw chisel-clean` | drop build trees, keep the Coursier cache |

## The datapaths

All are data and enables only, under their group's control unit (D147); `blocks.json` gives each one's ports, timing, register bits and pins.

- **SIMD (`SimdLanes`, vecadd's, relu's and axpy's; the MLP's requant, the image pipeline's gray, blur and threshold; the encoder's iexp, recip, qmul and rqadd).** A beat in, a beat out, L = `stages` (0 by default), II = 1, no pins but its scalars'; a typed ALU per lane. Two inputs (`streams` 2), or one with the constant `k` as every lane's second operand, baked in at `opType` (`streams` 1, the `b` port absent, the module named `..._k<k>`, `_km3` for -3), or from its pin `k` (`kCsr`, `_kr`); `k` is a `const` param, null at two streams, read from `accelerator.json` as a JSON number, so exact within ±2^53 (`Datapaths.const`). axpby (two inputs) is `k1 * a + k2 * b` at `opType` (`+ b` with no k2), each of `k1` and `k2` a `const` baked in (`_k13`) or its pin (`k1Csr`, `k2Csr`: the unit's `scalars`, its K1 or K2 CSR; `_k1r`), the module named `..._axpby` and its slots'. axpbypcz (three inputs, the port `c` at `streams` 3) is `(k1 * a + k2 * b + k3 * c) >> log2(d)`, each k baked, its pin (`k3Csr` too) or unset (the input itself, no multiplier); requant (one input) `min(max(a >> log2(d), lo), hi)`; threshold (one input) `hi` where `a - k + 1` at `opType` is at least 1, else 0, `k` baked or its pin. iexp (two inputs) is I-BERT's exp of a − b, `(p p + k3) >> z` for z = (b − a) // k1, p = −(b − a) + k1 z + k2 (k1, k2, k3 baked); recip (one input) `k // a` floored, 0 at a = 0, a restoring divider; qmul and rqadd (two inputs) `min(max(a * b >> log2(d), lo), hi)` and `min(max((a >> log2(d)) + b, lo), hi)`. axpbypcz's `d` and threshold's `hi` are baked; requant's, qmul's and rqadd's `d`, `lo` and `hi` are baked `const`s or their pins (`dCsr`, `loCsr`, `hiCsr`, D228: d's pin holds d and the lanes shift by its trailing zeros); the shift is arithmetic at a signed `opType` (NumPy's floor `//`), and the name ends in `_d<d>`, `_lo<lo>`, `_hi<hi>` (`_dr` from a pin). With `stages` S ≥ 1 (D227) the result goes through S registers per lane that advance on the pin `adv` (the control unit's: its pipeline's valid bits move on it), the name ending `_s<S>`; recip's sit inside its divider, its w iterations split w / S a stage (S must divide w), each boundary the remainder, the quotient bits so far, |a| and the signs' difference; every other op's on its output. The DC flow does not retime, so the stages of an op other than recip only delay it.
- **Folds (`TreeAccumulate`, `SerialAccumulate`, an accumulating `Mac`, `LaneAccumulate`).** T beats in, one result out (JOB_BEATS = T), L = 1: `TreeAccumulate` sums a beat's lanes in a tree, `SerialAccumulate` reads them one per cycle in place (span = lanes), `Mac` keeps a lane-wise product sum, `LaneAccumulate` a lane-wise sum of its input (pins `fire` and `first`, s ← first ? a : s + a at the output type; rowsum 2's W rows on W lanes, a column a beat). A fold is a chaining barrier: no output exists until its last input is in. `TreeAccumulate`, `SerialAccumulate` and `Mac` may be seeded (D163 · D187): a `seed` port, the output's lanes, read on a job's first beat. `TreeAccumulate` and `SerialAccumulate` fold with `op` add or max (a row's max: the larger by the output type's signedness; the module named `..._max`).
- **`LinkBuffer`.** A link of depth D ≥ 1 between two units of a group: a ring of D beats, loaded by the producer and read by the consumer.
- **`HaloLink`.** One stream as T windows of a row shifted by 0 … T − 1 elements (D206): H = ⌈(T − 1)/W⌉ beats held, the taps wires from them and the input, L = 0, pin `load`. A design's halo (`halos`, D211) is `<tag>_<name>_halo` in `<tag>_datapath`, its input the first tap's reader (or slicer) or link, zeros in the flush; its group's control loads it N + H times a run: H fill loads, a load per firing, H flush loads (`GroupRule`).

dot and matvec are compositions of these, one group of linked units each (dot 2–6, matvec 4–6).

## Conventions

- **Random tests for every module.** Each Chisel module gets a seeded random spec against a Scala model (Tests above): not necessarily comprehensive, but its function under random data and random stalls.
- **Elastic at the wrapper.** Every outer port of `<tag>_shell_wrapper` is a valid/ready handshake, which the group's control unit answers; the datapaths take enables, not handshakes. Because the SDFG has already fixed allocation, schedule and binding, latency balancing is the only residual problem, and ready/valid turns it from a correctness obligation into a throughput knob. A group may stall; it may never produce a wrong answer because it stalled.
- **`valid` never depends on `ready`.** `ready` may depend on other channels' `valid` (that is how a join works). The reverse deadlocks. `GroupCtrlSpec` checks it every cycle, for every group it draws.
- **No internal storage, no control in a datapath.** Datapaths see data in flight only; address generation and buffering belong to the streamer, and valid, ready and counting to the group's control unit. Reduction accumulators are the sanctioned exception to storage — they hold a scalar, not a tile.
- **Typed lanes, a `UInt` ALU.** A block's ports are lanes of NumPy's types (`IntType`: `SInt` signed, `UInt` unsigned), fixed at elaboration. Each operand is extended to the op type by its own signedness, the op runs on `UInt` bits at that width (two's complement wraps alike; min and max compare by the op type's signedness), and the result is extended or wrapped into the output type (D143).
- **Width and lane count come from the caller** (`accelerator.json` through the catalogue's fill rule), never from a default. The defaults in these constructors exist so the specs can run standalone.

## Not here yet

A skid buffer and lane replication.
