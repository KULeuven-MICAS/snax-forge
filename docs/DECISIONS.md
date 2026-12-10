# SNAX-FORGE Decisions

Why SNAX-FORGE is built the way it is: one entry per live decision, in its current form. What the system is lives in `docs/ARCHITECTURE.md`, the artefacts' fields in `docs/CONTRACTS.md`, open work in `docs/STATUS.md`.

Rules (D117):

- An entry is a choice with a real alternative that someone may want to reverse: direction, ownership, the interfaces between components, the order of work. Implementation details live in the module's docstring and its tests.
- An entry says what was decided, why, and where the detail lives, in a few short bullets; an edge case only when there is one. A change is written into the entry, not chained after it.
- Entries merged into one keep all their numbers in its heading, so a cite of any of them still finds it. A number is never changed or reused; the text of a removed entry is in git history.
- A new decision gets the next free number, under the area it belongs to. Next free number: **D236**.

Numbers retired, never reused: D1–D7, D9–D11, D13–D18, D20–D25, D27, D29–D45, D47–D50, D53, D54, D56, D58–D63, D65–D67, D69, D74, D76–D78, D80, D81, D83, D88–D97, D100, D101, D103, D104, D106, D107, D109, D110, D114, D115, D119, D124, D127, D128, D132, D133, D138–D141, D151, D156, D159, D160, D181, D212–D214.

## Scope

### D51 · D52 — The user owns the accelerator; everything around it is the model

- **Decided:** the user describes the accelerator through its BRM (lanes, rates, latency, II, op); everything around it (cores, DMA, streamers, crossbar, memory) is the model of the SNAX platform. One accelerator can be swapped for its RTL in a cosim (M10); the whole cluster is checked by one program on SNAX-GVSoC and on snax_cluster's RTL (D123).
- **Why:** the user knows their block; the platform is shared and must be right for everyone, trusted as far as the RTL comparison shows.
- **Where:** ARCHITECTURE section 4.

### D116 — SNAX-GVSoC is the model

- **Decided:** the model is SNAX-GVSoC, a GVSoC model of the SNAX cluster in which a Snitch core runs the real program.
- **Why:** control cost (the core configuring, starting and polling) is measured, not declared, and the model is checked against snax_cluster's RTL by one ELF on both (D123).
- **Where:** ARCHITECTURE, "SNAX-GVSoC"; the snax-gvsoc repository.

### D19 · D8 — Text artefacts, extended by registration

- **Decided:** every artefact is text that people and LLMs read alike. Everything is extended by registration (node kinds, transforms, checks, passes, accelerator kinds and ops, the generator's blocks) and namespaced attrs, never by editing core classes.
- **Why:** an LLM can read and write every step, and a new kind of block or transform touches no core code.
- **Where:** the registries in each package; CLAUDE.md's principles.

### D113 · D173 — Kernels: NPBench's structure, integers first

- **Decided:** kernels keep NPBench's DaCe structure, a dtype per container so one kernel may mix them, at PolyBench's MINI and SMALL sizes. `int64` is the kernels' own type; `int8` in with `int32` accumulate, `int16` and `int32` are type presets of one source (`--set types=i8|i16|i32`), exact products by the kernel's own cast (D143 · D175). The paper's experiments run int8; floats come later.
- **Why:** an integer check is exact; narrow data makes streams, crossbar and banks cost what a real design's would.
- **Where:** `kernels/README.md`, PAPER section 6.1.

### D111 · D130 — A bundle for snax_cluster, one wrapper contract

- **Decided:** per design point snax-forge writes a bundle for snax_cluster (the accelerator's RTL with its shell wrapper and file list, the cluster and streamer hjson, the program) and the same hjson and headers for SNAX-GVSoC. A generated accelerator carries its own CSR manager and its CSRs per group. Python checks `accelerator.json` against the datapath catalogue; Scala only builds.
- **Why:** SNAX's generators build the rest of the cluster from one hjson, so snax_cluster sees only the bundle.
- **Where:** CONTRACTS, "Bundle" and "Accelerator RTL spec".

### D118 · D126 — One image, a pinned copy of snax_cluster's software

- **Decided:** one development image, `ghcr.io/kuleuven-micas/snax-forge:main` from `container/`, holds the tools for snax-forge, snax-gvsoc and the programs; each repository keeps its own environment. snax-gvsoc builds programs from a pinned copy of snax_cluster's software in `sw/`, refreshed by `make sync-snax-cluster` (its diff is the check).
- **Why:** the same tools everywhere, and only the RTL needs a snax_cluster checkout.
- **Where:** `container/Dockerfile`; snax-gvsoc's `sw/README.md`.

### D98 · D171 — Tests check runs loosely; tutorials test their numbers

- **Decided:** a test on a SNAX-GVSoC run checks what the program computes exactly (exit 0, no data error, firings, beats, words, bytes) and timing loosely: each counter within 10 % of the estimate's expected BUSY_COUNTER beyond its fill (D155), no window pinned. The tutorials in `examples/` test every number they state, cycles loosely; untested walk-throughs were dropped, since their numbers went stale.
- **Why:** program or platform changes move cycles without breaking anything; exact numbers go to run notes and STATUS's "The local RTL check", and a counter beyond 10 % is investigated before any number changes.
- **Where:** `tests/flow/helpers.py` (`sound`, `near`); `examples/`.

## Graph and reference

### D71 — `.snaxdfg`, SNAX-DFG's own format

- **Decided:** a JSON format with SDFG's concepts and one expression grammar (`expr.py`) shared with the BRM. MatMul and Transpose are first expanded into dot's shape. Importers derive, decide nothing and name what they lack; streamers appear only at lowering.
- **Why:** one small format the sandbox, the design step and an LLM all read, without DaCe's library nodes.
- **Where:** CONTRACTS, "SNAX-DFG".

### D102 — A reduction is a map

- **Decided:** a reduction is a map whose tasklet writes through a memlet with a `reduce` (an associative op, and its identity or a seed, D163). `bind` folds every lane of an output without the spatial variable into one.
- **Why:** import, split and bind treat it as any map.
- **Where:** CONTRACTS, "SNAX-DFG".

### D162 — Loop variables are named by dimension, piece and tag

- **Decided:** a map over `0:X` is named `lower(X)` at import, else it keeps DaCe's name; a split dimension's pieces are numbered outer to inner (`n_1`, `n_2`), a tag adds `_t`, `_s` or `_tile`. The name is derived from `loop.dim` and `loop.piece` after every step, never typed; map ids do not change.
- **Why:** a variable says which dimension it runs over and how, and recipes keep working.
- **Where:** CONTRACTS, "SNAX-DFG" and "Recipe".

### D182 · D164 — A read across the loop order: a mark or a copy

- **Decided:** a read across the loop order (mvt's `A[m, n]` under loops (n, m)) is served by `mark_transpose`, an annotation on the reader, LOWER deriving the strides, refused for an element narrower than the bank word; or by `data_transpose`, a `transpose` node that copies the container transposed into a new L1 container, by the DMA, one element a burst, priced at the DMA's measured rate and by its L1 accesses (D184). Rank 2 only; the core as the copier is open item 143.
- **Why:** the mark is what a recipe's match reads; an int8 matrix cannot be read across by strides, and an explicit node keeps the reference check exact (D28 · D79).
- **Where:** CONTRACTS, "SNAX-DFG", "Recipe" and "Task list"; `sandbox/transpose.py`, `lower/derive.py`.

### D28 · D79 — The reference executor is exact

- **Decided:** the reference executor runs any `.snaxdfg` in NumPy, accelerated nodes through their BRM's function; every sandbox step and every run is compared with it. Reductions are exact: integers first, a float reduction in the accumulation order its BRM defines.
- **Why:** the check against the executor stays exact and DaCe's CPU reference is not needed.
- **Where:** `dfg/execute.py`.

### D199 · D209 — Full-range data, by choice, within a kernel's ranges

- **Decided:** `--set design.data=full` draws every input uniform over its integer dtype, or over the range a kernel's `KernelSpec.ranges` gives it, from the flow's seed; the default `kernel` keeps `make_inputs`' own values. The design point holds the choice, so the flow, `forge` and the bundles agree. Sums and products wrap as NumPy's (D143), on the reference, SNAX-GVSoC and the RTL alike.
- **Why:** gate-level energy depends on the data, and the cost tables were measured on full-range inputs; a range keeps a bias over the whole int32 range from pinning every requantized activation at 0 or 127 (`mlp_int`'s biases are ±2¹⁵). A default left as it was keeps every fixture byte for byte.
- **Where:** `dfg/reference.py` (`full_range`), `sdfg/spec.py`; CONTRACTS, "Memory plan and design point".

### D208 — Constant weights stored in the layout their form reads

- **Decided:** a kernel's constant matrix is stored in the layout its form reads along rows: (out, in) with `w @ a` for the row form, (in, out) with `w.T @ a` for the column form. A layout another set needs is a kernel of its own with the same inputs, transposed (`mlp_int`, `mlp_int_col3`).
- **Why:** the weights are constants, so their layout costs nothing at run time, while int8 cannot be read across the loop order and a `data_transpose` of a 256 × 256 layer takes about 175k cycles against its 8k of multiply-adds.
- **Where:** `kernels/dl/README.md`.

### D228 — A right shift by a value

- **Decided:** the expression grammar takes `a >> b` beside `+ - * //`: a floor, not affine, its range from `bounds`; a constant shift stays written `// 2**s`. The importer reads DaCe's sympy text in the grammar's terms (`L**2` as `L * L`, `floor(D/4)` as `D // 4`).
- **Why:** I-BERT's exp shifts by a value the data gives; `**` and a power table would widen the grammar for one use (Ryan, 4 Dec).
- **Where:** `expr.py`, `dfg/import_sdfg.py` (`_from_sympy`); CONTRACTS, "SNAX-DFG".

## BRMs and blocks

### D68 · D70 · D129 — A BRM is a hand-written JSON file

- **Decided:** a BRM has a shared part (an interface with a rate per port and a `when` naming the design params a port exists at; function, dataflow, pattern) and implementations (source, supports, timing, binding); its timing is the user's numbers (D51). A port's dataflow is a nest in a registered notation, `affine` or `stream`. A `binding` names its datapath: one Chisel module, one `blocks.json` entry, one SNAX-GVSoC class.
- **Why:** reductions and SIMD blocks share one interface; a new block is one of each of the three, and the user's numbers stay theirs.
- **Where:** CONTRACTS, "Block runtime model" and "Accelerator RTL spec".

### D82 — A BRM says what one lane computes

- **Decided:** a BRM gives one lane's `function.code`, or a table of codes each fixing design params and naming scalar slots (`simd`'s per `op`), matched with `+`, `*`, `min` and `max` commuting. `bind` checks the tasklet, or the one a fused map's tasklets compose to, against it; `unbind` and `join_map` take it back.
- **Why:** one block serves several ops, and binding is checked, not trusted.
- **Where:** CONTRACTS, "Block runtime model".

### D143 · D175 · D203 — Arithmetic follows NumPy; types follow the program

- **Decided:** each op runs at its operands' result type, signedness from each port's container, then extends or wraps into its target. A kernel's cast is a type: the importer folds DaCe's convert map into its consumer as a value cast setting `opType`. A fold runs at NumPy's type, a literal is weak (NEP 50). An output is as wide as every input, except a SIMD body whose values all fit a narrower output by `expr.bounds` (requant's clamp into int8); a narrowing `astype` of a computed value stays its own nest, so the narrow value is what goes through memory.
- **Why:** model, RTL and reference compute the same bits, and the program alone gives the types; the datapaths only extend, and an output too narrow for its values is still refused.
- **Where:** `brm/dtypes.py`, `expr.py` (`bounds`); CONTRACTS, "SNAX-DFG" and "Block runtime model"; snax-gvsoc's `snax/snax_types.hpp`.

### D149 — Blocks with variants, not chains

- **Decided:** the MAC is one block with design-time variants, not vmul into a lane accumulator. The lane accumulator is its own block, `LaneAccumulate`; the one-lane vsum is `SerialAccumulate`; a buffer is `LinkBuffer`, not a FIFO.
- **Why:** each block is the one the RTL has, so the cost of each is measured alone.
- **Where:** CONTRACTS, "Accelerator RTL spec"; `hw/chisel/`.

### D207 — A narrow multiplier, as an option

- **Decided:** `Mac` and `SimdLanes` take a design-time `narrowMul`: each product is made at its operands' widths, then extended to `opType`, where it fits there; off by default (`--set design.narrow_mul=true`). Whether it becomes the default is open item 134.
- **Why:** HLS tools narrow a product themselves, and at int8 the default's 32 × 32 multipliers cost area that is not the engine's structure; off by default, the char tables and the cluster's synthesis stay as measured. The product is the same bits, so the BRMs, the estimate and SNAX-GVSoC see no change.
- **Where:** `hw/chisel/` (`Mac`, `SimdLanes`); CONTRACTS, "Accelerator RTL spec".

### D163 · D187 · D221 · D226 — A fold's seed is a port, broadcast or held

- **Decided:** a fold's result read only by an elementwise nest of the same op (mvt's x₁ + A y₁, a layer's W a + b) is folded in as the fold's seed by `fuse_seed`: a per-job port read on a job's first firing, with its output's lanes; only `TreeAccumulate`, `SerialAccumulate` and `Mac` take one. A seed read under fewer of the output's loops (a conv's bias per channel) is a broadcast seed, its streamer at stride 0 over the loops it skips (D221). `hold_seed` holds one instead: read once per load in parts of a few words a beat, kept in a register for every SEED_JOBS jobs (a R/W CSR), so it stops taking a full beat's streamer every fold (D226).
- **Why:** no vecadd after the fold and no "init" port on every block. A conv's bias through L1 would cost each layer's sums a pass; held, keyword spotting's conv drops from 49 crossbar inputs to 21 at the same cycles but 8.
- **Where:** CONTRACTS, "Block runtime model", "Recipe", "Task list" and "Accelerator RTL spec"; `sandbox/seed.py`, `sandbox/hold.py`.

### D186 — A broadcast input: one lane given to all

- **Decided:** an input of a lane-wise datapath whose memlet lacks the spatial variable is read as one lane a beat and wired to all W lanes. `bind` derives it from the memlet and refuses it where lanes do not compute alone, or on a linked port (but a held one, D197), seed or output. Priced as wires.
- **Why:** the column form reads y₂[i] once a beat for all lanes; a W-lane stream would cost W times the reads.
- **Where:** `design/streamers.py` (`is_broadcast`); CONTRACTS, "Accelerator RTL spec".

### D229 — A pipelined SIMD option is its own implementation

- **Decided:** a `simd` op whose datapath needs pipeline stages (`recip`, a divider) is bound through its own implementation, `chisel_pipelined`, which passes `SimdLanes` its depth `stages` and gives it as the unit's latency; every other op stays on `chisel_tiled_spatial` at latency 0. `recip` takes 8 stages, the fewest that close the paper's 2.5 ns clock (snax-forge-experiments X132), at II 1.
- **Why:** a design param `stages` would land in every bound `simd`'s params and every recipe's output; a second implementation keeps the existing ones as they were (Ryan, 4 Dec).
- **Where:** `brm/library/simd.json`, `gen/blocks.py`; CONTRACTS, "Block runtime model".

## Sandbox and recipes

### D72 — Decisions are made by hand, as recipes

- **Decided:** decisions are made in SNAX-SANDBOX: registered transforms applied in order from a recipe, each step checked by the reference executor. A sweep is one recipe with a parameter; automated search writes recipes. A transform may give `site(g, selected)`, the test of where it applies, which the editor marks.
- **Why:** DSE decides, LOWER derives: every decision is a readable, replayable step.
- **Where:** CONTRACTS, "Recipe"; `sandbox/`.

### D73 · D150 — The mapping is spelled step by step

- **Decided:** `split` only splits; `tag_map` tags `tile`, `temporal` or `spatial`; `split_reduce`, `fuse_map`, `fuse_seed`, `interchange_map` and `link` each do one thing, each with its inverse. `bind` reads design params off the graph (W from the spatial bound) and refuses with the fix. `split_map` still splits and tags at once for the older recipes.
- **Why:** each choice is made once, in its own step, and undone the same way.
- **Where:** CONTRACTS, "Recipe".

### D161 · D230 — A scalar or a literal is read from a CSR, or baked

- **Decided:** a kernel's scalar argument binds to a slot read at run time from an R/W CSR, so one ELF serves any value; `bake_scalar` bakes it into the hardware instead. `bind`'s `csr` puts a literal slot of the matched code into a CSR as well, LOWER writing each node's own literal per task, so binds that differ only in those literals share one unit (D165): `requant`, `qmul` and `rqadd` take d, lo and hi so.
- **Why:** both variants are recipes with the same steps; the encoder's tails differ only in their constants, and one shared requant serves them all with the constants in registers (Ryan, 4 Dec).
- **Where:** CONTRACTS, "Block runtime model", "Recipe" and "Accelerator RTL spec"; `sandbox/transforms.py` (`_bind_csrs`).

### D165 · D232 — Two nests on one set of hardware, or on a chain's prefix

- **Decided:** two nests run on one set of hardware by binding them to one instance, chosen in `bind`'s form or by `share` for a linked group; LOWER runs the group once per nest on the same streamers, and the estimate counts the area once. `share` also takes a group that matches the first units of another group's chain when every unit after them has an identity setting by its CSRs (today a requant with d, lo and hi by CSR): LOWER sets them to identity for its tasks, and its output goes out through the chain's sink writer.
- **Why:** reuse of hardware is a mapping choice, not a new block; passing through a requant at identity costs its firings only, where a bypass mux would need a second wide writer (Ryan, 6 Dec).
- **Where:** CONTRACTS, "SNAX-DFG", "Recipe" and "Task list"; `sandbox/share.py`.

### D166 — A recipe is the unit of reuse

- **Decided:** a recipe applies another on a region of its graph matching the other's kernel (`apply_recipe`), so matvec is dot's variant on each row and mvt is matvec's on each half. The user lifts a kernel's regions as blocks by hand (`lift`); no search applies recipes unasked.
- **Why:** a larger kernel is built from the smaller ones' recipes, and the user stays in charge of what is reused.
- **Where:** CONTRACTS, "Recipe"; `sandbox/blocks.py`.

### D188 — A recipe is named by version, and says what it builds

- **Decided:** a checked-in recipe's `name` is `<kernel>_v<N>` plus `_<k>` per change from its parent, never renumbered; its `id` says what it builds in a fixed vocabulary, its `description` the same in one to three sentences. `recipes/custom/` is free of the rule.
- **Why:** a version keeps names short and stable, the id carries the meaning.
- **Where:** `recipes/README.md`; CONTRACTS, "Recipe".

### D198 — A scale moves past the sum it feeds, as a recipe step

- **Decided:** `factor_out` rewrites a scale by a kernel scalar whose only reader is a product summed by one fold, $\sum_j (k\thinspace a_j)\thinspace x_j \to k \sum_j a_j x_j$, landing the scale in the sum's reader. The kernel stays as NPBench writes it; the reorder is the designer's step, integers only, checked by the reference.
- **Why:** gesummv's `(alpha A) x` scales N² elements and keeps αA in L1; after the step it scales N sums and its halves are matvecs `lift` finds.
- **Where:** `sandbox/factor.py`; CONTRACTS, "Recipe".

## Accelerators

### D112 · D145 · D146 · D148 — An accelerator is groups of linked units, described once

- **Decided:** a bound graph nests accelerator ⊃ groups ⊃ units and links. A group is a stand-alone accelerator with its own START, JOBS, STATUS, BUSY_COUNTER and control unit; links of a depth (0 a wire, ≥ 1 a buffer) join its units into chains, streamers on outer ports only. `link` merges groups, `encapsulate` puts groups in one accelerator. One `accelerator.json` feeds Emit, the catalogue check and SNAX-GVSoC. Links between accelerators are parked (open item 53).
- **Why:** a composition is one accelerator with one register window and wrapper, groups run apart, and model and RTL cannot be configured apart.
- **Where:** CONTRACTS, "SNAX-DFG" and "Accelerator RTL spec".

### D147 · D152 · D153 · D168 — Datapath, control and CSRs each hold their own

- **Decided:** every block is a datapath of data and enables only, under one generated control unit per group. `<tag>_csr` holds what the core writes and reads, a write to a busy group's settings held until idle; `<tag>_ctrl` holds what a firing changes and every firing test, reading settings live; `<tag>_peripherals` holds BUSY_COUNTER, left out of every figure.
- **Why:** control is written once for model and RTL, and `<tag>_ctrl` plus `<tag>_datapath` compare with a whole HLS block.
- **Where:** CONTRACTS, "Accelerator RTL spec"; `GroupRule.scala`.

### D189 · D196 · D215 — Chains fork a read and join links

- **Decided:** chains whose heads read one container with the same beats share one reader by `fork_read`, a beat taken only when every head fires; they form one group, each chain with its own JOBS and output. A fork's branch to a unit down a chain goes through a ring `LinkBuffer` of depth D, refused below the folds' T between the fork and that unit (D196). A unit may take several links, firing when every link offers a beat, so a chain is a tree into one sink (D215); a join behind a fork whose branches would never end is refused, its fix a buffer of depth 1.
- **Why:** one pass over A reads it once for both halves (bicg, mvt, atax); the buffer holds the beats atax's bank needs after its row's sum, instead of a second read; a join takes gesummv's two row sums into one axpby at one lane without a round trip through L1.
- **Where:** `sandbox/compose.py`, `design/streamers.py`; CONTRACTS, "SNAX-DFG", "Recipe", "Task list" and "Accelerator RTL spec"; snax-gvsoc's `snax/snax_group_rule.py`.

### D190 · D197 · D227 — A held input: read once, kept while it applies

- **Decided:** an input whose memlet uses none of some innermost firing loops is read once for them and kept in a register of its element's width. On a banked unit it is taken on a row's first firing (D190), and may come over a link instead of a streamer (D197). On a lane-wise unit without a bank it is a broadcast held for H firings, H a per-task CSR `HOLD_BEATS`, one H for all of a unit's held inputs (D227). A unit holds by a bank or by HOLD_BEATS, not both.
- **Why:** bicg's r[i], atax's t[i] and the softmax's row max are one value a row; read every beat they cost the reads and the slicer's pops, and holding keeps a row's beats in order so the exp can feed the row sum over a link.
- **Where:** `design/streamers.py` (`is_held`, `hold_loops`), `design/check.py` (`connect.hold`); CONTRACTS, "Task list" and "Accelerator RTL spec"; snax-gvsoc's `snax/snax_group_rule.py`.

### D191 · D193 · D194 · D192 — A fold's bank, seeded or carried

- **Decided:** a `Mac` may keep R rows of W sums in registers, one row a firing in turn, a `ROWS` CSR setting the rows a pass uses; `bind` offers it where the output's index changes along loops inside its sum loop. Its price is the rows-1 entry plus the `bank` forms in the block table (D193). It may be seeded, its seed read on a job's first R firings (D194). An output wider than R · W is cut into strips; a fold revisited by a later strip is carried through L1 by `carry_seed`, its first visit given 0 for the first `CARRY` jobs (D192).
- **Why:** bicg's one pass reads A along its rows, so s's sums stay unfinished until the last row; keeping them costs flops, not R datapaths, and mvt's x₂ starts from its seed without a `vadd`. A bank as memory is open item 158.
- **Where:** `brm/function.py`, `design/streamers.py` (`bank_loops`), `char/__init__.py` (`_banked`), `sandbox/seed.py`; CONTRACTS, "Block runtime model", "Cost model" and "Accelerator RTL spec".

### D217 · D220 — Spatial maps outside the lanes are copies

- **Decided:** the innermost spatial map around a bound tasklet is its unit's lanes, or the innermost `lane_maps` of them, lane k their row-major index (a 3 × 3 window's taps, D220); every spatial map just outside is a level of copies of the whole unit, firing in lockstep under one control unit; every map further out is temporal. A port whose memlet uses a copy variable is distributed, a beat per copy, else shared; a port's beat spans its lanes and distributed copies, routed by wires, and `connect.pack` refuses a run that does not fill whole words. The estimate prices a unit, its buffers and its slicers per copy.
- **Why:** a 2-D array is copies of the 1-D forms tier A built, chosen in the recipe by which loops run in space (Ryan, 1 Dec); the depthwise's 9-tap sum cannot be one map, and a reduction across copies is refused.
- **Where:** `sandbox/transforms.py` (`bind`), `design/streamers.py` (`copy_loops`, `port_shape`, `beat_map`), `design/check.py` (`connect.pack`); CONTRACTS, "Recipe" and "Accelerator RTL spec".

### D206 · D211 — A halo link: one stream as a row's shifted windows

- **Decided:** a halo link gives one stream's beat to a unit's T inputs as windows shifted by 0 … T − 1 elements, holding ⌈(T − 1)/W⌉ beats, its taps wires. `halo_read` puts it on the T ports that read one container at those shifts; one stream gives the first tap's beats (a streamer or a link). It fills once at START and flushes its last H windows itself, so the source gives exactly the unit's beats.
- **Why:** a row's neighbours start mid-word and a packed stream starts on a word, so three shifted streams cannot read them; flushing keeps a linked producer from firing on pad rows (Ryan, 30 Nov). A 3 × 3 window needs line buffers (open item 180).
- **Where:** `sandbox/halo.py`, `datapath/HaloLink.scala`, SNAX-GVSoC's `SnaxHaloLink`; CONTRACTS, "Recipe", "Task list" and "Accelerator RTL spec".

### D157 — A design's accelerators are streamer sets of one entry

- **Decided:** a design's accelerators are streamer sets in one snax_cluster entry, `snax_forge_<design>`, each with its own streamer, START and CSRs behind `snax_csr_range_demux`.
- **Why:** not entries behind `snax_acc_mux_demux`, whose 0x7C6 select can misroute a delayed write, nor address windows (open item 108).
- **Where:** CONTRACTS, "Generated hjson files" and "Accelerator RTL spec".

## Design

### D84 · D131 · D170 — The platform is its own file

- **Decided:** the platform is a file in `platforms/`, paired with the bound graph by the design step; cluster parameters and FIFO depths are design knobs, temporal loops come from the graph. The base cluster has one accelerator entry and one Snitch core driving DMA and accelerator.
- **Why:** graph or platform change alone; a second core only idled at barriers, still clocked.
- **Where:** CONTRACTS, "Platform".

### D85 — Design checks name every problem and its fix

- **Decided:** the design checks report every problem, each with its fix, before anything is written. A limit of the model's cluster is a platform field, such as the crossbar's inputs (`l1.max_xbar_inputs`, 128, SNAX's crossbar RTL) with a note above `l1.warn_xbar_inputs`; SNAX-GVSoC's crossbar takes up to 256, so a point may raise the limit by `--set` to see a design past SNAX's own, checked model against model only.
- **Why:** a design is refused before a run would assert, and a note marks costs extrapolated beyond the tables.
- **Where:** CONTRACTS, "Platform" and "Design checks".

### D12 · D142 · D169 · D174 · D180 · D222 · D225 — Streamers: one per port, packed and sliced words, shared movers

- **Decided:** one streamer per accelerator port; a bank word packs 64 / b elements, little-endian. An input whose W fills whole words is wire-sliced on channels, one with fewer lanes is sliced from one word by a slicer; an output is wired or packed. `share_ports` puts several users on one mover set by `PORT_MUX_SEL`, a user of another shape laid on the mover as a run of words switched on by `ENABLED_CHANNEL` (D222), an unselected reader given zeros (D225).
- **Why:** the streamer matches snax_cluster's, the slicer is safe in any start order, and shared movers save crossbar inputs (keyword spotting's five layer types 102 → 56); without the zeros every unit on a shared mover computed on every group's beats, which at gate level cost energy that sharing was meant to save.
- **Where:** `design/streamers.py` (`mover_bounds`, `shared_movers`); `FifoSlicer`, `FifoPacker`, `PortMux`; CONTRACTS, "Platform" and "Accelerator RTL spec".

### D231 — A port's element type may differ per task

- **Decided:** an instance's port may take containers of several element types over its tasks, all signed or all unsigned: the unit is built at the widest, a narrower input extended into the lanes, a narrower output taking each lane's low bytes, the streamer sized for the widest and a narrower task switching on its first channels. A per-task CSR `<UNIT>_<PORT>_TYPE` picks the type's beat map; a port of one type is as before. `connect.dtype` refuses the rest.
- **Why:** E V is the transformer layer's only int16 product; one array that takes it costs the wider multipliers and a mux per port, a second array as much area plus 32 to 56 crossbar inputs (Ryan, 6 Dec).
- **Where:** `design/check.py` (`connect.dtype`), `design/streamers.py` (`port_types`); CONTRACTS, "Accelerator RTL spec", "Task list" and "Design checks".

### D86 · D105 · D144 — Memory: planned by passes, chained through L1, padded in the data

- **Decided:** the memory plan comes from registered residency, layout and placement passes, contiguous by default, with pins, each chosen by `--set`, never a recipe. A reader in L1 waits on its container's writer. Padding is in the data: a split dimension pads to a multiple of W, a container to whole DMA beats, with zero or the fold's identity; a fold reading a tail another unit wrote is refused unless the producer yields the identity on pads (open item 106).
- **Why:** each pass is one choice; the only wait between accelerators is a real dependence; masks would cost hardware in every block.
- **Where:** CONTRACTS, "Memory plan and design point"; `design/memory.py`, `lower/layout.py`, `dfg/pad.py`.

### D218 · D219 · D234 — Layouts against bank conflicts: tiled, interleaved, staggered

- **Decided:** three layout passes beside `padded_rows` (D86), each by `--set memory.passes.layout=`: `tiled` stores a container in the block a beat takes when every node touching it takes the same block (GeMMX's layout, the same in L2 and L1, D218); `interleaved` puts a node's tiled inputs' tiles in each other's gaps, the DMA moving them by 2-D copies (D219); `staggered` gives each container's rows the pitch that brings its worst beat to the fewest words a bank (D234).
- **Why:** a row-major 8 × 8 tile meets itself 2- to 8-way in the banks; tiled, A's and B's tiles still share a bank group in a quarter of the firings, which interleaving ends at the cost of slow 2-D copies (open item 196); the transformer's int32 C block needs a row pitch, not tiles, since its readers take it a row at a time.
- **Where:** `design/memory.py` (`tiled_layout`, `interleaved_layout`, `staggered_layout`), `lower/layout.py`; CONTRACTS, "Memory plan and design point".

### D233 — A placement that reuses a dead container's bytes

- **Decided:** a placement pass, `reuse` (`--set memory.passes.placement=reuse`), gives a container the bytes of one it shares no program step with, in the order of their first steps; LOWER makes the first task on such bytes wait for every task on the container it takes them from.
- **Why:** with every container apart, the transformer layer's T1 needs 179 KiB of a 128 KiB L1, though only a few of its containers live at once. Opt-in, so every other plan stays as it is.
- **Where:** `design/memory.py` (`lifetimes`, `reuse_placement`), `design/check.py` (`memory.overlap`); CONTRACTS, "Memory plan and design point", "Design checks" and "Task list".

### D87 — The design point is LOWER's only input

- **Decided:** `design_point.json` holds the bound graph, the platform, the resolved streamers and the memory plan; it is checked again on load and is SNAX-LOWER's and the generator's only input.
- **Why:** what was decided is one file, and LOWER derives without deciding.
- **Where:** CONTRACTS, "Memory plan and design point".

## Lower and program

### D64 · D75 · D158 · D179 · D183 — The task list is derived; its schedule says what overlaps

- **Decided:** the task list is derived: per accelerated node `configure`, `start` and `sync`, loads and stores from the memory plan, `after` for data dependences only, one wait per component. Schedules (`--set design.schedule=`): `serial` (default) syncs on the previous accelerator before each start and configures before that sync; `sequential` syncs right after every start; `pipeline` drops the serial sync; `pipeline_compute` also gathers starts waiting only on loads. A group never runs two tasks at once.
- **Why:** lowering adds only needed waits. Serial $c_1 + r_1 + r_2$, pipeline $c_1 + \max(r_1, c_2 + r_2)$, pipeline_compute $c_1 + c_2 + \max(r_1, r_2)$; sequential gives each step its own cycles.
- **Where:** CONTRACTS, "Task list" and "Estimate"; `lower/derive.py`, `estimate/schedule.py`.

### D135 · D202 — The task list becomes C on snRuntime, with a quiet build for power

- **Decided:** one program per design point: each step on the core owning its component, the waits as polls, two `mcycle` reads bounding the window. The quiet build (`-DFORGE_QUIET`) prints nothing and marks each section in CSR `0x7c5`, waiting on every start; a pipelined program's keeps the default build's waits and marks one section, the program window (D202). The default build is unchanged.
- **Why:** RTL and model run the same program; the quiet sections serve power, and a quiet build that waited on every start would run a pipelined program serially.
- **Where:** CONTRACTS, "Generated hjson files"; `lower/c.py`.

## SNAX-GVSoC

### D120 · D121 · D122 · D125 — SNAX-GVSoC follows the RTL, by measurement

- **Decided:** the Snitch core sends CSRs 0x3C0 to 0x5FF as 32-bit IO requests to an accelerator component per core. GVSoC's iDMA model is kept and fitted to snax_cluster's iDMA by measurement. The crossbar takes the SNAX ports, cores and AXI, numbered as on the RTL, with its sparse arbiter copied and checked in Verilator. Loads follow the RTL: one integer load in flight. Fetch keeps GVSoC's cache (open item 65).
- **Why:** reuse GVSoC's models where they fit and copy the RTL where cycles depend on it, each checked.
- **Where:** ARCHITECTURE, "SNAX-GVSoC"; snax-gvsoc's `docs/notes/NOTES.md`.

### D134 — Three files are the contract with SNAX-GVSoC

- **Decided:** per design point, the cluster hjson, the streamer hjson and `accelerator.json` are read by SNAX-GVSoC at run time (`snax_cfg.py`); snax-gvsoc's `forge/` fixtures are those files, checked in.
- **Why:** a sweep compiles nothing, and snax-gvsoc's tests need no snax-forge.
- **Where:** CONTRACTS, "Generated hjson files" and "Accelerator RTL spec".

### D137 — Events in two stages

- **Decided:** SNAX-GVSoC's traces go to one `events.log`, a level turns trace names on, lines are linked by ids. snax-forge's converter renames, never recounts, and cuts the window.
- **Why:** the model owns what it counts and snax-forge only names it.
- **Where:** CONTRACTS, "Profile and trace"; snax-gvsoc's `docs/EVENTS.md`.

### D123 · D223 — SNAX-GVSoC is checked against the RTL by one ELF

- **Decided:** snax-forge's ELF runs on SNAX-GVSoC and on snax_cluster's RTL. The data must match exactly; each group's BUSY_COUNTER is compared by its gap beyond the group's streamer fill or a floor of 20 cycles, the larger, $e = \max(0, |c_\text{RTL} - c_\text{GVSoC}| - \max(\text{fill}, 20)) / c_\text{GVSoC}$. The worst counter gives the verdict: PERFECT when all are equal, NEAR up to 10 %, WARNING up to 15 % (each with an open item, neither blocks a merge), FAIL beyond or on any data error.
- **Why:** the BUSY_COUNTER counts the streamer's head start, which the core's timing sets and SNAX-GVSoC does not model (open items 65, 67); an instruction fetch between a task's streamer start and its START lands at different tasks on the two simulators, which on a short task failed designs whose data and every other counter agreed (Ryan, 4 Dec). snax-forge never runs RTL; snax_cluster's `snax-forge-check` does.
- **Where:** CONTRACTS, "Bundle"; docs/TOOL.md section 6.

### D195 — Fixtures and check sets by feature

- **Decided:** snax-gvsoc's `forge/` holds one folder per integration feature, each at its smallest showing size (`FORGE_FIXTURES`); types and ops go to the datapath testbench. RTL fixtures and recorded runs use forge/'s designs. `forge-set quick` is about five points, `full` adds the rest of the features and one point each at i8, i16 and i32; a task's own set lives only while it is open.
- **Why:** a folder per type and op grew the sets without testing more integration; the datapath vectors check each bit for bit.
- **Where:** snax-gvsoc's `forge/README.md`; `snax_forge/flow/forge_set.py`.

## Flow and estimate

### D136 · D108 — The flow runs the loop once and decides nothing

- **Decided:** `pixi run flow` runs the inner loop once on SNAX-GVSoC (lower, gen, build when needed, sw, gvsoc, check) into a folder named after every `--set`. It also starts from a bound `.snaxdfg`.
- **Why:** one command from recipe to checked run; a hand-edited graph can be run and checked, not replayed or swept (open item 34).
- **Where:** `flow/run.py`; CONTRACTS, "Profile and trace".

### D155 — An ideal estimate, and what it is not

- **Decided:** per group, snax-gvsoc's group rule on ideal streams, groups adding through L1; unmapped work at one cycle per iteration and a copy (D182) at the DMA's measured rate, each a labelled constant. The expected BUSY_COUNTER (cycles + fill) is a guide, not a check. `bank_bound` bounds the streams' L1 time within a beat; bank conflicts between streams are open item 209.
- **Why:** a quick number before any run.
- **Where:** CONTRACTS, "Estimate".

### D154 · D172 · D176 · D216 — A first-order cost model on clock-gated blocks, before synthesis

- **Decided:** a block costs its fires, each its comb energy and its register bits loading; a holding flop costs nothing dynamic, as clock gating makes it. Control is its bits × e_ctrl every cycle its own group is busy. A unit is looked up at its width pair, its widest input and its output, with rules over lanes for the rest (D176); its comb is priced once per change of its inputs, so a unit behind a wire from a fold pays each partial sum (D216). The table is `snax_forge/char/<tech>.json`, snax-forge-experiments' clock-gated `char.json`.
- **Why:** an early estimate (about 30 % on the large costs) with no synthesis in the loop; synthesis removes logic on copied sign bits, so a narrow block costs what it computes; a fold's accumulator changes every firing, which a wire passes on (gating it is open item 191).
- **Where:** CONTRACTS, "Cost model"; `snax_forge/char/README.md`, `estimate/cost.py`.

### D167 · D178 · D200 — The cost in six parts and the cluster's fixed ones, the crossbar by input kind

- **Decided:** a design's cost is reported in six parts (datapath, control, streamers, crossbar, memory, DMA), with shares, the total and the design alone. The core and the rest of the cluster are fixed parts, in area and leakage only, from one synthesized cluster (`cluster_fixed.json`). Streamers, crossbar and banks use snax-forge-experiments' clock-gated tables (`pixi run import-costs`); a crossbar input is priced by its kind, read-only, write-only or both (`xbar_kinds.json`). nangate45 only.
- **Why:** the estimate shows the parts a user can change, and an area beside a whole cluster's needs the core and the DMA too.
- **Where:** CONTRACTS, "Cost model"; `char/tables.py`, `estimate/cost.py`.

### D177 · D184 · D204 · D205 · D210 — The dynamic energy: the model's counts at the static prices

- **Decided:** a run's dynamic energy is the six parts with SNAX-GVSoC's counts at the static prices, per window between counter snapshots: a unit its firings, a link or packer its producer's pushes, a slicer its pops, control its group's busy cycles, a mover its requests by kind, banks the grants. The DMA pays a copy's L1 accesses and bursts (D184) and its L2 ↔ L1 beats (D204); the streamers, crossbar and DMA pay their idle floor every cycle (D205); a refused request pays a fraction of a granted one in the streamers and crossbar, nothing in the banks (D210). The fitted terms are snax-forge-experiments' (`model_fit.json`, `dma_copy.json`).
- **Why:** prices are full-rate granted requests, so static and dynamic differ only where the run differs from the graph. Without the transfers, floors and refusals the long forms came out 0.57–0.79 of the netlist and dynamic energy did not fall with cycles as at gate level; with them tier A's is 0.91–1.08.
- **Where:** CONTRACTS, "Cost model"; `estimate/dynamic.py`, `flow/energy.py`, `char/tables.py`.

### D201 · D224 · D235 — The energy is the whole cluster's at the platform's clock; the workload figures count the run side

- **Decided:** every part leaks for the whole run beside its area, with no power gating. The platform carries the cluster's clock (`clock_ns`, 2.5 ns); the tables keep the 10 ns they were measured at, corrected by snax-forge-experiments' `clock_scale.json`. Every energy is the whole cluster's: the six parts' dynamic energy, the core's and the rest's idle floor and every part's leakage; the estimate's `energy` is this total and the DSE's objective, `dynamic` the six parts. `paper/` rows count the quiet build's program windows, and the workload figures its run side: the configuration and run windows alone, less the configuration the default build hides behind the run before (D235).
- **Why:** energy without leakage favours designs that run longer, and the paper's baselines are priced whole at gate level. The run side says what the accelerators do, as OpenGeMM's and FlexiGen's run windows do; the hidden configuration is counted conservatively.
- **Where:** CONTRACTS, "Platform", "Cost model" and "The energy run"; `estimate/__init__.py`, `flow/energy.py` (`run_side`), `paper/run.py`.

## Viewers, reports and docs

### D55 · D57 · D99 — Local viewers that only draw; reports for people and LLMs

- **Decided:** the viewers are a local server on 127.0.0.1 plus a static page: stdlib only, no build step, offline, every POST `application/json`, one vendored library for the DFG layout (D185). `view` shows runs, `view-dfg` `.snaxdfg` files, `edit-dfg` a session saved as a new recipe in `recipes/custom/`. Python answers every fold, lookup and step; the page only draws. Reports are Markdown from dataclasses, every number from the design point, profile or trace.
- **Why:** nothing to install, a view never disagrees with a report, and LLMs read the reports.
- **Where:** `viz/`, `report/`; CONTRACTS, "Recipe".

### D185 — The DFG page: a flat graph laid out by ELK

- **Decided:** the DFG page draws a step as a flat graph: loops as a chain of boxes, edges through the loops their subsets use, hardware keyed by what it is and drawn once, each group one box. Python decides every box, port, edge, text and id; the page measures boxes and lays them out with ELK.
- **Why:** nested frames overlapped once links, slicers and packers sat together; only the browser knows text sizes.
- **Where:** `viz/dfg/drawing.py`, `viz/static/graph.js`.

### D26 · D46 — Contracts are dataclasses, written down and checked

- **Decided:** contracts are Python dataclasses with `to_dict` / `from_dict` and plain JSON until the contract freeze (M6), versioned schemas after. They are written in `docs/CONTRACTS.md`, and every snippet in it is checked against its source.
- **Why:** one source for each artefact's form, and a document that cannot drift from the code.
- **Where:** CONTRACTS, "Conventions"; `tests/test_contracts.py`.

### D117 — The documents stay short

- **Decided:** one fact in one place; a decision only for a choice someone may want to reverse; done tasks out of STATUS at each milestone close; prose one line per paragraph, so a diff shows only what changed.
- **Why:** people and LLMs read the documents before every change; every extra line is read again.
- **Where:** the rules at the top of this file; `util/md_reflow.py`.
