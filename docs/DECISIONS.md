# SNAX-FORGE Decisions

Why SNAX-FORGE is built the way it is: one entry per live decision, in its current form. What the system is lives in `docs/ARCHITECTURE.md`, the artefacts' fields in `docs/CONTRACTS.md`, open work in `docs/STATUS.md`.

Rules (D117):

- An entry is a choice with a real alternative that someone may want to reverse: direction, ownership, the interfaces between components, the order of work. Implementation details live in the module's docstring and its tests.
- An entry says what was decided, why, and where the detail lives, in a few short bullets; an edge case only when there is one. A change is written into the entry, not chained after it.
- Entries merged into one keep all their numbers in its heading, so a cite of any of them still finds it. A number is never changed or reused; the text of a removed entry is in git history.
- A new decision gets the next free number, under the area it belongs to. Next free number: **D238** (D212–D214 left to E2E1's image pipeline).

Numbers retired, never reused: D1–D7, D9–D11, D13–D18, D20–D25, D27, D29–D45, D47–D50, D53, D54, D56, D58–D63, D65–D67, D69, D74, D76–D78, D80, D81, D83, D88–D97, D100, D101, D103, D104, D106, D107, D109, D110, D114, D115, D119, D124, D127, D128, D132, D133, D138–D141, D151, D156, D159, D160, D181.

## Scope

### D51 · D52 — The user owns the accelerator; everything around it is the model

- **Decided:** the user describes the accelerator through its BRM (lanes, rates, latency, II, op); everything around it (cores, DMA, streamers, crossbar, memory) is the model of the SNAX platform. One accelerator can be swapped for its RTL in a cosim (M10); the whole cluster is checked by one program on SNAX-GVSoC and on snax_cluster's RTL (D123). Neither check blocks the inner loop.
- **Why:** the user knows their block; the platform is shared and must be right for everyone, trusted as far as the RTL comparison shows.
- **Where:** ARCHITECTURE section 4.

### D116 — SNAX-GVSoC is the model

- **Decided:** the model is SNAX-GVSoC, a GVSoC model of the SNAX cluster in which a Snitch core runs the real program.
- **Why:** control cost (the core configuring, starting and polling) is measured, not declared, and the model is checked against snax_cluster's RTL by one ELF on both (D123).
- **Where:** ARCHITECTURE, "SNAX-GVSoC"; the snax-gvsoc repository.

### D19 · D8 — Text artefacts, extended by registration

- **Decided:** every artefact is text that humans and LLMs read alike (the AI thinker is a commercial LLM). Everything is extended by registration (node kinds, transforms, checks, passes, `brm/function.py`'s accelerator kinds and ops, the generator's blocks) and namespaced attrs, never by editing core classes.
- **Why:** an LLM can read and write every step, and a new kind of block or transform touches no core code.
- **Where:** the registries in each package; CLAUDE.md's principles.

### D113 · D173 — Kernels: NPBench's structure, integers first

- **Decided:** kernels keep NPBench's DaCe structure, a dtype per container so one kernel may mix them (vsum: `int32` in, `int64` out), at PolyBench's MINI and SMALL sizes. `int64` through tier C; before the paper every kernel whose streams pack (tier done and untiered) also runs `int8` in, `int32` accumulate (as OpenGeMM), and `int16` and `int32` in, as type presets of one source (`--set types=i8|i16|i32`), exact products by its own cast (D143 · D175). Tier A and E7's points stay `int64`; floats later.
- **Why:** an integer check is exact; narrow data makes streams, crossbar and banks cost what a real design's would.
- **Where:** `kernels/README.md`, PAPER section 6.1.

### D111 · D130 — A bundle for snax_cluster, one wrapper contract

- **Decided:** per design point snax-forge writes a bundle for snax_cluster (the accelerator's RTL with its shell wrapper and file list, the cluster and streamer hjson, the program) and the same hjson and headers for SNAX-GVSoC. A generated accelerator carries its own CSR manager (ReqRspManager's protocol, snax_cluster's own off) and its CSRs per group. Python checks `accelerator.json` against the datapath catalogue; Scala only builds.
- **Why:** SNAX's generators build the rest of the cluster from one hjson, so snax_cluster sees only the bundle.
- **Where:** CONTRACTS, "Bundle" and "Accelerator RTL spec".

### D118 · D126 — One image, a pinned copy of snax_cluster's software

- **Decided:** one development image, `ghcr.io/kuleuven-micas/snax-forge:main` from `container/`, holds the tools for snax-forge, snax-gvsoc and the programs; each repository keeps its own environment. snax-gvsoc builds programs from a pinned copy of snax_cluster's software in `sw/`, refreshed by `make sync-snax-cluster` (its diff is the check); a design point's program takes the cluster headers snax-forge writes.
- **Why:** the same tools everywhere, and only the RTL needs a snax_cluster checkout.
- **Where:** `container/Dockerfile`; snax-gvsoc's `sw/README.md`.

### D98 · D171 — Tests check runs loosely; walk-throughs are of two kinds

- **Decided:** a test on a SNAX-GVSoC run checks what the program computes exactly (exit 0, no data error, every counter at least its beats; firings, beats, words, bytes) and timing loosely: each counter within 10 % of the estimate's expected BUSY_COUNTER beyond its fill (D155), no window pinned. Walk-throughs under `examples/dryrun/` are untested tutorials; the others test every number they state, cycles loosely. Runs are compared in the viewer, no diff view.
- **Why:** program or platform changes move cycles without breaking anything; exact numbers go to run notes and STATUS's "The local RTL check", and a counter beyond 10 % is investigated before any number changes.
- **Where:** `tests/flow/helpers.py` (`sound`, `near`); `examples/`.

## Graph and reference

### D71 — `.snaxdfg`, SNAX-DFG's own format

- **Decided:** a JSON format with SDFG's concepts and one expression grammar (`expr.py`) shared with the BRM. MatMul and Transpose are first expanded into dot's shape (`sdfg/expand.py`). Importers derive, decide nothing and name what they lack; streamers appear only at lowering.
- **Why:** one small format the sandbox, the design step and an LLM all read, without DaCe's library nodes.
- **Where:** CONTRACTS, "SNAX-DFG".

### D102 — A reduction is a map

- **Decided:** a reduction is a map whose tasklet writes through a memlet with a `reduce` (an associative op, and its identity or a seed, D163). `bind` folds every lane of an output without the spatial variable into one.
- **Why:** import, split and bind treat it as any map.
- **Where:** CONTRACTS, "SNAX-DFG".

### D162 — Loop variables are named by dimension, piece and tag

- **Decided:** a map over `0:X` (X one symbol) is named `lower(X)` at import (rowsum's `m` and `n`), else it keeps DaCe's name. A split dimension's pieces are numbered outer to inner (`n_1`, `n_2`, `n_3`), a tag adds `_t`, `_s` or `_tile`. The name is derived from `loop.dim` and `loop.piece` after every step, never typed; map ids do not change.
- **Why:** a variable says which dimension it runs over and how, so `A[m, n]` reads as it should, and recipes keep working.
- **Where:** CONTRACTS, "SNAX-DFG" and "Recipe".

### D182 · D164 — A read across the loop order: a mark or a copy

- **Decided:** a read across the loop order (mvt's `A[m, n]` under loops (n, m)) is served by `mark_transpose`, an annotation on the reader (not a view container), LOWER deriving the strides; it refuses an element narrower than the bank word (D142 · D174 · D180). Or by `data_transpose`: a `transpose` node copies the container transposed into a new L1 container read in loop order, `by` the DMA (later the core), emitted as `transpose_<dst>` (`l1_to_l1`), one element a burst. The estimate prices it at the DMA's RTL rate, 8/3 cycles a burst (D155), its energy by its L1 accesses (D184). Rank 2 only.
- **Why:** the mark is what a recipe's match reads, drawn once with `Aᵀ` on the edge; int8 mvt's half 2 cannot be read by strides, and an explicit node keeps the reference check exact (D28 · D79).
- **Where:** CONTRACTS, "SNAX-DFG", "Recipe", "Task list" and "Estimate"; `sandbox/transpose.py`, `lower/derive.py`, `estimate/copies.py`.

### D28 · D79 — The reference executor is exact

- **Decided:** the reference executor runs any `.snaxdfg` in NumPy, accelerated nodes through their BRM's function, a slot's value from its params or its slot connector; every sandbox step and every run is compared with it. Reductions are exact: integers first, a float reduction in the accumulation order its BRM defines.
- **Why:** the check against the executor stays exact and DaCe's CPU reference is not needed; the check against NumPy is a tolerance.
- **Where:** `dfg/execute.py`.

### D199 — Full-range data, by choice

- **Decided:** `--set design.data=full` draws every input of data.h uniform over its integer dtype, both ends included, at the shapes the kernel's `make_inputs` gives, from the flow's seed; the default `kernel` keeps `make_inputs`' own small values. The design point holds it (written only when `full`), so the flow, `forge` and the bundles agree. Sums and products wrap as NumPy's (D143), on the reference, SNAX-GVSoC and the RTL alike.
- **Why:** gate-level energy depends on the data, and the cost tables were measured on full-range random inputs; a default left as it was keeps every fixture and bundle byte for byte.
- **Where:** `dfg/reference.py` (`full_range`); CONTRACTS, "Memory plan and design point". A kernel's spec may narrow an input's range (D209).

### D208 — Constant weights stored in the layout their form reads

- **Decided:** a kernel's constant matrix is stored in the layout the form of its layer reads along rows: $(D_{\text{out}}, D_{\text{in}})$ with `w @ a` for the row form (a dot per output), $(D_{\text{in}}, D_{\text{out}})$ with `w.T @ a` for the column form (one input over the output lanes). A layout another set needs is a kernel of its own with the same inputs, transposed: `mlp_int` (all three layers row form) and `mlp_int_col3` (layer 3 column form, for the chained set).
- **Why:** the weights are constants, so their layout costs nothing at run time; int8 cannot be read across the loop order (`mark_transpose` refuses an element narrower than the bank word, D182), and `data_transpose` moves one element a burst at 8/3 cycles, about 175k cycles on the large MLP's layer 1 (256 × 256) against its 8k cycles of multiply-adds at W = 8.
- **Where:** `kernels/dl/mlp_int.py`, `kernels/dl/mlp_int_col3.py`; `kernels/dl/README.md`.

### D209 — A kernel may give an input's data range

- **Decided:** `KernelSpec.ranges` maps a container to its range, both ends included and inside its dtype; full-range data (D199) draws it uniform over that range, every other input over its whole dtype. `mlp_int`'s biases are drawn from $\pm 2^{15}$, and its `make_inputs` draws the same distributions in the same order, so `kernel` and `full` give the same inputs.
- **Why:** a bias over the whole int32 range would swamp the sums (σ of 24k–85k), so every requantized activation would sit at 0 or 127.
- **Where:** `sdfg/spec.py`, `dfg/reference.py` (`full_range`); CONTRACTS, "Memory plan and design point".

### D228 — A right shift by a value

- **Decided:** the expression grammar takes `a >> b`, a right shift by a value, beside `+ - * //`: a floor, as `//` by a power of two, so every constant shift stays written as `// 2**s`. It is not affine (`linear` refuses a variable under it); `bounds` gives its range, monotone in each operand, unbounded for a shift that may be negative. The importer reads DaCe's sympy text in the grammar's terms: `L**2` as `L * L`, `int_floor(D, 4)` and `floor(D/4)` as `D // 4` (a 3-D array's strides, a head's width).
- **Why:** I-BERT's exp, `((p + 21)^2 + 245) >> z`, shifts by a value the data gives; `**` and a power table would be a wider grammar for one use (Ryan, 4 Dec).
- **Where:** `expr.py` (`_BINOPS`, `bounds`), `dfg/import_sdfg.py` (`_from_sympy`); CONTRACTS, "SNAX-DFG"; `kernels/dl/encoder_int.py`.

## BRMs and blocks

### D68 · D70 · D129 — A BRM is a hand-written JSON file

- **Decided:** a BRM has a shared part (an interface with a rate per port and a `when` naming the design params a port exists at; function, dataflow, pattern) and implementations (source, supports, timing, binding); its timing is the user's numbers (D51). A port's dataflow is a nest in a registered notation: `affine` gives shape, offset and loops, `stream` only lanes and a rate. A `binding` names its datapath: one Chisel module, one `blocks.json` entry, one SNAX-GVSoC class.
- **Why:** reductions and SIMD blocks share one interface; a new block is one of each of the three, and the user's numbers stay theirs.
- **Where:** CONTRACTS, "Block runtime model" and "Accelerator RTL spec".

### D82 — A BRM says what one lane computes

- **Decided:** a BRM gives one lane's `function.code`, or a table of codes each fixing design params and naming scalar slots (`simd`'s per `op` and `streams`, with `k`, `k1`, `k2`, `k3`, `d`, `lo`, `hi`), matched with `+`, `*`, `min` and `max` commuting. `bind` checks the tasklet, or the one a fused map's tasklets compose to, against it; the first match gives the instance its params and slots, a match without swapping inputs before any with. `unbind` and `join_map` take it back.
- **Why:** one block serves several ops, and binding is checked, not trusted.
- **Where:** CONTRACTS, "Block runtime model".

### D143 · D175 — Arithmetic follows NumPy; types follow the program

- **Decided:** each op runs at its operands' result type, signedness from each port's container, then extends or wraps into its target. A kernel's cast (`np.sum(A.astype(OP_TYPE) * B.astype(OP_TYPE))`) is a type: the importer folds DaCe's convert map into its consumer as a value cast setting `opType`, stripped at `bind`. A fold runs at NumPy's type (`np.sum` of a narrower int at `int64`, `@` and `np.dot` at the operands'), the same bits as the hardware's cast before the tree. A literal is weak, as NEP 50 says (relu's `k`). `bind` wants an output as wide as every input, but a bounded SIMD body (D203).
- **Why:** model, RTL and reference compute the same bits, and the program alone gives the types.
- **Where:** CONTRACTS, "SNAX-DFG" and "Block runtime model"; `brm/dtypes.py`; snax-gvsoc's `snax/snax_types.hpp`.

### D203 — A bounded SIMD body may write a narrower output

- **Decided:** a SIMD node may write an output narrower than an input when every value its code can give fits the output's dtype: `check_dtypes` takes the node's code and `value_span` bounds it from each input's whole dtype (`expr.bounds`; a scalar read from a CSR unbounded), so a clamp (requant's `min(max(z // 1024, 0), 127)` into int8) passes and a shift alone does not. A fold's output never narrows. The importer keeps a narrowing `astype` of a transient (a computed value) as its own nest, so the narrow transient is what goes through memory; one of a kernel input still folds into its reader, which `bind` refuses (the datapaths only extend); `bind` drops an output's cast at least as wide as the output and refuses a narrower one.
- **Why:** the MLP's requant writes int8 from int32 sums and the image passes write uint8 from uint16 sums; folded into its reader, `a.astype(int8)` would move int32 through L1 and need a narrowing input cast, which the datapaths do not have. The range keeps the guard D143's rule gave: an output too narrow for its values is still refused.
- **Where:** `brm/dtypes.py`, `expr.py` (`bounds`, `strip_casts`), `dfg/import_sdfg.py` (`_fold_converts`); CONTRACTS, "SNAX-DFG" and "Design checks".

### D149 — Blocks with variants, not chains

- **Decided:** the MAC is one block with design-time variants (`accumulate`, or a·b + c with `regOut` for a later systolic PE), not vmul into a lane accumulator. The lane accumulator without an op is its own block, `LaneAccumulate`; the one-lane vsum is `SerialAccumulate` (`span` = lanes); a buffer is `LinkBuffer`, not a FIFO.
- **Why:** each block is the one the RTL has, so the cost of each is measured alone.
- **Where:** CONTRACTS, "Accelerator RTL spec"; `hw/chisel/`.

### D207 — A narrow multiplier, as an option

- **Decided:** `Mac` and `SimdLanes` (mul, and axpby's and axpbypcz's products) take a design-time `narrowMul`: each product is made at its operands' own widths, w_a + w_b bits, then extended to `opType`, where the default extends each operand to `opType` first and multiplies there. It applies only where w_a + w_b fits `opType`, so the product is the same bits as NumPy's at `opType`; elsewhere the block keeps the default. Off by default.
- **Why:** HLS tools narrow a product themselves; at `i8` the default's 32 × 32 multipliers on sign-extended int8 would cost E7 area for a reason that is not the engine's structure. Off by default, so the char tables, the cluster synthesis and §C's runs stay as measured until E7's int8 probe says whether it should become the default (open item 134). SNAX-GVSoC and the estimate need no change: the product is the same.
- **Where:** `hw/chisel/` (`Mac`, `SimdLanes`, param `narrowMul`); set per design with `--set design.narrow_mul=true` (TOOL.md); CONTRACTS, "Accelerator RTL spec". No BRM carries it: the BRMs, the estimate and SNAX-GVSoC see the same product.

### D163 · D187 · D221 — A fold's seed is a port

- **Decided:** a fold's result read only by an elementwise nest of the same op (mvt's x₁ + A y₁, in place, or a layer's z = W a + b into a new container) is folded in as the fold's seed, a per-job port read on a job's first firing, by `fuse_seed` (inverse `unfuse_seed`). A seed has its output's lanes: one for a lane fold (`TreeAccumulate`, `SerialAccumulate`), W for a `Mac` (BRM `mac`'s `seed` port at design param `seed` 1, first firing `seed + a·b`). Only these three take one; their unseeded RTL and the group's rule are unchanged.
- **A broadcast seed (D221):** the seed may be read under fewer of the output's loops (a conv's bias b[c] for z[p, c]) into a new container: `fuse_seed` maps the reader's variables onto the fold's subset, the port may skip a firing loop outside one it uses (`named_rates`), its rate its output's, and its streamer runs over the output's loops but the folded ones (`seed_fold`), at stride 0 where it skips one, so each job reads its seed again; across copies it is shared or distributed as any read (D217), a seed on a copy variable alone (b[co] over the copies) too.
- **Why:** no vecadd after the fold and no "init" port on every block; the column form (mvt's x₂ + Aᵀ y₂) needs no link and no second unit. A conv's bias is one per channel for every pixel; through L1 it would cost each layer's int32 sums a pass.
- **Where:** CONTRACTS, "Block runtime model" and "Recipe".

### D186 — A broadcast input: one lane given to all

- **Decided:** an input of a lane-wise datapath (`SimdLanes`, `Mac`) whose memlet lacks the spatial variable is read as one lane a beat and wired to all W lanes (`ShellWrapper`'s `<unit>_<port>_bcast`, `SnaxGroup` beside `SnaxSlicer`). `bind` derives it from the memlet and refuses it where lanes do not compute alone, or on a linked port (but a held one, D197), seed or output. `accelerator.json` marks `"broadcast": true`; channels and d_in follow from one lane (D180); kept for a row it is also a hold (D190, D227). Priced as wires.
- **Why:** the column form reads y₂[i] once a beat for all lanes; a W-lane stream would cost W times the reads and a copy.
- **Where:** `sandbox/transforms.py`, `design/streamers.py` (`is_broadcast`); CONTRACTS, "Accelerator RTL spec".

### D229 — A pipelined SIMD option is its own implementation

- **Decided:** a `simd` op whose datapath needs pipeline stages (`recip`, a divider) is bound through its own implementation, `chisel_pipelined`, whose `supports` lists those ops and whose timing gives their latency; it passes `SimdLanes` the arg `stages`, its pipeline depth, which `gen` puts in the unit's params when it is not 0 and reads as the unit's latency. `chisel_tiled_spatial` supports every other op, at latency 0. `recip` takes 8 stages, the smallest depth whose slack at the paper's clock (2.5 ns) is not negative: synthesized alone at 2.5 ns, S = 4 misses by 0.053 ns and S = 8 meets with 0.001 ns (snax-forge-experiments X132). A divide has II 1: one result a cycle, as every other lane op.
- **Why:** a design param `stages` would put `stages: 0` into every bound `simd`'s params and so into every recipe's output; a second implementation keeps the existing ones as they were, and a later pipelined op joins its `supports`. A latency per option was agreed with Ryan on 4 Dec; the encoder's softmax needs it.
- **Where:** `brm/library/simd.json`, `gen/blocks.py` (`STAGES`, `Datapath.timing`); CONTRACTS, "Block runtime model".

## Sandbox and recipes

### D72 — Decisions are made by hand, as recipes

- **Decided:** decisions are made in SNAX-SANDBOX: registered transforms applied in order from a recipe, each step checked by the reference executor. A sweep is one recipe with a parameter; automated search writes recipes. A transform may give `site(g, selected)`, the test of where it applies, which the editor marks and lists from; one taking several items (`encapsulate`, `fuse_map`) has a site over the list.
- **Why:** DSE decides, LOWER derives: every decision is a readable, replayable step.
- **Where:** CONTRACTS, "Recipe"; `sandbox/`.

### D73 · D150 — The mapping is spelled step by step

- **Decided:** `split` only splits, with neutral names; `tag_map` tags `tile`, `temporal` or `spatial`; `split_reduce`, `fuse_map`, `fuse_seed`, `interchange_map` and `link` each do one thing, each with its inverse, one recipe per variant. `bind` reads design params off the graph (W from the spatial bound) and refuses with the fix ("fuse_map first"). `split_map` still splits and tags at once, ids `<id>` and `<id>_s`, for old recipes (dot 4–6, matvec 4–6) binding `mult_map_s`.
- **Why:** each choice is made once, in its own step, and undone the same way.
- **Where:** CONTRACTS, "Recipe".

### D161 — A scalar argument is read from a CSR, or baked

- **Decided:** a kernel's scalar argument binds to a slot read at run time from an R/W CSR, so one ELF serves any value (axpy's alpha as K1). How it is read is its own step, `bake_scalar` with a value (baked into the hardware) or `csr`; `bind` reads an unmarked scalar from a CSR.
- **Why:** both variants are recipes with the same steps, and the editor shows the choice.
- **Where:** CONTRACTS, "Block runtime model", "Recipe" and "Accelerator RTL spec".

### D165 — Two nests on one set of hardware

- **Decided:** two nests run on one set of hardware by binding them to one instance (mvt's variant 1: both halves on one `vmul`, `vsum` and `vadd`), chosen in `bind`'s form ("share with") or by `share` for a linked group. LOWER runs the group once per nest on the same streamers; the estimate counts the area once.
- **Why:** reuse of hardware is a mapping choice, not a new block.
- **Where:** CONTRACTS, "SNAX-DFG", "Recipe" and "Estimate".

### D232 — A group may run on a prefix of another group's chain

- **Decided:** `share(group, with)` also takes a group whose units and links match, unit by unit, the first units of a chain of `with` (from its sources) when every unit after them has an identity setting by its CSRs; today one: `requant` with d, lo and hi all by CSR (d 1, lo and hi the limits of its op type). The group's nodes are renamed onto those units; its last node records the units its output runs on through, with their identity literals (`sandbox.tail`), and its last output goes out through the chain's sink writer at its own element type (D231), the units after the prefix set to identity for its tasks by LOWER. No memlet changes, so the reference check is unchanged; `unshare` gives the group back. Refused, naming the unit, when a unit past the prefix has no identity setting or not all of its slots by CSR.
- **Why:** T2's array keeps its requant linked for Q, K, V, S and W1 and still runs Wo, W2 and U, whose tails are other units (rqadd, qmul) reached through L1. A bypass mux would need the sum's own 32-channel writer; passing through the requant at identity costs its firings only (Ryan, 6 Dec).
- **Where:** `sandbox/share.py` (`IDENTITY`), `design/streamers.py` (`tail_nodes`, `group_runs`), `lower/`, `estimate/`; CONTRACTS, "Recipe" (`share`) and "Task list"; `recipes/dl/mm_tail_int_v2`.

### D230 — A literal slot may go into a CSR, written per task

- **Decided:** `bind` takes `csr`, a list of slots the matched code fills with a literal; each leaves the params, goes onto the accelerated node as `csrs` `{slot: value}`, and is read from an R/W CSR (`Instance.read`) as a kernel's scalar is (D161). LOWER writes the node's own literal per task (`{"value": v}`), so binds that differ only in those literals share one unit (D165). `requant`, `qmul` and `rqadd` take d, lo and hi from CSRs; d stays a power of two, checked at `bind`, and the unit shifts by its trailing zeros. axpbypcz's d stays wired.
- **Why:** the encoder's tails differ in their constants (Q, K, V shift 10, the scores 8, W1 clamps at 0); one shared `requant` and a linked one behind the array serve them all only with the constants in registers (Ryan, 4 Dec).
- **Where:** `sandbox/transforms.py` (`_bind_csrs`), `dfg/kinds.py` (`csrs`), `design/streamers.py` (`instance_of`), `lower/derive.py`, `lower/c.py`, `gen/blocks.py` (`NAMED_OPS`); CONTRACTS, "Block runtime model", "Recipe" and "Task list".

### D166 — A recipe is the unit of reuse

- **Decided:** a recipe applies another on a region of its graph matching the other's kernel (`apply_recipe`), so matvec is dot's variant on each row and mvt is matvec's on each half. The user lifts a kernel's regions as blocks by hand (`lift`); no search applies recipes unasked. The match leaves the outer loops free.
- **Why:** a larger kernel is built from the smaller ones' recipes, and the user stays in charge of what is reused.
- **Where:** CONTRACTS, "Recipe"; `sandbox/blocks.py`.

### D188 — A recipe is named by version, and says what it builds

- **Decided:** a checked-in recipe's `name` (file stem, design) is `<kernel>_v<N>` plus `_<k>` per change from its parent (`mvt_v5_1`), type presets counted as the kernel: `v<N>` a new structure, `_<k>` one change (reuse, sharing, type, layout, size), never renumbered. Its `id` says what it builds in a fixed vocabulary (`mvt_dot2seed_colseed_i8_o32`), shared by recipes building the same units, its `description` the same in one to three sentences. `recipes/custom/` is free of the rule; Save writes neither field.
- **Why:** names grown round by round (`mvt_4_i8_col_vadd`) no longer said what a recipe builds; a version keeps names short and stable, the id carries the meaning.
- **Where:** `recipes/README.md`; CONTRACTS, "Recipe".

### D198 — A scale moves past the sum it feeds, as a recipe step

- **Decided:** `factor_out` (inverse `unfactor_out`) rewrites a scale by a kernel scalar whose only reader is a product summed by one fold, $\sum_j (k\thinspace a_j)\thinspace x_j \to k \sum_j a_j x_j$: the scaled transient goes, the product reads a and the fold writes `<s>_sum`. The scale lands in s's reader when that is one elementwise tasklet (gesummv's add becomes `alpha · tmp1_sum + beta · tmp3_sum`, bound as one `simd` axpby), else in a nest of its own over s. It is selected at the scalar (alpha), as `bake_scalar`, and comes before the scalar's bake. The kernel stays as NPBench writes it (`alpha * A @ x`); the reorder is the designer's step, checked by the reference like any other. Integers only, every type from the scale to s at least s's width, so the bits are equal modulo $2^w$.
- **Why:** gesummv's `(alpha A) x` scales N² elements and keeps αA in L1 (all of L1 at int64, N = 64); after the step it scales N sums and the halves are matvecs `lift` finds. Rewriting the kernel would hide the choice and change E1's "as written" point.
- **Where:** `sandbox/factor.py`; CONTRACTS, "Recipe".

## Accelerators

### D112 · D145 · D146 · D148 — An accelerator is groups of linked units, described once

- **Decided:** a bound graph nests accelerator ⊃ groups ⊃ units and links. A group is a stand-alone accelerator with its own START, JOBS (one per chain, D189), STATUS, BUSY_COUNTER and control unit, no ERROR CSR (an empty run still ends in a done); links of a depth (0 a wire, ≥ 1 a buffer of that many beats) join its units into chains (a tree where a unit takes several links, D215), streamers on outer ports only. A unit fires JOBS · ∏ T over itself and the folds downstream. `link` merges groups, `encapsulate` puts groups in one accelerator. One `accelerator.json` feeds Emit, the catalogue check and SNAX-GVSoC. Links between accelerators are parked (open item 53).
- **Why:** a composition is one accelerator with one register window and wrapper, groups run apart, and model and RTL cannot be configured apart.
- **Where:** CONTRACTS, "SNAX-DFG" and "Accelerator RTL spec".

### D147 · D152 · D153 · D168 — Datapath, control and CSRs each hold their own

- **Decided:** every block is a datapath of data and enables only, under one generated control unit per group. `<tag>_csr` holds what the core writes (settings, START) and reads (STATUS), each CSR at platform width, a write to a busy group's settings held until idle. `<tag>_ctrl` holds what a firing changes (busy, counters, the II gap) and every firing test, reading settings live. `<tag>_peripherals` holds BUSY_COUNTER, left out of every figure. Programming the next task during a run is open item 123.
- **Why:** control is written once for model and RTL, and `<tag>_ctrl` plus `<tag>_datapath` compare with a whole HLS block; SnaxGroupRule's flat count of firings stays the spec.
- **Where:** CONTRACTS, "Accelerator RTL spec"; `GroupRule.scala`.

### D189 — Chains share a read: one reader, one group

- **Decided:** chains whose heads read one container with the same beats in the same order share one reader by `fork_read`: a beat is taken only when every head fires (readies ANDed). They form one group, done when every chain is, each chain with its own JOBS (`JOBS_<SINK>`) and output. LOWER refuses a fork whose heads fire unlike; a forked unit of span > 1 and a fork beside `share_ports` are refused for now. A branch to a unit down a chain goes through a buffer (D196).
- **Why:** one pass over A (bicg, mvt, later atax) reads it once for both halves; results come at their own rate (q a row, s once), and a shared beat ties the chains to one schedule.
- **Where:** CONTRACTS, "SNAX-DFG", "Recipe", "Task list" and "Accelerator RTL spec"; snax-gvsoc's `snax/snax_group_rule.py`.

### D190 — A held input: read once a row, kept for the row

- **Decided:** a banked unit's input whose memlet uses none of the bank's row loops (bicg's r[i] across s's row) is read once every R firings and kept in a register of its element's width: its streamer skips the row loops, taken on a row's first firing when `row` wraps, so no CSR. `bind` derives it from the memlet, as the broadcast (D186); `accelerator.json` marks `"hold": true`. A broadcast input of a banked `Mac`; it may come over a link instead of a streamer (D197). A lane-wise unit without a bank holds by D227.
- **Why:** r[i] is the same for the N/W beats of row i; read every beat it costs N/W times the reads and the slicer's pops.
- **Where:** `design/streamers.py` (`is_held`); CONTRACTS, "Accelerator RTL spec"; snax-gvsoc's `snax/snax_group_rule.py`.

### D227 — A held broadcast on a unit without a bank, for HOLD_BEATS firings

- **Decided:** a broadcast input (D186) of a lane-wise unit without a bank (`SimdLanes`; every port at rate 1) whose memlet uses none of the innermost firing loops is held: its streamer skips those loops (one beat for every H firings), the unit takes the beat on firing d where d mod H = 0 and keeps it in a register of its element's width for the H firings, as D190's bank does with its rows. H is the product of the counts of the innermost firing loops that every held input of the unit skips; all of a unit's held inputs share one H, and the design check `connect.hold` refuses held inputs that would need different H, or a held input of such a unit that comes over a link. H is a per-task CSR, `HOLD_BEATS` (rw, the job counter's width, the unit's last CSR), written by LOWER from the task's loops (`hold`); a bank's held inputs keep D190's rows, so a unit has either a bank or HOLD_BEATS, not both. The unit is not a sink: it gives one result a firing as before; its control counts its firings mod HOLD_BEATS in a register of its own (`<unit>_hold_count`).
- **Why:** the softmax's row max and its reciprocal are one value a row, read for every beat of the row; read every beat they cost H times the reads and the slicer's pops, and the slicer cannot re-read a slice. Holding them keeps the beats of a row in order, so the exp can feed the row sum over a link (T2). Any per-row value (a layer norm's mean and scale) takes the same path. A CSR costs the counter a job-width register where a bank's row is log₂ R bits; agreed with Ryan on 5 Dec.
- **Where:** `design/streamers.py` (`is_held`, `hold_loops`, `hold_beats`), `design/check.py` (`connect.hold`), `lower/derive.py`, `lower/c.py`, `gen/accelerator.py`, `gen/rtl.py`, `estimate/cycles.py`; snax-gvsoc's `snax/snax_group_rule.py`, `snax/snax_group.hpp` and its group cases `hold_beats_*`; Chisel's `ctrl.GroupRule` and `ShellWrapper`; CONTRACTS, "Accelerator RTL spec" and "Task list"; `recipes/dl/softmax_exp_int_v1`.

### D191 — A fold's unfinished outputs stay in a bank inside the unit

- **Decided:** a `Mac` may keep R rows of W sums (`rows` R, default 1), one row a firing in turn: a job of T firings starts each row on its first R firings and gives one result on each of its last R. `bind` offers it where the output's index changes along loops inside its sum loop. Rows are registers; a `ROWS` CSR (at most R) sets the rows a pass uses; the control gives the `Mac` its `row` and `drain` pins. An output wider than R·W is cut into strips, r held (D190), q carried (D192), N a multiple of R·W for now. Seeded: D194; price: D193; a bank as memory is open item 158.
- **Why:** bicg's one pass reads A along its rows, so s's N sums are unfinished until the last row; keeping them costs flops, not R datapaths.
- **Where:** CONTRACTS, "Block runtime model" and "Accelerator RTL spec"; `brm/function.py`, `design/streamers.py` (`bank_loops`); snax-gvsoc's `snax/snax_group_rule.py`.

### D193 — A bank's price: one row loads a fire, its muxes by X97's forms

- **Decided:** a `Mac` bank of R rows is priced from the rows-1 entry plus the `bank` forms in `char.json` (X97): comb area plus 59.8 µm² per lane and row, a fire's comb energy plus W · (0.343 log₂ R + 0.316) pJ, a fire loading one row of W · 32 bits; flops are the catalogue's. Past the largest fitted read mux (2 048 bits) the lookup says `bank_beyond` (DC's mux is about 2× at 4 096 bits). Left out: held registers, gates' idle energy (R × 4.9 fJ a cycle).
- **Why:** rows-1 comb with every row loading gave 0.76 to 0.87 of DC's area and 1.05 to 3.37 times the energy; the forms give 0.99 to 1.01 and 0.90 to 1.06. The numbers live in the table.
- **Where:** `char/__init__.py` (`_banked`); CONTRACTS, "Cost model".

### D194 — A seeded bank starts each row from its seed

- **Decided:** a `Mac` bank may be seeded (D187): its `seed` port moves a beat a row, read on a job's first R firings (`first`), so row ρ starts as seed + a·b. The seed is neither held (D190) nor carried (D192): its streamer runs its memlet's loops. One W-lane mux before the adders serves every row; priced as D193's bank, seeded as unseeded (D187). One strip (N = R·W) is built; strips would carry x1's tree from L1 (D192, no mask).
- **Why:** mvt's one pass (x2 += Aᵀ y2) is bicg's with a start value; seeding keeps x2's sums in the unit, without reading x2 back for a `vadd`.
- **Where:** `brm/function.py`, `lower/derive.py`, `gen/rtl.py`, `datapath/Mac.scala`, `ctrl/GroupRule.scala`; snax-gvsoc's `snax/`; CONTRACTS, "Accelerator RTL spec".

### D192 — A fold carried across strips through L1

- **Decided:** a fold whose output is revisited by loops outside the ones it moves with (q's rows, once per strip) is carried: each visit starts from what the last wrote, the first from the identity. `carry_seed` (inverse `uncarry_seed`) sets `"carry": true`, and `bind` gives the unit its output as `seed` port (D163). The seed reader runs every job; a `CARRY` CSR, derived by LOWER, holds the jobs before the first revisit, until which the wrapper gives 0 instead. Only a fold that adds.
- **Why:** strips outermost let the row form read A as the bank's column form does (D191), for any N; masking strip 0 costs one comparison, not a task.
- **Where:** CONTRACTS, "Recipe", "Task list" and "Accelerator RTL spec"; `sandbox/seed.py`, `lower/derive.py` (`carry_jobs`).

### D196 — A fork's branch down a chain goes through a buffer

- **Decided:** `link` on a forked container buffers the branch to the one reader down a chain (atax's `Mac` behind vmul → vsum): a ring `LinkBuffer` of depth D, recorded on the fork node (`buffers`) and in `accelerator.json` (`fork_links`). A beat is taken when the other heads fire and the buffer has room; the reader pops one a firing. LOWER refuses D < T, the folds' T between the fork and the reader's held input (N/W for atax), which never ends; T ≤ D < T + L stalls, which the estimate shows. A push loads one entry of D. The branch joins its reader's chain to the fork's group, as a fork's direct reader does, so the state between `link A` and the link into that reader is a group of two chains.
- **Why:** atax's one pass reads A once for t = A x and y = Aᵀ t, but row i's `Mac` firings need t[i], which comes T beats after row i's first beat; the buffer holds those beats instead of a second read. A depth beside the fork node keeps `fork_read` as it is (Ryan, 24 Nov).
- **Where:** `sandbox/compose.py` (`link`), `lower/tasks.py`, `estimate/cycles.py`; CONTRACTS, "SNAX-DFG", "Accelerator RTL spec" and "Cost model"; snax-gvsoc's `snax/snax_group_rule.py`.

### D215 — A unit fed by several links: a join

- **Decided:** `link` takes a transient into a unit that already takes a link, on another of its inputs: the unit fires when every link offers a beat (a wire its producer's output, a buffer its oldest beat), and each producer gives one result a firing of it. A chain is then the units whose links lead to one sink, a tree: one JOBS at its sink, the group done when every sink is. A unit still gives to one link; a fork is of a read (D189). Branches into a join behind a fork must fire alike, which LOWER's fork check refuses otherwise; a branch that gives later (a longer latency, or a buffer, whose beat shows the cycle after its push) holds the other's result and so the fork, a cycle a result per cycle of the gap, which the estimate shows. It is not refused, but for one shape that never ends, which LOWER refuses: a branch that holds no beat (every unit from the fork to the join at latency 0, every link a wire) beside a later branch from the same fork. Its result is its giving firing, which waits for the join, so it holds the fork before the later branch's last firing; a buffer of depth 1 on its link into the join ends it.
- **Why:** gesummv's two row sums went through L1 into an 8-lane axpby, 3.57 × XLS's area in E7; joined, the axpby takes one sum a row from each dot row at one lane, in the same group, without the round trip (`gesummv_v4`, its links buffers of depth 1 so the axpby sees one value a row, D216).
- **Where:** `sandbox/compose.py` (`chains_problem`), `design/streamers.py` (`group_chains`), `gen/accelerator.py` (`Group.chains`, `gen.chain`), the Chisel `GroupRule`; CONTRACTS, "SNAX-DFG", "Recipe", "Task list" and "Accelerator RTL spec"; snax-gvsoc's `snax/snax_group_rule.py` and `snax_group.hpp`, and its group cases `join_*`.

### D217 — Spatial maps outside the lanes are copies

- **Decided:** the innermost spatial map around a bound tasklet is its unit's lanes; every spatial map just outside it is a level of copies of the whole unit, inside out (lanes, a set of units, a set of sets), any number of levels; every map further out is temporal, its firing loops. `bind` takes them (one outside a firing loop is refused, with `interchange_map` as the fix), copies fire in lockstep under one control unit, and the units of a group are copied alike (`link`, `fork_read`). A port whose memlet uses a copy variable is distributed, a beat per copy; one that does not is shared, one read for all those copies (D186's broadcast one level up). A port's beat spans its lanes and distributed copies, ordered by memory stride (`port_shape`), so a tile whose columns are copies arrives whole and is routed by wires: its contiguous run fills whole words, else `connect.pack` refuses it (a copy's lanes narrower than a word are sliced or packed on a channel of their own instead), and `accelerator.json` gives each port's map from (copy, lane) to its place in the beat. The executor runs each copy as a task; the estimate counts the firing loops for cycles and prices a unit, its buffers and its slicers per copy.
- **Why:** a 2-D array (gemm's inner and outer products, later conv's) is copies of the 1-D forms tier A built, chosen in the recipe by which loops run in space (Ryan, 1 Dec), with no new block and no fork per head.
- **Where:** `sandbox/transforms.py` (`bind`), `dfg/execute.py`, `design/streamers.py` (`copy_loops`, `port_shape`, `port_words`, `beat_map`), `design/check.py` (`connect.pack`), `lower/derive.py` (`memlet_values`), `estimate/cycles.py`, `estimate/cost.py`; CONTRACTS, "Recipe" and "Accelerator RTL spec"; `recipes/matmul/matmul_v3`, `matmul_v4`.

### D220 — A unit's lanes may run over several maps

- **Decided:** `bind`'s `lane_maps` (default 1) takes that many innermost spatial maps around the tasklet as its lanes, lane k the row-major index over them (a 3 × 3 window's taps as 9 lanes); every memlet uses all of their variables or none, each on a dimension of its own, which becomes that map's range; the spatial maps further out are copies (D217). The beat holds the lanes as one run, the inner map's first (`beat_map` refuses otherwise), each map a spatial dimension of the streamer, so the unit, `accelerator.json` and the model see W lanes as before. On a link, or distributed over copies, a unit's lanes need not fill whole channels alone: the beat does (`connect.pack`).
- **Why:** D217 refuses a reduction across copies, so the depthwise's 9-tap sum must be one unit's lanes, and the taps are not affine in one index (kh · row + kw · pixel), so no single map can hold them. A bind param leaves the graph's maps as they are (`unbind` gives both back).
- **Where:** `sandbox/transforms.py` (`bind`), `design/streamers.py` (`port_shape`, `beat_map`), `design/check.py` (`connect.pack`), `gen/blocks.py` (`fill_node`); CONTRACTS, "Recipe"; `recipes/dl/dwconv2d_int_v1`.

### D206 — A halo link: one stream as a row's shifted windows

- **Decided:** a halo link gives one stream's beat to a unit's T inputs as windows shifted by 0 … T − 1 elements. It holds ⌈(T − 1)/W⌉ beats, the taps are wires, `load` is its one pin, and a run (START) gives beats in − H outputs (D211).
- **Why:** a row's neighbours start mid-word and a packed stream starts on a word (D12 · D142), so three shifted streams cannot read them; a 3 × 3 window needs line buffers (open item 180).
- **Where:** `datapath/HaloLink.scala`, its place and control in `shell/AccDatapath.scala` and `ctrl/GroupRule.scala`; SNAX-GVSoC's `SnaxHaloLink` and `SnaxGroupRule` (`snax/snax_group.hpp`, its twin `snax/snax_group_rule.py`); CONTRACTS, "Accelerator RTL spec".

### D211 — A halo takes one stream and flushes its last windows itself

- **Decided:** `halo_read`, a recipe step on a bound unit, puts a halo link (D206) on the T input ports that read one container at shifts 0 … T − 1 elements (the row blur's `Y[j]`, `Y[j + 1]`, `Y[j + 2]`). One stream gives the first tap's beats, each W elements after the one before over the whole run: a streamer, or a `link` from the unit that writes the container (I2's gray, linked after the step). The later taps have neither. The link fills once a run, at START, not once a job: an elementwise unit's job is one firing. Its last H windows need H beats past the source's last, which it flushes itself (zeros loaded after the last beat), so the source gives exactly the unit's beats. A row the lanes do not fill (62 at 1 or 2 lanes) is split by a 64-bit word's elements first, then by W, so it pads to whole words and the stream runs on; a pad lane's read at an offset runs on into the next row, so the container gets whole rows after its end for the reference executor. `accelerator.json` gives the halo on its unit's group, `halos: [{name, taps}]`, its later taps in no `inputs`, a link into it to its first tap.
- **Why:** the windows start mid-word, which three streams cannot read (D12 · D142); one stream over the run serves every window, and an elementwise unit has no per-job state to refill. The flushed beats reach pad lanes only (a valid window ends inside the padded row), so any value does; flushing keeps the source as it is, where reading H beats more would make a linked producer fire H more times on pad rows of its own inputs (Ryan, 30 Nov). A property of the unit's input takes a reader or a link alike, where the agreed link form `{"kind": "halo"}` needed a writer unit, which I1's y does not have.
- **Where:** `sandbox/halo.py`, `dfg/pad.py`, `design/check.py` (`connect.halo`, `memory.halo`), `lower/derive.py` (`halo_values`), `gen/accelerator.py`, `estimate/cycles.py`; CONTRACTS, "Recipe", "Task list", "Accelerator RTL spec" and "Estimate".

### D197 — A held input may come over a link

- **Decided:** a banked unit's held, broadcast input (D190, D186) may be fed by a link instead of a streamer: its beat is taken on a row's first firing, so `link` counts it once a row (M beats against the writer's M) and the writer's T need not be the bank's. JOBS is the last unit's firings over its T. Link depth 1; t lives in no memory.
- **Why:** atax's t[i] is made by the vsum one a row and used by the bank for the row; through L1 it would cost a pass and the per-row handshake of open item 53.
- **Where:** `sandbox/compose.py` (`beats`), `gen/accelerator.py`, `lower/c.py` (`job_writes`); CONTRACTS, "Accelerator RTL spec"; snax-gvsoc's `snax/snax_group_rule.py`.

### D157 — A design's accelerators are streamer sets of one entry

- **Decided:** a design's accelerators are streamer sets in one snax_cluster entry, `snax_forge_<design>`, each with its own streamer, START and CSRs behind `snax_csr_range_demux`.
- **Why:** not entries behind `snax_acc_mux_demux`, whose 0x7C6 select can misroute a delayed write, nor address windows (open item 108).
- **Where:** CONTRACTS, "Generated hjson files" and "Accelerator RTL spec".

## Design

### D84 · D131 · D170 — The platform is its own file

- **Decided:** the platform is a file in `platforms/`, paired with the bound graph by the design step; cluster parameters and FIFO depths are design knobs, temporal loops come from the graph. The base cluster, `platforms/snax_forge_cluster.hjson` (`design from-hjson`), has one accelerator entry, `<accelerator_slot>_<design>`, and one Snitch core driving DMA and accelerator; more cores still lower.
- **Why:** graph or platform changes alone. A second core only idled at barriers, still clocked; with one, only core 0's `obs_o` matters.
- **Where:** CONTRACTS, "Platform".

### D85 — Design checks name every problem and its fix

- **Decided:** the design checks report every problem, each with its fix, before anything is written. A limit of the model's cluster is a platform field the checks hold the design to, such as the TCDM crossbar's inputs (`l1.max_xbar_inputs`, 128, the size checked against SNAX's crossbar RTL), with a note above `l1.warn_xbar_inputs` (64). SNAX-GVSoC's crossbar takes up to 256 inputs, so a point may raise the limit that far by `--set` to see a design past SNAX's crossbar, checked model against model only.
- **Why:** a design is refused before a run would assert, and the note marks costs extrapolated beyond the tables; the model's larger crossbar lets an exploration measure a design it then marks as past SNAX's own.
- **Where:** CONTRACTS, "Platform" and "Design checks".

### D12 · D142 · D169 · D174 · D180 — Streamers: one per port, packed and sliced words, shared movers

- **Decided:** one streamer per accelerator port; a bank word packs num_slc = 64 / b elements, little-endian. An input with W a multiple of num_slc is wire-sliced on num_ch = W / num_slc channels; with W dividing num_slc a slicer takes a word on num_ch = 1 and gives d_in = num_slc / W pops, only while its group is busy, cleared at start. An output is wired, or packed: d_out = num_slc / W results a word, sent when full or on the last push. Other W are refused with the fix; with an outer loop, d_in or d_out divides the innermost count. The flow places both. `share_ports` (off by default, sets in series, D158) puts a writer and reader on one set by `PORT_MUX_SEL`; a streamer starts after its group is idle (D179).
- **Why:** the streamer matches snax_cluster's, the slicer is safe in any start order, and shared movers save crossbar inputs.
- **Where:** `design/streamers.py`; `FifoSlicer`, `FifoPacker`, `SnaxSlicer`, `SnaxPacker`; CONTRACTS, "Platform" and "Accelerator RTL spec".

### D222 — A shared mover takes ports of other shapes as runs of words

- **Decided:** a shared mover's spatial bounds are those of its user with most dimensions past 1 (on a tie the widest), the slowest raised until the mover has as many channels as its widest user. A user of its bounds but a smaller slowest takes its first channels as before (D169); a user whose bounds have one dimension past 1, a run of words at that dimension's stride t, is laid on the mover's dimensions with nested strides (s_k = t times the bounds before k), so mover channel c is its c-th word, and `ENABLED_CHANNEL` switches its first channels on (with more than 32 channels the first CSR holds the highest word, as snax_cluster's streamer concatenates them). Any other shape stays `share.shape`. The tasks of one shared instance (D165) whose lanes run over another number of maps (D220) lay theirs the same way in LOWER, a run on the first task's dimensions. Sets whose ports all share one shape come out as before.
- **Why:** a model's units differ in shape (keyword spotting's depthwise reads 3 × 3 words, its pointwise 8, its conv's bias 32 in a row), so with D169 alone no two of them could share a mover; laid as runs, all five layer types share one set of movers (102 crossbar inputs down to 56). The streamer already takes its spatial strides and channel enables per task, so only the program's strides change.
- **Where:** `design/streamers.py` (`mover_bounds`, `mover_strides`, `shared_movers`), `lower/c.py`; CONTRACTS, "Recipe" (`share_ports`) and "Accelerator RTL spec"; `recipes/dl/ds_cnn_v1_1`.

### D225 — A port mux gives an idle group's units zeros

- **Decided:** on a shared reader mover, a user whose group is not selected gets data 0, not the mover's data; its valid was already 0, and the writer side already takes only the selected user's data.
- **Why:** with the mover's data wired to every user, every unit on a shared mover computed on every group's beats. At gate level keyword spotting's shared model spent about 2.4 µJ of its 8.3 in units that were idle, so sharing the movers cost energy where SNAX-GVSoC, which counts only the units that fire, saved it. The zeros cost one AND a bit of each user's data.
- **Where:** `hw/chisel/.../shell/PortMux.scala` and its spec.

### D226 — A held seed, loaded in parts

- **Decided:** `hold_seed(unit, words)` holds a unit's seed: its streamer reads it once per value of the loops of more than one pass its memlet uses, not for every fold, `words` words a beat in as many parts as the beat takes (a loop more on the streamer, innermost). The unit takes the P parts into a register on the first job of every SEED_JOBS jobs (a R/W CSR, the unit's jobs over its seed's loads) and starts every fold from it; no prefetch of the next load. The unit is marked `hw.hold_seed`; a carried seed (D192) or a bank's (D194) is refused. The estimate prices the parts as cycles before the folds they seed and the register as its bits. Its registers cost their bits in area and leakage and one load of their bits per load, not per firing, as D154 prices a held flop. LOWER writes the parts loop and SEED_JOBS, `accelerator.json` the seed's `seed_parts`; SNAX-GVSoC takes it and the Chisel builds it: the control unit pops the parts at the job's first beat (its jobs mod SEED_JOBS in `<unit>_seed_jobs_counter`, the load in `<unit>_seed_loaded`, the part in `<unit>_seed_part`), the wrapper keeps them in `<unit>_seed_reg`, the seed's port a part wide; a copied unit's seed is held as one beat across its copies.
- **Why:** a broadcast seed (D221) is read again for every fold it seeds, and its streamer is as wide as its beat. Keyword spotting's conv reads its 64 int32 bias, the same for all 125 pixels, every 40 cycles on 32 of its 49 crossbar inputs; held and read 4 words a beat, the conv takes 21, the separate model 74 instead of 102 at the same cycles but 8, and the estimate's GOPS/W/mm² rises by about 17 % (its registers priced per load). SEED_JOBS is a CSR because the unit does not see its streamer's loops and a shared or reused unit may seed a different number of jobs per task. Amends D221 for a held seed; D190's held inputs stay a bank's.
- **Where:** `sandbox/hold.py`, `design/streamers.py` (`held_seed`, `hold_parts`, `seed_load`, `port_loops`), `estimate/data.py`, `estimate/cycles.py`, `lower/derive.py` (`seed_jobs`, `held_values`), `gen/accelerator.py`; snax-gvsoc's `snax/snax_group.hpp`, `snax/snax_group_rule.py` and its group case `held_seed_p2_f3`; Chisel's `ctrl.GroupRule` and `shell.ShellWrapper` (`seedRegister`); CONTRACTS, "Task list" and "Accelerator RTL spec"; `recipes/dl/conv2d_int_v1_1`, `ds_cnn_v1_2`, `ds_cnn_v1_3`, `ds_cnn_v1_4`.

### D236 — A held seed loaded one job ahead

- **Decided:** `hold_seed(unit, words, ahead)` with `ahead` 1 gives the unit a second seed register: during the job before a load, the control unit takes that load's P parts from the seed's streamer into it, and at the load's first beat it becomes the seed the folds start from. Only a task's first load pays its parts before its first beat. A job shorter than P waits for the rest, and the estimate prices that wait; a seed of one job per load (SEED_JOBS 1, batch 1) is allowed. `ahead` 0, the default, is D226 as it stands. The estimate prices the task's first load and any wait, and the second register as its bits; LOWER writes the same parts loop and SEED_JOBS; `accelerator.json` carries `seed_ahead`; SNAX-GVSoC and the Chisel take the parts on the job before the load. A copied unit's seed is held as one beat across its copies, as D226's now is. Its registers cost their bits in area and leakage and one load of their bits per load, not per firing, as D154 prices a held flop. Amends D226.
- **Why:** at batch 1 each MLP bias seeds one job, so D226's parts at the job's start cost a cycle each on every job (R1: +100 cycles at 8 × 16, 2 words a beat). Taken while the previous job runs, as FlexiGen takes its C, the narrow port costs no cycles: the bias port of `mlp_int_v5` falls from $N_u/2$ words to `words` at R1's cycles. Off by default, so keyword spotting's held designs keep their RTL, numbers and gate-level rows.
- **Where:** `sandbox/hold.py`, `design/streamers.py` (`seed_ahead`), `estimate/cycles.py`, `gen/accelerator.py`, `gen/blocks.py`; snax-gvsoc's `snax/snax_group.hpp`, `snax/snax_group.cpp`, `snax/snax_cfg.py`, `snax/snax_group_rule.py`, the group cases `held_seed_ahead_p2_f3` and `held_seed_ahead_drain_p3_d2` and the fixture `forge/mlp_int_v5_1_held`; Chisel's `ctrl.GroupRule`, `shell.ShellWrapper`, `AcceleratorSpec`, `AccCtrl` and `AccCsr`; CONTRACTS, "Recipe", "Task list" and "Accelerator RTL spec"; `recipes/dl/mlp_int_v5_1`.

### D237 — An output drained in parts

- **Decided:** `drain_output(unit, words)` makes the writer of `unit`'s output, the last unit of its chain, `words` words a beat: the unit's outputs for a job go into a register and leave in P parts, $P = \lceil w_t / \text{words} \rceil$ for the output's words $w_t$ at each element type the port takes (D231), while the next job computes; a job that ends before the previous drain has left waits, and a task's last drain adds its P beats. A parts loop innermost on the writer, as D226's on a seed. Refused on a link, a fork, a bank's output or a carried one. The estimate prices the last drain, any wait and the register as its bits; `accelerator.json` carries the output's `drain_parts`; SNAX-GVSoC and the Chisel drain the register a part a beat. A copied unit's output is drained as one beat across its copies. Its registers cost their bits in area and leakage and one load of their bits per load, not per firing, as D154 prices a held flop.
- **Why:** a unit that gives its outputs once per job keeps a writer as wide as all of them, idle on most beats, and `mlp_int_v5`'s writer is built at int32 for layer 3's logits (D231): $N_u / 2$ words for one word of int8 in layers 1 and 2. Drained while the next job runs, as FlexiGen's D, the writer takes `words`; with D236 the array's bias and output ports cost $B_w + B_o$ inputs instead of $N_u$.
- **Where:** `sandbox/drain.py`, `design/streamers.py` (`drained`, `drain_load`, `drain_parts`), `design/check.py` (`connect.drain`), `estimate/data.py`, `estimate/cycles.py`, `lower/derive.py` (`held_values`), `gen/accelerator.py`, `gen/blocks.py`; snax-gvsoc's `snax/snax_group.hpp`, `snax/snax_group.cpp`, `snax/snax_cfg.py`, `snax/snax_group_rule.py`, the group cases `drain_p4_f3` and `held_seed_ahead_drain_p3_d2` and the fixture `forge/mlp_int_v5_1_drain`; Chisel's `ctrl.GroupRule`, `ctrl.GroupCtrl`, `shell.ShellWrapper`, `AcceleratorSpec`, `AccCtrl` and `AccCsr`; CONTRACTS, "Recipe", "Design checks", "Task list" and "Accelerator RTL spec"; `recipes/dl/mlp_int_v5_1`.

### D86 · D105 · D144 — Memory: planned by passes, chained through L1, padded in the data

- **Decided:** the memory plan comes from registered residency, layout and placement passes, contiguous by default, with pins; `padded_rows` avoids bank conflicts, set by `--set`, never a recipe. A reader in L1 waits on its container's writer. Padding is in the data: a split dimension pads to a multiple of W, a container to whole DMA beats, with zero or the fold's identity. A fold reads a tail another unit wrote only if the producer yields the identity on pads (dot 1 at W_mul = W_sum = 10), else `connect.pad` refuses (open item 106).
- **Why:** each pass is one choice; the only wait between accelerators is a real dependence; masks would cost hardware in every block.
- **Where:** CONTRACTS, "Memory plan and design point"; `lower/layout.py`, `dfg/pad.py`.

### D231 — A port's element type may differ per task

- **Decided:** an instance's port may take containers of several element types over its tasks when all are signed or all unsigned ints. The unit is built at the widest (the array's mul at int16 × int8 into int32; the requant tail's output at int32); a narrower input is sign- or zero-extended into the lanes, a narrower output takes each lane's low bytes (its task's own bounded body bounds the values, D203 judged at each node's literals, D230). The streamer is sized for the widest type (the A port 16 channels at int16, the tail's writer 32 at int32); a task of a narrower type switches on its first channels (`ENABLED_CHANNEL`, as D222's runs) and its strides are its own, its words one run on the widest's dimensions. Per element type the port has its own beat map (`beat_map`, D217), all of a type's tasks agreeing as today; a per-task CSR `<UNIT>_<PORT>_TYPE` (rw, ceil(log2 n) bits, after the unit's other CSRs) picks the map, its value the type's index in the port's `dtypes` (widest first). A port of one type is as before, with no CSR. `connect.dtype` refuses a mix of signedness, a port on a link, fork or halo, a seed, broadcast or held port, a type that is not whole words (no slicer or packer), and a narrower beat that is not one run of words.
- **Why:** E V is the only int16 product of the layer; one array that takes it costs the wider multipliers (about +150 000 µm² over 512 int8 multipliers) and one mux per port, where a second array costs as much area plus 32 to 56 crossbar inputs. The same mux lets the tail write int8 or int32 (Ryan, 6 Dec).
- **Where:** `design/check.py` (`connect.dtype`), `design/streamers.py` (`port_types`, `unit_dtypes`, `type_bounds`, the streamer's `dtypes`), `lower/derive.py`, `lower/c.py`, `gen/accelerator.py`, `gen/gvsoc.py`, `estimate/`; snax-gvsoc's `snax/snax_group.cpp` and `snax_cfg.py`; Chisel's `ShellWrapper` and `AccCsr`; CONTRACTS, "Accelerator RTL spec", "Task list" and "Design checks"; `recipes/dl/mm_tail_int_v1`, `mm_tail_int_v2`.

### D233 — A placement that reuses a dead container's bytes

- **Decided:** a placement pass, `reuse`, chosen by `--set memory.passes.placement=reuse` (never a recipe, as D86's passes), numbers the program's steps in the body's order (an accelerator task, a linked group's run as one, a DMA copy) and gives each container the steps from its first task to its last (`lifetimes`). In the order of their first steps, each container takes the lowest aligned base clear of every container placed so far whose steps meet its own; a pin keeps its bytes throughout. `memory.overlap` passes two containers that share no step, whatever placed them. LOWER makes the first task on a container wait for every task on a container whose bytes it takes over (its loads, streamers and store), so a pipelined schedule cannot write them early.
- **Why:** with every container apart, a layer that keeps each intermediate in L1 (E2E3's T1: 179 KiB) does not fit the 128 KiB every other workload runs on, though at most a few of its containers live at once; a compiler reuses them. The pass is opt-in, so every other design's plan and task list stay as they are.
- **Where:** `design/memory.py` (`lifetimes`, `reuse_placement`), `design/check.py` (`memory.overlap`), `lower/derive.py` (`taken_over`); CONTRACTS, "Memory plan and design point", "Design checks" and "Task list".

### D218 — A tiled layout for an array's operands

- **Decided:** a layout pass, `tiled`, chosen by `--set memory.passes.layout=tiled` (never a recipe, as D86's `padded_rows`), stores a container in tiles of the block a beat takes when every node touching it takes the same block of two or more dimensions (the inner array's 8 × 8 of A, B and C): row-major inside a tile, the tiles row-major, GeMMX's layout. A layout is then affine in a tile's index and the index inside it; LOWER splits each step into whole tiles or a step inside one, and refuses a beat or loop that runs across tiles. The same layout in L2 and L1, so the DMA moves one block and data.h writes the data tile by tile; the reference and the kernels stay on the logical arrays.
- **Why:** a row-major tile is 8 words a row apart, a 2-way bank conflict at N = 64 and 4-way at 128 (GEMM1's plan); a tile in order is 8 consecutive words, 8 banks. The layout is free at run time (the data is written so), unlike `data_transpose` (D182), and a data choice, unlike D208's transposed kernels. A container also read a row at a time (gemm's C, by the axpby) stays row-major.
- **Where:** `design/memory.py` (`tiled_layout`), `design/streamers.py` (`port_tile`), `lower/layout.py` (`Layout.tiled`), `lower/derive.py` (`memlet_values`), `gen/data.py`; CONTRACTS, "Memory plan and design point".


### D219 — Interleaved tiles for an array's operands

- **Decided:** a layout pass, `interleaved` (`--set memory.passes.layout=interleaved`), is `tiled` (D218) but gives the p tiled inputs a node reads together, their tiles whole DMA beats, a slot of p times the largest tile in L1, when p slots fit a whole number of times in a row of banks; placement then puts input j's tiles in the gaps j tiles after the first's. Two operands' tiles then never share a bank, whatever tiles a firing reads. L2 keeps the tiles packed (data.h as D218), and the DMA moves a gapped container as a 2-D copy, a tile a row.
- **Why:** tiled, an 8 × 8 int8 tile is one bank group of four, and A's tile (m_t, k_t) is on group k_t mod 4 while B's (k_t, n_t) is on n_t mod 4: in a quarter of the firings both read one group, which cost the inner array at 64³ 128 of its 164 stall cycles on SNAX-GVSoC. Interleaved, A's tiles are on the even groups and B's on the odd ones. It costs no L1 (the gaps are each other's tiles), but its 2-D copy, a burst a tile, costs time: at 64³ on SNAX-GVSoC A's and B's copies take 338 and 311 cycles against tiled's 1-D 112 and 85, more than the group's 162 cycles saved (1482 against 1251 in the window), and the RTL takes longer still (open item 196). Tiles smaller than a beat (A at M_u = 4) stay packed; C, which the array writes a whole row of banks at a time, is left alone.
- **Where:** `design/memory.py` (`interleaved_layout`, `contiguous_placement`), `lower/layout.py` (`Layout.tiled`'s slot, `tile_slot`, `dma_side`), `lower/derive.py` (`dma`), `design/check.py` (`memory.align`, `memory.overlap`); CONTRACTS, "Memory plan and design point".

### D234 — A staggered pitch for a beat that meets itself in a bank

- **Decided:** a layout pass, `staggered` (`--set memory.passes.layout=staggered`, never a recipe, as D86's `padded_rows`), takes each container's beats from every streamed port on it (copies and lanes, D217; lanes alone without copies) and gives its rows the pitch, in whole words from the row's up to a row of banks more, that brings its worst beat to the fewest words on one bank, the smallest such; a container whose beats already meet in no bank, or no better, stays contiguous. The pitch is L1's, the same in L2, so the DMA copies one block.
- **Why:** an inner array's int32 C block is 8 rows of 4 words; at rows of 256 bytes, the 32 banks' span, contiguous puts the 8 rows on 4 banks and `padded_rows`' odd pitch (one bank a row) leaves 4 words a bank, which held the transformer layer's array tasks 15–22 % over the estimate on SNAX-GVSoC. A pitch one block row longer puts the block on the 32 banks once. `tiled` (D218) would too, but only where every node takes the same block, and the requant, rqadd and qmul read those outputs along a row.
- **Where:** `design/memory.py` (`staggered_layout`, `_beat_offsets`); CONTRACTS, "Memory plan and design point".

### D87 — The design point is LOWER's only input

- **Decided:** `design_point.json` holds the bound graph, the platform, the resolved streamers and the memory plan; it is checked again on load and is SNAX-LOWER's and the generator's only input.
- **Why:** what was decided is one file, and LOWER derives without deciding.
- **Where:** CONTRACTS, "Memory plan and design point".

## Lower and program

### D64 · D75 · D158 · D179 · D183 — The task list is derived; its schedule says what overlaps

- **Decided:** the task list is derived: per accelerated node `configure`, `start` and `sync`, loads and stores from the memory plan, `after` for data dependences only, one wait per component, names derived. Schedules (`--set design.schedule=`): `serial` (default) syncs on the previous accelerator before each start, configures before that sync; `sequential` syncs right after every start; `pipeline` drops the serial sync; `pipeline_compute` also gathers starts waiting only on loads; a store moves past later starts. A group never runs two tasks at once. The estimate takes the longest path through the runs (D155), control per own group (D154 · D172); the quiet build runs pipelines serially (open item 140).
- **Why:** lowering adds only needed waits. Serial $c_1 + r_1 + r_2$, pipeline $c_1 + \max(r_1, c_2 + r_2)$, pipeline_compute $c_1 + c_2 + \max(r_1, r_2)$; sequential gives each step its own cycles, to compare a copy (D182).
- **Where:** CONTRACTS, "Task list" and "Estimate"; `lower/derive.py`, `estimate/schedule.py`.

### D135 — The task list becomes C on snRuntime

- **Decided:** one program per design point: each step on the core owning its component, D64's waits as polls, the DMA waited on for dependences only, two `mcycle` reads bounding the window. The quiet build (`-DFORGE_QUIET`, `forge_quiet.elf`) waits on every start (a pipelined program's: D202), marks each section in CSR `0x7c5` (core 0's `obs_o`) and prints nothing, in preprocessor blocks, so the default build is unchanged.
- **Why:** RTL and model run the same program; the quiet sections serve power.
- **Where:** CONTRACTS, "Generated hjson files"; `lower/c.py`.

### D202 — A pipelined program's quiet build marks the program window

- **Decided:** under `pipeline` and `pipeline_compute` the quiet build keeps the default build's waits (no wait on every start) and marks one section, `run` labelled `program window`, from the program's first step to the check; the energy run prices every schedule's quiet build. Serial and sequential programs, and every default build, are unchanged. Amends D135 and D177.
- **Why:** a quiet build that waits on every start runs a pipelined program serially, so neither its gate-level power nor its energy run saw the overlap; the program window is the span every level compares (CSYN2).
- **Where:** `lower/c.py`, `flow/run.py` (`energy_elf`); CONTRACTS, "Generated hjson files".

## SNAX-GVSoC

### D120 · D121 · D122 · D125 — SNAX-GVSoC follows the RTL, by measurement

- **Decided:** the Snitch core sends CSRs 0x3C0 to 0x5FF as 32-bit IO requests to an accelerator component per core, so a SNAX block is a plain IO slave. GVSoC's iDMA model is kept and fitted to snax_cluster's iDMA RTL by measurement. The crossbar takes the SNAX ports, cores and AXI, numbered as on the RTL, and copies its sparse arbiter, checked in Verilator. Loads follow the RTL: one integer load in flight. Fetch keeps GVSoC's cache (open item 65).
- **Why:** reuse GVSoC's models where they fit and copy the RTL where cycles depend on it, each checked.
- **Where:** ARCHITECTURE, "SNAX-GVSoC"; snax-gvsoc's `docs/notes/NOTES.md`.

### D134 — Three files are the contract with SNAX-GVSoC

- **Decided:** per design point, the cluster hjson, the streamer hjson and `accelerator.json` are read by SNAX-GVSoC at run time (`snax_cfg.py`); snax-gvsoc's `forge/` fixtures are those files, checked in.
- **Why:** a sweep compiles nothing, and snax-gvsoc's tests need no snax-forge.
- **Where:** CONTRACTS, "Generated hjson files" and "Accelerator RTL spec".

### D137 — Events in two stages

- **Decided:** SNAX-GVSoC's traces go to one `events.log`, a level turns trace names on, lines are linked by ids. snax-forge's converter renames, never recounts, and cuts the window.
- **Why:** the model owns what it counts and snax-forge only names it.
- **Where:** CONTRACTS, "Profile and trace"; `run/`; snax-gvsoc's `docs/EVENTS.md`.

### D123 · D223 — SNAX-GVSoC is checked against the RTL by one ELF

- **Decided:** snax-forge's ELF runs on SNAX-GVSoC and on snax_cluster's RTL. The data must match exactly; each group's BUSY_COUNTER is compared by its gap beyond the group's streamer fill or a floor of 20 cycles, the larger (D223), $e = \max(0, |c_\text{RTL} - c_\text{GVSoC}| - \max(\text{fill}, 20)) / c_\text{GVSoC}$. The worst counter gives the verdict: PERFECT when all are equal, NEAR up to 10 %, WARNING up to 15 % (each with an open item, neither blocks a merge), FAIL beyond or on any data error.
- **Why:** the BUSY_COUNTER counts the streamer's head start, which the core's timing sets and SNAX-GVSoC does not model (open items 65, 67). snax-forge never runs RTL; snax_cluster's `snax-forge-check` does. The floor (Ryan, 4 Dec): an instruction-block fetch between a task's streamer start and its START gives the streamer up to a FIFO of beats' head start, wherever the compiler lays the code, and on the two simulators it lands at different tasks (their I-caches differ); a short task's counter moves by up to that many cycles (keyword spotting's 12-beat layers: 13 against 24), which as a share of the count failed designs whose data and every other counter agreed.
- **Where:** CONTRACTS, "Bundle"; docs/TOOL.md section 6.

### D195 — Fixtures and check sets by feature

- **Decided:** snax-gvsoc's `forge/` holds one folder per integration feature (groups, links, fork, bank, hold, carry, seeds, broadcast, slicer, packer, schedules, and more), each at its smallest showing size (`FORGE_FIXTURES`); types and ops go to the datapath testbench. RTL fixtures and recorded runs use forge/'s designs, a recorded run keeping GVSoC's outputs and its inputs' sha256. `forge-set quick` is about five points, one per feature group, `full` adds one point each at i8, i16 and i32; a task's own set lives only while it is open.
- **Why:** a folder per type and op grew the sets without testing more integration; the datapath vectors check each bit for bit.
- **Where:** snax-gvsoc's `forge/README.md`; `snax_forge/flow/forge_set.py`.

## Flow and estimate

### D136 · D108 — The flow runs the loop once and decides nothing

- **Decided:** `pixi run flow` runs the inner loop once on SNAX-GVSoC: lower, gen, build when needed, sw, gvsoc, check (the program's exit code, `total_cycles` its window), into a folder named after every `--set`, with no backend flag. It also starts from a bound `.snaxdfg`, the suffix telling the forms apart.
- **Why:** one command from recipe to checked run; a hand-edited graph can be run and checked, not replayed or swept (open item 34).
- **Where:** `flow/run.py`; CONTRACTS, "Profile and trace".

### D155 — An ideal estimate, and what it is not

- **Decided:** per group, snax-gvsoc's group rule on ideal streams, groups adding through L1; unmapped work at one cycle per iteration and a copy (D182) at the DMA's measured rate, each a labelled constant; the total adds all three. The expected BUSY_COUNTER (cycles + fill) is a guide, not a check. `bank_bound`, ⌈Σ beats × num_ch / n_banks⌉, bounds the streams' L1 time.
- **Why:** a quick number before any run. A run's BUSY_COUNTER includes bank conflicts and is shortened by the streamers' head start.
- **Where:** CONTRACTS, "Estimate".

### D154 · D172 — A first-order cost model on clock-gated blocks, before synthesis

- **Decided:** a block costs its fires, each its comb energy and its register bits loading (e_load); a holding flop costs nothing dynamic, as clock gating makes it (leakage apart, D201). Control is its bits × e_ctrl every cycle its own group is busy, e_ctrl measured on the clock-gated forge accelerators (5.45 fJ a bit and cycle on nangate45); its area is its flops' plus an equal comb area. The table is `snax_forge/char/<tech>.json`, snax-forge-experiments' clock-gated `char.json` (X37).
- **Why:** an early estimate (about 30 % on the large costs), no synthesis in the loop. Clock-gated (X79 · X87 · X88), a held bit costs about 0.07 fJ a cycle against 7.1 fJ ungated, so the hold term (0.004 pJ on dot 3) is dropped.
- **Where:** CONTRACTS, "Cost model"; `snax_forge/char/README.md`.

### D176 — A block priced at its width pair

- **Decided:** the block table holds each block at its width pairs (X89); a unit is looked up at its widest input and its output (a SimdLanes' at most its op's width, a Mac's at its output, unsigned as signed). Over lanes: `copy` from the pair's point, a narrow fold's `slope` (int64 cost per lane × w_in / 64), a narrow LinkBuffer the int64 one × w / 64. A FifoPacker is keyed by lane type and d_out, a FifoSlicer by lane type, lanes and d_in (D180). A seeded fold (D163) costs its `unseeded` entry until measured. A SimdLanes or Mac whose inputs differ in width is looked up at its own pair first where measured (int8 × int32, X98), in either order, else at its widest input.
- **Why:** synthesis removes logic on copied sign bits, so a narrow block costs what it computes; one point per pair and one rule over lanes keep the table small.
- **Where:** CONTRACTS, "Cost model"; `snax_forge/char/README.md`.

### D167 · D178 · D200 — The cost in six parts and the cluster's fixed ones, the crossbar by input kind

- **Decided:** a design's cost is reported in six parts (datapath, control, streamers, crossbar, memory, DMA), with shares, the total and the design alone (datapath, control, streamers, crossbar). The core (Snitch and I-cache) and the rest of the cluster are fixed parts, in area and leakage only, from one synthesized cluster (`cluster_fixed.json`, X103); the DMA's area and leakage are that cluster's DMA. Streamers, crossbar and banks use snax-forge-experiments' clock-gated tables (`pixi run import-costs`), extrapolated with a note. A reader's crossbar inputs are read-only, a writer's write-only, an access $e_{access}\thinspace(1 - g_k(b))$, the full $e_{access}(b, b)$ less its kind's saving (`xbar_kinds.json`, X93). The csr is not costed. nangate45 only.
- **Why:** the estimate shows the parts a user can change, and the area beside a side-by-side cluster's needs the core and the DMA too; the core's energy is never in the design's. The table's $e_{access}$ is a read-write input's (X71): dot 3 paid 0.67 to 0.81 of it, by kind 0.94 to 0.99 at W ≤ 8.
- **Where:** CONTRACTS, "Cost model"; `char/tables.py`, `estimate/cost.py`.

### D177 — The dynamic energy: the model's counts at the static prices

- **Decided:** a run's dynamic energy is D167's six parts with SNAX-GVSoC's counts at the static prices (D154 · D172, D176), per window between counter snapshots (core 0's writes to CSR `0x7C5`, D135; the end). A unit costs firings × span, a link or packer its producer's pushes, a slicer its pops, control its group's busy cycles, a mover its requests by kind (D178), banks the grants, a copy its L1 accesses (D184); a refused request a fraction of a granted one's (D210). Amended by D204, D205, D210. A pipelined run (D179) is its quiet build's one window, the program window (D202).
- **Why:** prices are full-rate granted requests, so static and dynamic differ only where the run differs from the graph; trends, not accuracy.
- **Where:** CONTRACTS, "Cost model"; `estimate/dynamic.py`, `run/snapshots.py`, `flow/energy.py`.

### D184 — A copy is costed by its L1 accesses

- **Decided:** a copy (D182) costs its L1 accesses and the DMA engine's bursts: a DMA beat is one access on its superbank's port, touching all its banks, so a one-element burst is 8 bank reads and 8 bank writes plus one read-only and one write-only crossbar access (D178), and the engine's $e_{burst}$ (106.40 pJ on nangate45, X102: the DMA's and the AXI's energy over a 4096-burst copy, less their idle floor), in the static estimate and in the dynamic energy (D177). The core's loads and stores stay uncosted. X95 measures the copy at gate level, X96 its 8 accesses each way a burst. Amends D167, D177 and D182; amended by D204 (no crossbar access, $e_{burst}$ the DMA alone, 78.08 pJ, X113).
- **Why:** a copy's traffic is memory and interconnect accesses and the engine's own work, priced from existing tables.
- **Where:** CONTRACTS, "Cost model"; `estimate/__init__.py` (`copy_bursts`), `estimate/dynamic.py`; snax-gvsoc's `snax_tcdm_xbar.cpp`.

### D216 — A unit behind a wire from a fold pays each partial sum

- **Decided:** the estimate prices a unit's comb once per change of its inputs, not once per firing (`switches`). A fold's output is its accumulator, which changes on every firing; a wire passes each change on, a buffer only its loads, and a unit at latency 0 passes its inputs' changes to its output. So a unit behind a wire from a fold that gives once per T firings pays its comb T times a firing. The packer behind such a unit and the fold's extra drive are not counted. A recipe that links a fold's result into a unit buffers it (`gesummv_v4` at `D` = 1, `dot_v6`, `matvec_v6`); the RTL keeps a wire a wire (gating it by its valid is open item 191).
- **Why:** JOIN1 measured `gesummv_v4` over wires: PT put the axpby at 1,936 pJ against 282 pJ behind slicers (173 toggles per input net against 31), 6.8 × its price per firing, while the estimate called wires cheaper than buffers. With the rule the estimate gives 2.26 nJ.
- **Where:** `estimate/cycles.py` (`_switches`), `estimate/cost.py` (`Block.switches`, `block_cost`); CONTRACTS, "Cost model".

### D201 · D224 — The energy is the whole cluster's, at the platform's clock

- **Decided:** every part's leakage is looked up beside its area (banks from CACTI's itrs-lstp cells, X47 · X100; blocks, streamers and crossbar from their synthesis, X101), and everything placed leaks for the whole run, with no power gating. The platform carries the cluster's clock (`clock_ns`, 2.5 ns on `snax_forge.json` and `small16.json`); the cost tables keep the 10 ns their prices were measured at. Every energy is stated at the platform's clock and is the whole cluster's: the six parts' dynamic energy, the core's and the rest's idle floor (18.79 pJ a cycle; the DMA's is in its part since D205) and every part's leakage (the six parts', the core's, the rest's), each side (the design's six parts; the core and the rest) by its factors from snax-forge-experiments' `clock_scale.json` (X128 · X130, imported with the tables; 1 at the table's clock, and a clock without factors reported uncorrected). The estimate's `energy` is this total and the DSE's objective, `dynamic` the six parts alone; the energy run reports the same background per window and `program_whole` over the program; `paper/` rows count the quiet build's program windows (`cycles`, the default build's `default_cycles` beside) and carry `total_nj`.
- **Why:** energy without leakage favours designs that run longer, and the paper compares clusters whose baselines (GeMMX, the Snitch clusters) are priced whole at gate level. At 2.5 ns the 512 array, synthesized for 2 ns, reaches 392 MHz, and the 10 ns netlists corrected by its factors give the same winners (X128 · X130). Quiet windows are what the gate level measures, so Atelier and the netlist compare on the same cycles.
- **Where:** CONTRACTS, "Platform", "Cost model" and "The energy run"; `char/tables.py` (`Clock`, `clock_at`), `estimate/__init__.py` (`clock`, `leakage`, `energy`), `flow/energy.py` (`Background`), `paper/run.py`.

### D235 — The workload figures count the run side, its hidden configuration left out

- **Decided:** a `paper/` row also carries the run side, the quiet build's `streamer_config`, `acc_config` and `run` windows alone, without the DMA's and the check's (`run_cycles`, `run_dynamic_nj`, `run_total_nj`, the whole cluster over its cycles as D224 counts it); the workload figures use it, the program's columns stay beside. Its cycles leave out the configuration the default build hides: each run's configuration windows up to the cycles of the run before it, never the first run's (`run_hidden_cycles`); their dynamic energy stays, the background shrinks with the cycles. A program of one window (a default build's, a pipelined schedule's, D202) has no run side. Amends D224 for what the figures count.
- **Why:** the run side tells about the accelerators, as OpenGeMM's and FlexiGen's run windows do. The quiet build waits on every start to keep its windows apart, but the serial schedule configures before its sync (D64) and the CSR managers take the next task's values while a run goes, so the default build hides that configuration, as FlexiGen's program hides its own; OpenGeMM's program does not, and keeps it. On the six gate-level stars of R6 the default build is shorter than the quiet program less the hidden cycles, so the count is conservative.
- **Where:** `flow/energy.py` (`RUN_SIDE`, `run_side`, `hidden_config_of`), `paper/run.py`; CONTRACTS, "Profile and trace" (its energy run); snax-forge-experiments X134, X141.

### D210 — A refused request costs a fraction of a granted one

- **Decided:** in SNAX-GVSoC's energy run a refused request costs $r_s$ of a granted beat in the streamers and $r_x$ of a granted access in the crossbar, and nothing in the banks. Both are measured on the blocks alone (snax-forge-experiments X121): $r_s$ per mover, its reader's `r_refused` in `streamer.csv` (0.07–0.26 on nangate45, falling with FIFO depth and channels; `r_strm` 0.1505, their mean, where a table has none), $r_x$ = 0.0018 (the interconnect's refused requests against the same grants with none refused). `mvt_v4`'s contiguous and padded rows and `bicg_v2` int64 sequential against pipeline are the checks at gate level; R1's fit on the first gave 0.085 and 0 (X111). The static estimate stays conflict-free (D155). A stalled datapath's input changes stay unpriced (open item 137). Amends D177.
- **Why:** priced as a grant, contiguous mvt came out 32 % above its padded twin against the netlist's 10 %; at gate level a refusal costs the stall cycle's clock, which D205's floor already pays.
- **Where:** CONTRACTS, "Cost model"; `estimate/dynamic.py` (`price`, `Prices.r_movers`), `char/tables.py` (`Terms`, `streamer_refusal`).

### D204 — The DMA's L2 ↔ L1 transfers are priced, a copy takes no crossbar access

- **Decided:** a DMA beat between L2 and L1 costs the engine $e_{l2}$ (55.10 pJ, X112 · X122) and a write (load) or a read (store) on each bank of its superbank; in the energy run the banks' accesses beyond the movers' grants and the copies' beats are the transfers, in the static estimate the memory plan's (each L1 container with an L2 home, loaded if read, stored if written, in whole beats). A copy's beats take the DMA's port, not the crossbar, and the engine's $e_{burst}$ is the `dma` group alone (78.08 pJ, X113). Both go to the DMA part, the figures included; the program window is compared on every design. Amends D184.
- **Why:** at gate level the transfers cost 7–16 nJ a program at int8 and about 57 nJ at int64, the model nothing; the copies' crossbar sits at its floor; the AXI's share is in the rest.
- **Where:** CONTRACTS, "Cost model"; `estimate/__init__.py` (`transfers`, `parts`), `estimate/dynamic.py`.

### D205 — The idle floor of the parts that stay clocked

- **Decided:** the streamers (0.130 pJ a cycle per streamer and per channel), the crossbar (1.251 + 0.0596 pJ per input) and the DMA (3.358 pJ) pay their idle floor every cycle, in the dynamic energy: an energy-run window over its cycles, the static estimate over `total_cycles`; fitted on every cluster netlist's configuration window (28 of 32 netlists, 12 kernels) and checked by leaving each kernel out of the fit (X112 · X122). Neither an intercept for the streamers nor a price per short transfer is added: on the smallest designs each would move a total by under 3 % (X122). The datapath, control (at most 0.27 pJ a cycle together, clock-gated) and banks have none. The DMA's floor leaves the background (D201), which keeps the core's and the rest's. Amends D154 · D172 for those parts and D201.
- **Why:** clock and idle logic are dynamic energy; without them the long forms came out 0.57–0.79 of the netlist and dynamic energy did not fall with cycles as at gate level.
- **Where:** CONTRACTS, "Cost model"; `char/tables.py` (`Terms.floor`), `estimate/__init__.py` (`floor`), `estimate/dynamic.py`, `flow/energy.py` (`Background`).

## Viewers, reports and docs

### D55 · D57 · D99 — Local viewers that only draw; reports for people and LLMs

- **Decided:** the viewers are a local server on 127.0.0.1 plus a static page: stdlib only, no build step, offline, every POST `application/json`, one vendored library for the DFG layout (D185). `view` shows runs, `view-dfg` `.snaxdfg` files, `edit-dfg` a session saved as a new recipe in `recipes/custom/`. Python answers every fold, lookup and step; the page only draws, its state in the URL hash. Reports are Markdown from dataclasses in HLS reports' layout, every number from the design point, profile or trace.
- **Why:** nothing to install, a view never disagrees with a report, and LLMs read the reports.
- **Where:** `viz/`, `report/`; CONTRACTS, "Recipe".

### D185 — The DFG page: a flat graph laid out by ELK

- **Decided:** the DFG page draws a step as a flat graph: loops as a chain of boxes, edges through the loops their subsets use, hardware keyed by what it is (`unit:<instance>`, `link:<from port>><to port>`, `slicer:`/`packer:<instance>.<port>`) and drawn once, a temporal mux and demux per task after `share`, each group one box. Python decides every box, port, edge, text and id (`viz/dfg/drawing.py`); the page measures boxes and lays them out with ELK (elkjs, vendored, in its worker), edges at right angles.
- **Why:** nested frames overlapped once links, slicers and packers sat together; only the browser knows text sizes.
- **Where:** CONTRACTS, "Recipe"; `viz/dfg/drawing.py`, `viz/static/graph.js`.

### D26 · D46 — Contracts are dataclasses, written down and checked

- **Decided:** contracts are Python dataclasses with `to_dict` / `from_dict` and plain JSON until the contract freeze (M6), versioned schemas after. They are written in `docs/CONTRACTS.md`, and every snippet in it is checked against its source.
- **Why:** one source for each artefact's form, and a document that cannot drift from the code.
- **Where:** CONTRACTS, "Conventions"; `tests/test_contracts.py`.

### D117 — The documents stay short

- **Decided:** one fact in one place; a decision only for a choice someone may want to reverse; done tasks out of STATUS at each milestone close; prose one line per paragraph, so a diff shows only what changed.
- **Why:** people and LLMs read the documents before every change; every extra line is read again.
- **Where:** the rules at the top of this file; `util/md_reflow.py`.
