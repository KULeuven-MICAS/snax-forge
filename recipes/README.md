# Recipes

A recipe is SNAX-SANDBOX's ordered list of transforms (CONTRACTS, "Recipe"), in a folder by category; `custom/` is where the editor saves. Every other recipe carries a versioned `name`, an `id` that says what it builds and a `description` (D188). The table below lists them all; `tests/sandbox/test_recipe_names.py` keeps it equal to the files.

## Names

A name is `<kernel>_v<N>`, then `_<k>` for each change from its parent: `mvt_v5_1` is `mvt_v5` built another way. A kernel's type presets count as the kernel (`mvt_types` is `mvt`).

- `v<N>` is a new structure: other units, or the same units joined another way.
- `_<k>` is one change from the recipe it extends: built by reuse, shared, another type, layout or size.
- A number is never reused or renumbered; a recipe dropped leaves a gap.

## Ids

An id is the kernel, then words in this order, each from the lists below; a word left out is the default. Recipes that build the same units share an id (a reuse twin and its hand-written recipe), and the description says how each is built.

`<kernel>_<form>[_<form of half 2>][_<sharing>][_<type>][_<size>][_<data>]`

| Part | Word | Means |
|---|---|---|
| Form (a dot, or a matvec's rows) | `dot1` | multiply and fold as two units, the products through L1 (dot 1) |
| | `dot2` | multiply → link of depth 1 → fold, one group (dot 2) |
| | `dot3` | the same with a link of depth 0, a wire (dot 3) |
| | `dot4` | a `Mac` of W partial sums wired to a tree (dot 4) |
| | `dot5` | a `Mac` wired to a serial fold (dot 5) |
| | `dot6` | a `Mac` linked at depth 1 to a serial fold (dot 6) |
| | `dotser` | multiply and a serial fold of one lane, the products through L1 |
| | `col` | the column form: one `Mac` with its lanes on the output, the input broadcast (D186) |
| | `colbank` | the column form rows outer: the `Mac`'s sums of a strip of R·W outputs in a bank of R rows (D191), the broadcast read once a row and held (D190) |
| | `outer` | the outer-product array: the `colbank` form copied over M_u rows of the output, its matrix read once for all copies (D217) |
| | `inner` | the inner-product array: a `dot3` copied over M_u × N_u outputs, each input read once for the copies that share it (D217) |
| | `tap` | a window's taps as one `dot3`'s lanes, kh and kw as one set (D220), copied over channels (D217) |
| | `row` | a window row's taps as one `dot3`'s lanes copied over the output channels, the window's rows folded in time by the tree |
| How x is added (q += A p), the sum carried or the halves combined, after the form | (none) | q = A p |
| | `add` | a separate `vadd` reading q through L1 |
| | `chain` | the `vadd` linked into the same group |
| | `seed` | the fold starts from x (D163, D187), a bias per channel read again for every pixel (D221) |
| | `strip` | the columns in strips outermost, each row's sum carried to the next strip through L1 as its own seed, the first strip's 0 (D192) |
| | `scale` | each matrix first scaled by its kernel scalar in a `simd` unit, the scaled matrix through L1 (gesummv as written) |
| | `axpby` | the two halves' sums scaled and added in one `simd` axpby, the scalars moved past the sums (`factor_out`, D198) |
| | `halo` | the image pipeline's units through L1, the row blur reading y once through a halo link (`halo_read`, D206, D211) |
| | `halo_link` | gray linked into the row blur's halo and the column blur into the threshold, only x and T through L1 |
| Half 2 | a second form word | mvt's, bicg's or atax's half 2 when it differs from half 1 |
| Sharing | (none) | each half or unit its own accelerator |
| | `shared` | both halves on one set of units (D165) |
| | `ports` | a container on ports its writer and reader share (`share_ports`) |
| | `enc` | a group's units encapsulated as one accelerator |
| | `link` | the halves in one group, half 1's result linked into half 2's held input (D197) |
| | `fork` | both halves read A (gesummv's x) through one reader, in one group of two chains (`fork_read`, D189), or a buffered branch down one chain (D196) |
| | `join` | both halves read x through one reader (`fork_read`, D189) and their sums are linked into one unit, a join of links (D215): one group, one chain into it |
| Requant (the MLP) | (none) | each requant a unit of its own, a and z through L1 |
| | `rqlink` | each requant linked behind its layer's fold in the layer's group: one lane in the MLP, the fold's lanes in the conv, a lane a copy behind an array |
| Type | (none) | int64 |
| | `i<b>` | inputs of b bits |
| | `o<b>` | the output of b bits, when it differs from the inputs |
| Size | `n<N>`, `m<M>n<N>` | a default size chosen for its tail |
| Data | `dmaT` | A transposed by a DMA copy in L1 (D184) |

The one-unit kernels take a word for their fold or scalar instead of a form: `tree`, `lane` and `serial` (rowsum, vsum), `csr` and `baked` (axpy's alpha); `undo` names `vecadd_v1_4`, a check of undo rather than a design.

## The recipes

| Recipe | Folder | id | What it builds |
|---|---|---|---|
| `atax_v1` | atax | `atax_dot2` | Each half a `dot_v2` group per row, by reuse: `lift matvec` at each half, then `matvec/matvec_v2` on both. Half 2 reads t from L1 after half 1 and A down its columns, so its banks follow the layout (`padded_rows`). |
| `atax_v1_1` | atax | `atax_dot2_shared` | `atax_v1` with one `dot_v2` group bound at both halves (`share`, D165): the halves run in turn anyway, so one engine serves both. |
| `atax_v1_2` | atax | `atax_dot2_i8_o32_dmaT` | Matvec twice at int8 in, int32 out (`types` i8): the DMA copies A into `A_T` (`data_transpose`, D182) so half 2 reads rows, then `matvec/matvec_v2` on both halves. |
| `atax_v2` | atax | `atax_dot2_col` | t a `dot_v2` group per row and y the column form, by reuse: `matvec/matvec_v2` on t and `matvec/matvec_v7` on y, t[i] read back from L1 and broadcast to the `Mac`'s lanes (D186). Both halves read A along its rows. |
| `atax_v2_1` | atax | `atax_dot2_col_i8_o32` | `atax_v2` at int8 in, int32 out (`types` i8): half 2's `Mac` multiplies A at int8 by t at int32. |
| `atax_v1_3` | atax | `atax_dot2_ports` | `atax_v1` with the halves on one accelerator whose movers they share (`share_ports` on t, D169): they run in turn, so one set of streamers serves both. |
| `atax_v1_2_1` | atax | `atax_dot2_ports_i8_o32_dmaT` | `atax_v1_2` with the halves sharing their movers (`share_ports` on t, D169). |
| `atax_v2_2` | atax | `atax_dot2_col_ports` | `atax_v2` with the halves sharing their movers (`share_ports` on t, D169). |
| `atax_v2_1_1` | atax | `atax_dot2_col_ports_i8_o32` | `atax_v2_1` with the halves sharing their movers (`share_ports` on t, D169). |
| `atax_v3` | atax | `atax_dot2_colbank_link_i8_o32` | atax in one group at int8 in, int32 out: t = A x by `matvec/matvec_v2`, y = Aᵀ t by the bank form `matvec/matvec_v8` (R rows, R · W = N), and t linked at depth 1 into the `Mac`'s broadcast input, held for its row (D197). A is read twice, t is in no memory. |
| `atax_v3_1` | atax | `atax_dot3_colbank_link_i8_o32` | `atax_v3` with t's half `matvec/matvec_v3`: each row a `dot_v3` group, the link between `mul` and `sum` a wire. |
| `atax_v4` | atax | `atax_dot2_colbank_link_fork_i8_o32` | `atax_v3` with A read once (`fork_read A`): the `Mac`'s branch goes through a ring buffer of D beats (`link A`, D196). D ≥ N/W, or the run never ends (LOWER refuses it); N/W + 2 hides the vsum's latency and the link. |
| `atax_v4_1` | atax | `atax_dot3_colbank_link_fork_i8_o32` | `atax_v4` with t's half `matvec/matvec_v3`: each row a `dot_v3` group, the link between `mul` and `sum` a wire. |
| `bicg_v1` | bicg | `bicg_dot2` | Each half a `dot_v2` group per row, by reuse: `lift matvec` at each half, then `matvec/matvec_v2` on both. Half 2 reads A down its columns, so its banks follow the layout (`padded_rows`). |
| `bicg_v1_2` | bicg | `bicg_dot2_i8_o32_dmaT` | `bicg_v1` at int8 in, int32 out (`types` i8): the DMA copies A into `A_T` (`data_transpose`, D182) so half 2 reads rows, then `matvec/matvec_v2` on both halves. |
| `bicg_v2` | bicg | `bicg_dot2_col` | q a `dot_v2` group per row and s the column form, by reuse: `matvec/matvec_v2` on q and `matvec/matvec_v7` on s, r broadcast to the `Mac`'s lanes (D186). Both halves read A along its rows. |
| `bicg_v2_1` | bicg | `bicg_dot2_col_i8_o32` | `bicg_v2` at int8 in, int32 out (`types` i8). |
| `bicg_v3` | bicg | `bicg_dot2_col_fork_i8_o32` | One pass over A at N = W: `bicg_v2_1`'s halves by reuse, then `fork_read` A, so one reader gives each beat of A to q's `dot_v2` group and s's `Mac` in one group of two chains (D189). M = 64, N = W = 32; the bank for N > W is `bicg_v4` (D191). |
| `bicg_v4` | bicg | `bicg_dot2_colbank_fork_i8_o32` | The one pass over A with a bank: q's half `matvec/matvec_v2` (a `dot_v2` group per row), s's half `matvec/matvec_v8`, so s's N sums stay in the `Mac`'s bank of R rows of W (D191) and r is read once a row and held (D190); A is read once by both (`fork_read`, D189). One strip: N = R·W (64 × 64 at W = 4, R = 16). |
| `bicg_v4_1` | bicg | `bicg_dot2strip_colbank_fork_i8_o32` | `bicg_v4` for N beyond one bank, in strips of R·W columns outermost: q's half `matvec/matvec_v9`, each row's sum carried to the next strip through L1 as the tree's own seed, 0 on the first (D192); s's half `matvec/matvec_v8`, its bank one strip deep; A still read once (`fork_read`, D189). Two strips at 64 × 64, W = 4, R = 8. |
| `bicg_v4_2` | bicg | `bicg_dot3_colbank_fork_i8_o32` | `bicg_v4` with q's half `matvec/matvec_v3`: each row a `dot_v3` group, the link between `mul` and `sum` a wire. |
| `mlp_int_v1` | dl | `mlp_int_dot2seed_shared_i8_o32` | One seeded `dot_v2` group (the fold starts from the bias, D163) and one requant `simd` unit of W lanes, each bound at every layer it serves (`share`, D165): the layers run in turn, so one engine does all three matvecs and one unit both requants. Every z and a goes through L1. The requant's lanes are W_rq, apart from the dot's W. |
| `mlp_int_v2` | dl | `mlp_int_dot2seed_rqlink_i8_o32` | A seeded `dot_v2` group per layer, the requant of layers 1 and 2 linked behind its fold in the same group at one lane (the fold gives a sum a row): only a1 and a2 go through L1. Layer l's dot takes W_l lanes (W1, W2, W3). |
| `mlp_int_col3_v1` | dl | `mlp_int_col3_dot2seed_colbank_rqlink_link_i8_o32` | `mlp_int_v2`'s layers 1 and 2, then layer 3 in the column form's bank: one `Mac` of W3 lanes and R3 rows (R3 · W3 = D3, D191) seeded with b3, w3 read along its rows, a2 linked from requant 2 into the `Mac`'s held input, read once a row (D190, D197). Only a1 goes through L1. |
| `mlp_int_v3` | dl | `mlp_int_array_shared_i8_o32` | One 1 × N_u × K_u array and one requant `simd` unit of W_rq lanes, each bound at every layer it serves (`share`, D165), as `encoder_int_v1`'s array at M 1: N_u columns of a `simd` multiply, each column's K_u products summed by an adder tree seeded with the bias (D163), x broadcast across the columns. The layers run in turn and every z and a goes through L1. The array reads N_u · K_u / 8 words of w and K_u / 8 of x a cycle, where `mlp_int_v1`'s dot of W lanes reads W / 8 of each. |
| `mlp_int_v4` | dl | `mlp_int_array_rqlink_i8_o32` | An array per layer, 1 × N_l × K_u (N1, N2, N3 columns, K_u the reduction for all three), each seeded with its bias (D163), x broadcast across the columns; the requant of layers 1 and 2 linked behind its sum in the same group, N_l copies of one lane (as `encoder_int_v2`). Only a1 and a2 go through L1. |
| `mlp_int_v5` | dl | `mlp_int_array_shared_rqlink_i8_o32` | One 1 × N_u × K_u array with its requant linked behind its sum, N_u copies of one lane with d, lo and hi by CSR (as `encoder_int_v2`), bound at all three layers (`share`, D165): layers 1 and 2 through the requant, writing a1 and a2 as int8, and layer 3 on the array alone, the requant at identity and the logits written as int32 (D232, D231). Each bias seeds its column's tree (D163), x broadcast across the columns. Only a1 and a2 go through L1. |
| `mlp_int_v5_1` | dl | `mlp_int_array_shared_rqlink_heldbias_drained_i8_o32` | mlp_int_v5 with each bias held and loaded a job ahead, B_w words a beat, and the requant's output drained, B_o words a beat, while the next job runs (`hold_seed` with `ahead`, D236; `drain_output`, D237). The bias and output streamers fall to B_w and B_o channels, and only each task's first load and last drain add cycles. |
| `conv2d_int_v1` | dl | `conv2d_int_colseed_rqlink_i32_o8` | KWS's first conv in the column form: one `Mac` of W_l lanes over the output channels, the 40 taps of a window folded in time, each tap's input broadcast to the lanes (D186), read as int32 two pixels a word at stride 2; the sum seeded from the bias per channel, read again for every pixel (D221); the requant linked behind the `Mac` at W_l lanes. W_l multiply-adds a cycle. |
| `conv2d_int_v1_1` | dl | `conv2d_int_colseed_rqlink_i32_o8_heldbias` | `conv2d_int_v1` with the bias held (`hold_seed`): its int32, the same for every pixel, read once into a register in parts of B_w words, so its streamer takes B_w crossbar inputs instead of a whole beat's. |
| `conv2d_int_v2` | dl | `conv2d_int_rowseed_rqlink_i32_o8` | KWS's first conv in the row form: a `dot3` of 4 lanes over a window row's taps (kw), copied over the CO output channels (D217), the window's KH · CI rows folded in time by the tree; the row's input read once for all copies, int32 two pixels a word; the sum seeded from the bias per channel, read again for every pixel (D221); the requant linked behind the tree, copied alike at one lane. 4 · CO multiply-adds a cycle. |
| `ds_cnn_v1` | dl | `ds_cnn_col_tap_inner_seed_shared_rqlink_i8_o32` | KWS's whole model on a unit per layer type: the conv in the `col` form (a `Mac` of C / C_d lanes, all C at C_d = 1), the four depthwise layers on one `tap` unit and the four pointwise on one inner array copied over a row's W pixels and N_u output channels (`shared`, D165), the pool a `lane_accumulate` of W_p lanes, the classifier a `dot3` of W_f lanes. Every fold but the pool's starts from its bias (D221) and has its requant linked behind it. Each group is its own accelerator, the activations going through L1 into the next depthwise's padded buffer. |
| `ds_cnn_v1_1` | dl | `ds_cnn_col_tap_inner_seed_shared_ports_rqlink_i8_o32` | `ds_cnn_v1` with its five groups on one accelerator whose movers they share (`ports`, D169): the conv's and the depthwise's units encapsulated, then the depthwise-to-pointwise, pointwise-to-pool and pool-to-classifier containers shared. A mover takes ports of other shapes as runs of words on its dimensions (D222), so the crossbar sees one set of movers, each as wide as its widest user. |
| `ds_cnn_v1_2` | dl | `ds_cnn_col_tap_inner_seed_shared_rqlink_heldbias_i8_o32` | `ds_cnn_v1` with the conv's bias held (`hold_seed`): its 64 int32, the same for every pixel, read once into a register in parts of B_w words, so its streamer takes B_w crossbar inputs instead of 32. The conv's lane tiles (C_d > 1) run outermost, so the held bias loads once a tile. |
| `ds_cnn_v1_3` | dl | `ds_cnn_col_tap_inner_seed_shared_ports_rqlink_i8_o32_heldbias` | `ds_cnn_v1_1` with the conv's bias held (`hold_seed`), as `ds_cnn_v1_2`: the shared reader it rides is no longer raised to 33 channels for it. The conv's lane tiles (C_d > 1) run outermost, so the held bias loads once a tile. |
| `ds_cnn_v1_4` | dl | `ds_cnn_col_tap_inner_seed_shared_ports_rqlink_i8_o32_heldbias_pwown` | `ds_cnn_v1_3` with the pointwise on its own movers: the conv, the depthwise, the pool and the classifier share one accelerator's movers (`share_ports` on `a9`), the pointwise keeps its own, so its ports may be of any shape. |
| `dwconv2d_int_v1` | dl | `dwconv2d_int_tapseed_rqlink_i8` | KWS's depthwise 3 × 3 in the tap form: a `dot3` of 9 lanes over the window's taps (kh, kw), its two maps one set of lanes (D220), copied over C_u channels (D217), so each firing takes one pixel's window for C_u channels, a word a tap; the sum seeded from the bias per channel, read again for every pixel (D221); the requant linked behind the tree, copied alike at one lane. 9 · C_u multiply-adds a cycle. |
| `pwconv2d_int_v1` | dl | `pwconv2d_int_innerseed_i8` | KWS's pointwise layer on GEMM1's inner array (`matmul_v4`): a `dot_v3` of K_u lanes over Cin copied over M_u pixels and N_u output channels, the pixels' last tile partly pad copies (125 on 8), the sum seeded from the bias per channel, read again for every pixel tile (D221). The requant is a `simd` unit of W_rq lanes of its own, the int32 sums through L1. M_u · N_u · K_u multiply-adds a cycle. |
| `pwconv2d_int_v2` | dl | `pwconv2d_int_innerseed_rqlink_i8` | `pwconv2d_int_v1` with the requant linked behind the sum in the array's group and copied with it (D217): M_u × N_u copies of a one-lane requant, each firing once per K / K_u firings; only x, the weights, the bias and the int8 output through L1. |
| `softmax_exp_int_v1` | dl | `softmax_exp_int_hold_link` | The integer softmax's row max, then its exp linked into its row sum, in row order: `max` (an adder tree at op max) writes m to L1; `exp` (simd at iexp, W lanes over a row) into `sum` (an adder tree, T = M / W) over a wire, one group, e never in L1. m is a broadcast held for its row's M / W firings (HOLD_BEATS, D227), so a row's beats reach the sum one after another. |
| `mm_tail_int_v1` | dl | `mm_tail_int_inner_shared_rq_i8i16` | Both products on one 8 × 8 × 8 inner array (`matmul_v4`'s steps for each, then `share`): x @ w at int8 and e @ v with e int16, so the array's A port takes int8 and int16 by task (D231); the requant of x @ w a `simd` unit of W lanes, a task through L1 (T1's shape). |
| `mm_tail_int_v2` | dl | `mm_tail_int_inner_rqlink_prefix_i8i16` | T2's shape in small: x @ w on an 8 × 8 × 8 inner array (`matmul_v4`'s steps) with its requant linked behind the sum and copied alike, 64 copies of one lane, d, lo and hi by CSR (`csr`); e @ v shared onto that group's first two units (D232), so the array's A port takes int8 and int16 by task and the requant, at identity for u's tasks, writes int8 or int32 by task (D231). |
| `encoder_int_v1` | dl | `encoder_int_inner_shared_rq_i8i16` | One transformer encoder layer through L1 (E2E3's T1): its 14 products on one 8 × 8 × 8 inner array (`matmul_v4`'s steps, then `share`), the A port taking int8 and E's int16 by task (D231); the five requants on one unit with d and lo by CSR, Q's and K's lanes over W_r rows by W_c of a head's columns (`lane_maps` 2), V's (stored transposed) along a row; the two residual adds on one `rqadd`. The softmax a task per step: the row max, the exp (rows inside the beats), the row sum, `recip` at one pipelined lane (one divide a row: one lane keeps up, more add area and leakage for nothing), qmul at W_q = min(W, 16) lanes; their movers shared on m, c and f so W 32 fits the crossbar. Run with `memory.passes.placement=reuse` (D233): 179 KiB apart at full size. |
| `encoder_int_v2` | dl | `encoder_int_inner_rqlink_prefix_i8i16` | The same layer with the requant linked behind the array (E2E3's T2): Q, K, V, the scores and W1 on the 8 × 8 × 8 inner array with a requant copied alike behind its sum, 64 copies of one lane, d, lo and hi by CSR; E V, Wo and W2 on that group's first two units with the requant at identity writing int32 (D232, D231). The row max and the exp are tasks; the row sum reads E back from L1 with `recip` linked behind it at one pipelined lane, c never in L1 (one divide a row: one lane keeps up). qmul at W_q = min(W, 16) lanes and the residual adds are tasks through L1. |
| `dot_v1` | dot | `dot1` | A `vmul` and a `vsum` as two accelerators, the products written to L1 and read back. The first of the six dot variants, the one the others are measured against. |
| `dot_v1_1` | dot | `dot1_enc` | `dot_v1` with its two units encapsulated as one accelerator: one streamer set, two tasks. |
| `dot_v1_2` | dot | `dot1_ports` | `dot_v1` with the products' container on shared ports (`share_ports`): `vmul`'s writer and `vsum`'s reader on one streamer set. |
| `dot_v2` | dot | `dot2` | `mul → link → sum` in one group: the products go through a link of depth 1, never to L1. |
| `dot_v3` | dot | `dot3` | `dot_v2` with a link of depth 0, a wire: the fold takes each product in the cycle it is made. |
| `dot_v4` | dot | `dot4` | The fold split in two (`split_reduce`): a `Mac` keeps W partial sums over time, a wire takes them to a tree that adds them at the end. |
| `dot_v5` | dot | `dot5` | `dot_v4` with a serial fold in place of the tree: the W partial sums added one a cycle. |
| `dot_v6` | dot | `dot6` | `dot_v5` with a link of depth 1 between the `Mac` and the serial fold. |
| `dot_v7` | dot | `dotser` | A `mul` of W lanes and a serial fold of one lane as two accelerators, the products through L1. |
| `axpy_v1` | elementwise | `axpy_csr_i32` | y += alpha x in one `simd` unit of W lanes, alpha a CSR scalar the program writes. |
| `axpy_v1_1` | elementwise | `axpy_baked_i32` | `axpy_v1` with alpha baked into the datapath as a constant (3). |
| `matadd_v1` | elementwise | `matadd_i32` | C = A + B on a 2-D grid: the rows in time, W lanes along a row. |
| `relu_v1` | elementwise | `relu_i32` | B = max(A, 0) in one `simd` unit of W lanes. |
| `vecadd_v1` | elementwise | `vecadd` | C = A + B in one `simd` unit of W lanes. |
| `vecadd_v1_1` | elementwise | `vecadd_i32` | `vecadd_v1` at int32. |
| `vecadd_v1_2` | elementwise | `vecadd_i8` | `vecadd_v1` at int8. |
| `vecadd_v1_3` | elementwise | `vecadd_n7` | `vecadd_v1` at N = 7, a tail the lanes do not fill. |
| `vecadd_v1_4` | elementwise | `vecadd_undo` | Takes `vecadd_v1`'s bound graph back to the import (`unbind`, `join_map`): the check of undo, not a design. |
| `vecmul_v1` | elementwise | `vecmul` | C = A * B in one `simd` unit of W lanes. |
| `vecmul_v1_1` | elementwise | `vecmul_i32` | `vecmul_v1` at int32. |
| `vecmul_v1_1_1` | elementwise | `vecmul_i32_o64` | `vecmul_v1_1` with an int64 output: int32 operands, the full product kept. |
| `gemm_v1` | gemm | `gemm_colbank_scale_add_i8_o32` | gemm as NPBench writes it, `alpha A B + beta C`, at int8 in, int32 out: alpha A and beta C each a `simd` unit through L1 (alpha A at int32), the product `matmul/matmul_v2` by reuse (`lift matmul`), reading alpha A, and the add a `simd` unit; alpha and beta from CSRs. |
| `gemm_v2` | gemm | `gemm_colbank_axpby_i8_o32` | alpha moved past the product's sum (`factor_out`, D198), so the product reads int8 A and lifts as `matmul` (`matmul/matmul_v2` by reuse); beta C fused into the add (`fuse_map`), one `simd` axpby `alpha · S + beta · C` with both scalars from CSRs. |
| `gemm_v3` | gemm | `gemm_inner_axpby_i8_o32` | `gemm_v2` with the product on the inner-product array (`matmul/matmul_v4` by reuse: a `dot_v3` copied over M_u × N_u outputs, D217), then the axpby over C. |
| `gesummv_v1` | gesummv | `gesummv_dot2_scale_add` | gesummv as NPBench writes it, `(alpha A) x + (beta B) x`: each scale a `simd` unit over the whole matrix (alpha A and beta B through L1), each half a `dot_v2` group by reuse (`lift matvec`, `matvec/matvec_v2`), the add by `elementwise/vecadd_v1`. |
| `gesummv_v1_1` | gesummv | `gesummv_dot2_scale_add_i8_o32` | `gesummv_v1` at int8 in, int32 out (`types` i8): alpha A and beta B at int32 through L1, so each dot multiplies them by x at int8 (the cast is in the op). |
| `gesummv_v1_1_1` | gesummv | `gesummv_dot2_scale_add_ports_i8_o32` | `gesummv_v1_1` with all five units in one accelerator sharing their movers (`share_ports` on each transient between two of them, D169). |
| `gesummv_v2` | gesummv | `gesummv_dot2_axpby` | Each scale moved past its sum (`factor_out` alpha and beta, D198), so the add becomes `alpha · tmp1_sum + beta · tmp3_sum`: each half a `dot_v2` group by reuse (`lift matvec`, `matvec/matvec_v2`) reading its matrix directly, then one `simd` axpby with alpha and beta from CSRs. |
| `gesummv_v2_1` | gesummv | `gesummv_dot2_axpby_i8_o32` | `gesummv_v2` at int8 in, int32 out (`types` i8): each dot multiplies A or B by x at int8 into int32 sums, the axpby at int32. |
| `gesummv_v2_1_1` | gesummv | `gesummv_dot2_axpby_shared_i8_o32` | `gesummv_v2_1` with one `dot_v2` group bound at both halves (`share`, D165): one engine reads A x, then B x. |
| `gesummv_v2_1_2` | gesummv | `gesummv_dot2_axpby_ports_i8_o32` | `gesummv_v2_1` with the two dot groups and the axpby in one accelerator sharing their movers (`share_ports` on each sum, D169). |
| `gesummv_v3` | gesummv | `gesummv_dot2_axpby_fork_i8_o32` | `gesummv_v2_1` with x read once for both halves (`fork_read x`, D189): one group of two chains, A x and B x side by side, their sums through L1 into the axpby. |
| `gesummv_v3_1` | gesummv | `gesummv_dot3_axpby_fork_i8_o32` | `gesummv_v3` with both halves `matvec/matvec_v3` (each row a `dot_v3` group, the link a wire) and the axpby at `W_add` lanes, W by default. Fewer lanes save its two int32 multipliers a lane and cost N / W_add beats after the dots. |
| `blur_rows_v1` | image | `blur_rows_halo` | The row blur alone as one `simd` unit of W lanes over rows padded to whole words, reading Y once through a halo link that gives its three taps (`halo_read`, D206, D211): `gray_blur_threshold_v1`'s second unit. |
| `gray_blur_threshold_v1` | image | `gray_blur_threshold_halo` | The image pipeline as four `simd` units through L1 (gray, row blur, column blur, threshold), each over its rows padded to whole words at W lanes. The row blur reads y once through a halo link that gives its three taps (`halo_read`, D206, D211); the column blur reads three aligned rows of x. Each stage its own lanes: W_g (gray), W_r (row blur), W_c (column blur), W_t (threshold). |
| `gray_blur_threshold_v2` | image | `gray_blur_threshold_halo_link` | I1's units in two groups: gray linked into the row blur's halo (`link y`, the halo's stream from gray, D211), and the column blur linked into the threshold (`link v`), each link D beats deep. Only x and T go through L1. Each group its own lanes: W_a (gray and the row blur), W_b (the column blur and the threshold). |
| `gesummv_v4` | gesummv | `gesummv_dot3_axpby_join_i8_o32` | `gesummv_v3_1` at `W_add` = 1 with both row sums linked into the axpby (a join, D215): one group, one chain into the axpby, no trip through L1. A link passes beats as they are, so the axpby takes one sum a row from each dot row: one lane. `D` = 1 buffers each sum, so the axpby sees one value a row; at `D` = 0 (wires) it switches on every partial sum (D216). |
| `matmul_v1` | matmul | `matmul_dot3` | A `dot_v3` on each output: the rows and columns of C as the jobs, K in strips of W lanes, the link between `mul` and `sum` a wire. |
| `matmul_v1_1` | matmul | `matmul_dot3` | `matmul_v1` by reuse: `dot/dot_v3` applied to each output, the four loops outside it its jobs. |
| `matmul_v1_2` | matmul | `matmul_dot3_i8_o32_dmaT` | `matmul_v1` at int8 in, int32 out (`types` i8): the DMA copies B into `B_T` (`data_transpose`, D182) so each dot reads a row of it, its lanes along K. |
| `matmul_v2` | matmul | `matmul_colbank_i8_o32` | The column form on each row of C: one `Mac` with its W lanes on C's columns, B read along its rows, C's row in strips of R·W kept in the `Mac`'s bank of R rows (D191), A[i, k] read once a bank row and held (D190). N a multiple of R·W. |
| `matmul_v3` | matmul | `matmul_outer_i8_o32` | The outer-product array: `matmul_v2`'s bank `Mac` copied over M_u rows of C (`split_map` on the row loop, its spatial part moved inside the firing loops, D217). Each copy takes its own A[i, k], broadcast to its W lanes and held for a bank row; B's row strip is read once for all copies; C in M_u row strips. M_u · W multiply-adds a cycle. |
| `matmul_v4` | matmul | `matmul_inner_i8_o32` | The inner-product array, GeMMX's shape: a `dot_v3` copied over M_u × N_u outputs (`split_map` on the row and column loops, their spatial parts moved inside the firing loops, D217), K in strips of K_u lanes. A's row strip is read once for the N_u copies along it, B's column strip once for the M_u copies down it; C in M_u × N_u blocks. M_u · N_u · K_u multiply-adds a cycle. |
| `matvec_acc_v1` | matvec | `matvec_acc_dot1seed_enc` | `matvec_v1` with the fold starting from q (`fuse_seed`, D163), so no separate add: `mul` and `sum` encapsulated, the products through L1. |
| `matvec_acc_v2` | matvec | `matvec_acc_dotserseed_enc` | `matvec_acc_v1` with a serial fold of one lane in place of the tree. |
| `matvec_acc_v3` | matvec | `matvec_acc_dot2seed` | A seeded `dot_v2` on each row: `mul → link → sum` in one group, the fold starting from q[i]. mvt's half 1 in `mvt_v4` and `mvt_v5`. |
| `matvec_acc_v4` | matvec | `matvec_acc_colseed` | `matvec_v7` seeded: one `Mac` whose W sums start from q's strip (D187). mvt's half 2 in `mvt_v5`. |
| `matvec_v1` | matvec | `matvec_dot1_enc` | A `dot_v1` on each row of A, `mul` and `sum` encapsulated as one accelerator, the products through L1. |
| `matvec_v1_1` | matvec | `matvec_dot1` | `dot/dot_v1` applied to the rows by `apply_recipe`: `matvec_v1` without the encapsulation, so two accelerators. |
| `matvec_v2` | matvec | `matvec_dot2` | A `dot_v2` on each row: `mul → link → sum` in one group, a row a job. |
| `matvec_v2_1` | matvec | `matvec_dot2` | `matvec_v2` by reuse: `dot/dot_v2` applied to the rows. |
| `matvec_v3` | matvec | `matvec_dot3` | A `dot_v3` on each row: the link between `mul` and `sum` a wire. |
| `matvec_v3_1` | matvec | `matvec_dot3` | `matvec_v3` by reuse: `dot/dot_v3` applied to the rows. |
| `matvec_v4` | matvec | `matvec_dot4` | A `dot_v4` on each row: a `Mac` of W partial sums wired to a tree. |
| `matvec_v4_1` | matvec | `matvec_dot4` | `matvec_v4` by reuse: `dot/dot_v4` applied to the rows. |
| `matvec_v5` | matvec | `matvec_dot5` | A `dot_v5` on each row: a `Mac` of W partial sums wired to a serial fold. |
| `matvec_v5_1` | matvec | `matvec_dot5` | `matvec_v5` by reuse: `dot/dot_v5` applied to the rows. |
| `matvec_v6` | matvec | `matvec_dot6` | A `dot_v6` on each row: the `Mac` linked to the serial fold at depth 1. |
| `matvec_v6_1` | matvec | `matvec_dot6` | `matvec_v6` by reuse: `dot/dot_v6` applied to the rows. |
| `matvec_v7` | matvec | `matvec_col` | The column form: one `Mac` with its W lanes on q's index, A read a strip of W columns at a time, p broadcast to the lanes (D186), each sum folded over time. |
| `matvec_v8` | matvec | `matvec_colbank` | The column form rows outer: q in strips of R·W outputs, a strip's sums kept in a `Mac` bank of R rows of W (D191) while A is read along its rows, p read once a row and held (D190). |
| `matvec_v9` | matvec | `matvec_dot2strip` | A `dot_v2` on each row, the columns in strips of S outermost: a row's sum over a strip is a job, carried to the next strip through L1 as the tree's seed, the first strip's seed 0 (D192). The row form that reads A in the order `matvec_v8`'s bank does. |
| `mvt_v1` | mvt | `mvt_dot1add_shared` | Each half a `dot_v1` on each row, the products through L1, and a `vadd` adding x; both halves on the same `vmul`, `vsum` and `vadd`. Half 2 reads A down its columns (`mark_transpose`). |
| `mvt_v1_1` | mvt | `mvt_dot1add_shared` | `mvt_v1` by reuse: `matvec/matvec_v1_1` applied to each half, then the `vadd`s, the halves' units shared. |
| `mvt_v1_2` | mvt | `mvt_dot2add_shared` | `mvt_v1` with each half a `dot_v2` group (`vmul → link → vsum`), one group run for both halves (`share`, D165), and one `vadd`. |
| `mvt_v1_2_1` | mvt | `mvt_dot2add_shared` | `mvt_v1_2` by reuse: `matvec/matvec_v2_1` applied to each half. |
| `mvt_v1_2_2` | mvt | `mvt_dot2add_shared_ports` | `mvt_v1_2` with the group's result on ports it shares with the `vadd` (`share_ports`). |
| `mvt_v2` | mvt | `mvt_dot2add` | Each half its own `dot_v2` group and its own `vadd`, four accelerators; the halves' widths set apart (`W_x1`, `W_x2`). |
| `mvt_v2_1` | mvt | `mvt_dot2add` | `mvt_v2` by reuse: `matvec/matvec_v2_1` applied to each half, then each half's `vadd`. |
| `mvt_v2_2` | mvt | `mvt_dot2add_ports` | `mvt_v2` with each half's result on ports its group shares with its `vadd` (`share_ports`). |
| `mvt_v3` | mvt | `mvt_dot2chain_shared` | Each half one group `vmul → link → vsum → link → vadd`, so only x goes back to L1; both halves on one group (`share`). |
| `mvt_v3_1` | mvt | `mvt_dot2chain` | `mvt_v3` without `share`: the halves are two accelerators, which run under any schedule (D179). |
| `mvt_v4` | mvt | `mvt_dot2seed_shared` | Each half a seeded `dot_v2` group, the fold starting from x (D163), so no `vadd`; both halves on one group (D165). |
| `mvt_v4_1` | mvt | `mvt_dot2seed_shared_dmaT` | `mvt_v4` whose half 2 reads `A_T`, a transposed copy of A the DMA makes in L1 (D184), instead of A down its columns. |
| `mvt_v4_1_1` | mvt | `mvt_dot2seed_shared_i8_o32_dmaT` | `mvt_v4_1` at int8 in, int32 out (`types` i8). |
| `mvt_v5` | mvt | `mvt_dot2seed_colseed_i8_o32` | Half 1 a seeded `dot_v2` group, half 2 the column form: one seeded `Mac` with y2 broadcast to its lanes (D186, D187). Both halves read A along its rows, so A is never copied. Int8 in, int32 out. |
| `mvt_v5_1` | mvt | `mvt_dot2seed_colseed_i8_o32` | `mvt_v5` by reuse: `lift matvec_acc` on each half, then `matvec/matvec_acc_v3` on half 1 and `matvec/matvec_acc_v4` on half 2. |
| `mvt_v5_2` | mvt | `mvt_dot2seed_colchain_i8_o32` | `mvt_v5` with half 2's `Mac` unseeded and its W sums linked into a `vadd` of x2. Costs a little more than `mvt_v5` for the same time. |
| `mvt_v5_3` | mvt | `mvt_dot2seed_colseed` | `mvt_v5` at int64 on kernel `mvt` (as `mvt_v4`): the same steps on mvt's names, `tmp0_*` and `tmp2_*` for `mvt_types`' `tmp1_*` and `tmp4_*`. |
| `mvt_v6` | mvt | `mvt_dot2seed_colbankseed_fork_i8_o32` | The one pass over A: half 1 `mvt_v5`'s seeded `dot_v2` group, a job a row; half 2 the column form rows outer, x2's N sums in a seeded `Mac` bank of R rows of W, each row started from x2 on a job's first R firings (D191, D194), y2 read once a row and held (D190); A read once by both (`fork_read`, D189). One strip: N = R·W. Int8 in, int32 out. |
| `mvt_v6_1` | mvt | `mvt_dot3seed_colbankseed_fork_i8_o32` | `mvt_v6` with half 1's link a wire (`D_2` = 0): each row's seeded dot a `dot_v3` group, the fold taking each product in the cycle it is made. |
| `rowsum_v1` | reduce | `rowsum_tree` | y[i] = sum over j of A[i, j]: the rows in time, a tree over W lanes of a row. |
| `rowsum_v1_1` | reduce | `rowsum_tree_m3n7` | `rowsum_v1` at 3 × 7, a row the lanes do not fill. |
| `rowsum_v2` | reduce | `rowsum_lane` | W rows at once, one a lane, each lane adding along its row over time (`lane_accumulate`). |
| `rowsum_v3` | reduce | `rowsum_serial` | One lane, a serial fold along each row. |
| `vsum_v1` | reduce | `vsum_tree` | out = sum of A with a tree, at W = 1. |
| `vsum_v1_1` | reduce | `vsum_tree` | `vsum_v1` at W = 4. |
| `vsum_v1_1_1` | reduce | `vsum_tree_i32_o64` | `vsum_v1_1` on int32 elements, the sum int64. |
| `vsum_v1_1_2` | reduce | `vsum_tree_i8_o64` | `vsum_v1_1` on int8 elements, the sum int64. |
| `vsum_v1_1_3` | reduce | `vsum_tree_n21` | `vsum_v1_1` at N = 21, a tail the lanes do not fill. |
