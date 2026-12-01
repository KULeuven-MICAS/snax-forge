# Dry run 8: gemm, from one dot to a 2-D array of them

Every number here is as the tools printed it when written; no test checks them (D98). The estimates are the ideal ones (no bank conflicts, no DMA) on `platforms/snax_forge.json`; nothing here has run on SNAX-GVSoC or vsim yet: LOWER, the generator and the models take copies only from GEMM1's R2c, R3 and R4.

gemm is $C = \alpha A B + \beta C$ (`kernels/polybench/gemm_types.py`, A and B at int8, alpha, beta and C at int32 under `types` i8); its product is `matmul`, $C = A B$ (`kernels/blas/matmul.py`), the block gemm lifts once alpha has moved past the sum. Everything here is at M × N × K = 16 × 24 × 32, the check size: the three sizes differ, so a swapped index fails the reference check. The question: how does a recipe go from one dot of 8 lanes to an 8 × 8 grid of them, and what does each step buy?

## 1. The forms

| Recipe | `id` | What runs | Cycles | Design (µm²) | Energy (nJ) |
|---|---|---|---:|---:|---:|
| `matmul_v1_2` | `matmul_dot3_i8_o32_dmaT` | one `dot_v3` of 8, B copied transposed by the DMA first | 3 585 | 40 153 | 184.1 |
| `matmul_v2` | `matmul_colbank_i8_o32` | the column form: one `Mac` of 8 lanes on C's columns, a bank of 3 rows | 1 538 | 66 926 | 54.8 |
| `matmul_v3` | `matmul_outer_i8_o32` | the outer array: `matmul_v2`'s `Mac` copied over 8 rows of C | 194 | 375 584 | 34.9 |
| `matmul_v4` | `matmul_inner_i8_o32` | the inner array: a `dot_v3` of 8 copied over 8 × 8 outputs | 25 | 582 202 | 20.6 |
| `gemm_v1` | `gemm_colbank_scale_add_i8_o32` | gemm as written: αA, βC and the add as `simd` units, the product `matmul_v2` | 1 698 | 263 337 | 94.0 |
| `gemm_v2` | `gemm_colbank_axpby_i8_o32` | `factor_out` alpha, the product `matmul_v2`, one axpby | 1 586 | 186 124 | 68.8 |
| `gemm_v3` | `gemm_inner_axpby_i8_o32` | `gemm_v2` with the product on `matmul_v4` | 73 | 699 705 | 30.9 |

`matmul_v1` (int64, no copy) takes 1 537 cycles; at int8 the row form's lanes run down B's columns, which a streamer cannot read narrower than a word, so `matmul_v1_2` pays 2 048 cycles of DMA copy (24 · 32 elements at 8/3 cycles each) before 1 537 of work.

## 2. The import

`pixi run import-dfg gemm_types` gives five nests, in the program's order:

```
mult_map (ni) > mult_map_1 (nk)                 tmp0[ni, nk] = alpha * A[ni, nk]
tmp2_mult_map (ni) > _1 (nj) > _2 (nk)          tmp2_prod[ni, nj, nk] = tmp0[ni, nk] * B[nk, nj]
sum_map (ni) > sum_map_1 (nj) > sum_map_2 (nk)  tmp1[ni, nj] += tmp2_prod[ni, nj, nk]
mult_map_2 (ni) > mult_map_3 (nj)               tmp2[ni, nj] = beta * C[ni, nj]
add_map (ni) > add_map_1 (nj)                   C[ni, nj] = tmp1[ni, nj] + tmp2[ni, nj]
```

DaCe's MatMul expands into dot's shape over three loops: a product into a 3-D transient, then a fold over k. `matmul`'s import is the middle two nests alone, named `c_mult_map` and `sum_map`, reading A and B and folding into C.

`factor_out alpha` (D198) moves the scale past the sum: the product reads A at int8 and the add becomes `alpha · tmp1_sum + beta · tmp2`; `fuse_map` then takes βC into it, one axpby. With α = 3, β = 2, $A = \begin{pmatrix} 1 & 2 \cr 3 & 4 \end{pmatrix}$, $B = \begin{pmatrix} 5 & 6 \cr 7 & 8 \end{pmatrix}$, $C = \begin{pmatrix} 1 & 0 \cr 0 & 1 \end{pmatrix}$:

| Container | As written | After `factor_out` |
|---|---|---|
| tmp0 = αA | (3, 6; 9, 12) | gone |
| tmp1_sum = A B | – | (19, 22; 43, 50) |
| C | (57, 66; 129, 150) + (2, 0; 0, 2) = (59, 66; 129, 152) | 3 · (19, 22; 43, 50) + 2 · (1, 0; 0, 1) = (59, 66; 129, 152) |

βC cannot become the fold's seed as written: its nest comes after the fold, which would read it first, and `fuse_seed` refuses that.

## 3. Spatial loops: lanes and copies

A tagged map is temporal (a loop in time) or spatial (hardware). D217: around a bound tasklet, the innermost spatial map is its unit's lanes; each spatial map just outside it is a level of copies of the whole unit, inside out (lanes, a set of units, a set of sets, any number of levels); every map further out must be temporal, the firing loops. The copies fire in lockstep under one control unit. So a form is which of gemm's loops run in space:

| Form | i | j | k | Multiply-adds a cycle |
|---|---|---|---|---:|
| row (`matmul_v1`) | temporal | temporal | lanes K_u | 8 |
| column (`matmul_v2`) | temporal | lanes W | temporal | 8 |
| outer (`matmul_v3`) | copies M_u | lanes W | temporal | 64 |
| inner (`matmul_v4`) | copies M_u | copies N_u | lanes K_u | 512 |

What each copy reads follows from its memlet: a port whose memlet uses a copy variable is distributed (each copy its slice), one that does not is shared (one read for all those copies). D186's broadcast is the same rule one level down: an input that does not use the lane variable is one element given to every lane.

Worked at M_u = N_u = K_u = 2 on the A and B above (one firing does the whole product):

| Copy (i_s, j_s) | A[i_s, 0:2] | B[0:2, j_s] | Sum |
|---|---|---|---:|
| (0, 0) | (1, 2) | (5, 7) | 19 |
| (0, 1) | (1, 2) | (6, 8) | 22 |
| (1, 0) | (3, 4) | (5, 7) | 43 |
| (1, 1) | (3, 4) | (6, 8) | 50 |

A's row is the same for the two copies of a row (shared over j_s, distributed over i_s), B's column the same for the two of a column. B arrives as its rows, the words (5, 6) and (7, 8); copy j takes element j of each word, so the columns are wires, not a transposed read.

## 4. Building `matmul_v4`, step by step

`pixi run sandbox recipes/matmul/matmul_v4.json` (15 steps, each equal to the input on the reference check). The Estimate after each step:

| Steps | What | Cycles (on units + unmapped) | Design (µm²) | Energy (nJ) |
|---|---|---:|---:|---:|
| 0 | the import | 0 + 24 576 | 0 | 4.1 |
| 1–3 | `split_map` i by M_u, j by N_u, k by K_u: each an outer temporal map and an inner spatial one | 0 + 24 576 | 0 | 4.1 |
| 4–6 | three `interchange_map`s: the order i_o, j_o, k_o (temporal), then i_s, j_s (copies), k_s (lanes) | 0 + 24 576 | 0 | 4.1 |
| 7 | `bind` the product: `simd`, 8 lanes, 8 × 8 copies | 24 + 12 288 | 2 037 673 | 779.7 |
| 8–13 | the same splits and interchanges on the sum's nest | 24 + 12 288 | 2 037 673 | 779.7 |
| 14 | `bind` the sum: `accumulate`, an adder tree of 8, 8 × 8 copies | 49 | 4 131 493 | 140.6 |
| 15 | `link c_prod` at depth 0: the product wired into the tree, one group | 25 | 582 202 | 20.6 |

At step 7 the product alone writes `tmp_prod` to L1, 512 int32 a firing for the 64 copies, so 256 channels of streamer (far outside the tables, extrapolated); the link at step 15 removes that container from L1 and with it most of the design. The bound graph:

```
map c_mult_map    0:M // 8   temporal   (m_1_t, 2)
  map c_mult_map_1  0:N // 8   temporal   (n_1_t, 3)
    map c_mult_map_2  0:K // 8   temporal   (k_1_t, 4)
      map c_mult_map_s    0:8   copies   (m_2_s)
        map c_mult_map_1_s  0:8   copies   (n_2_s)
          accelerated c_mult (simd)  a = A[8 m_1_t + m_2_s, 8 k_1_t : +8]
                                     b = B[8 k_1_t : +8, 8 n_1_t + n_2_s]
link c_prod (depth 0)
... the same five maps around accelerated sum (accumulate): C[8 m_1_t + m_2_s, 8 n_1_t + n_2_s]
```

`matmul_v3` is `matmul_v2`'s 16 steps (the column form: k temporal, j in strips of R · W, a bank of R rows) plus a `split_map` of i by M_u whose spatial part three `interchange_map`s move inside the firing loops: 22 steps, the cycles at 24 576 unmapped until `fuse_map` (12 288) and the bind (194).

## 5. The streamers

A port's beat spans its lanes and its distributed copies, ordered by their memory strides, the contiguous one first (`port_shape`). Bounds in elements, fastest first:

| Recipe | Port | Bounds | Channels | Slicer | Why |
|---|---|---|---:|---|---|
| `matmul_v3` | `mac.a` | (1, 8) | 8 | 8 pops a word | one element of A a copy, from 8 rows; each word holds 8 of k |
| | `mac.b` | (8,) | 1 | – | B's row strip, shared by the 8 copies |
| | `mac.out` | (8, 8) | 32 | – | 8 rows of 8 int32 |
| `matmul_v4` | `mul.a` | (8, 8) | 8 | – | 8 rows of A, 8 of k each: a word a copy |
| | `mul.b` | (8, 8) | 8 | – | 8 rows of B (k), 8 columns each (the copies): the tile's routing |
| | `sum.out` | (8, 8) | 32 | – | an 8 × 8 block of C |

Ports: 8 + 1 + 32 = 41 for the outer array, 8 + 8 + 32 = 48 for the inner, below the crossbar's 128 (D85); the step-7 graph, its products through L1, would need 272. B's reads: 1 536 words in `matmul_v2` (B read once per row of C), 192 in both arrays (once per block of 8 rows).

## 6. What the numbers say

- **Space buys time, almost linearly.** 8, 64 and 512 multiply-adds a cycle give 1 538, 194 and 25 cycles: 16 · 24 · 32 = 12 288 multiply-adds over each, plus one or two cycles of fill. The import's 24 576 unmapped cycles count the product and the sum apart, a cycle an iteration.
- **Energy falls as the array grows.** 54.8, 34.9, 20.6 nJ: fewer cycles of the idle floor and fewer reads (B once per row block, not per row). The datapath's own share: 24.5 nJ for the column form and 24.0 for the outer array, the same multiply-adds, but 11.0 for the inner array, whose tree sums 8 products before one accumulate where a `Mac` accumulates every product.
- **Area is what pays.** 67k, 376k, 582k µm²; in the inner array the streamers are a third (191k) and the datapath 231k.
- **In gemm** the array's 25 cycles sit beside the axpby's 48 (C's 384 elements through 8 lanes): `gemm_v3` takes 73 cycles, two thirds in the epilogue. A wider axpby, or the axpby linked behind the array's sums, is the next lever.

## 7. How to look at it

```
pixi run sandbox recipes/matmul/matmul_v3.json
pixi run sandbox recipes/matmul/matmul_v4.json
pixi run view-dfg out/sandbox/matmul_v3/ out/sandbox/matmul_v4/ --platform platforms/snax_forge.json
```

http://127.0.0.1:8766/ lists both recipes' steps. A dashed line is a hop of the loop tree no read passes through, labelled with the outputs written over both its loops (`→ c_prod` between m and n at step 0, `→ C` between the copy levels once bound); `↻ v` on a read marks a loop it is reused across: in time on a temporal loop (read again, or held), in space on a copy loop (one read shared by the copies: B's `↻ m_2_s` in both arrays, A's `↻ n_2_s` in `matmul_v4`). A slicer or packer on a distributed port is one a copy (`FifoSlicer · d_in 8 · ×8 copies` on `matmul_v3`'s A: 8 channels, one a row of A, each word giving 8 of k over 8 beats). A spatial map around a bound node is drawn as `copies`, and the unit's line ends with them (`mul · a * b @ int32 · K_u 8`, "per m_1_t, n_1_t, k_1_t · copies m_2_s 8 × n_2_s 8"). The same works in the editor (`pixi run edit-dfg --recipe recipes/matmul/matmul_v4.json`), with `M_u`, `N_u` and `K_u` as the recipe's params.

## 8. Not yet

- The design step's checks pass on both arrays and print their streamer shell (`mul_a` 64 lanes [8, 8], ...), but LOWER's task list and spatial strides, `accelerator.json` and the beat's routing take copies only from R2c; SNAX-GVSoC and the Chisel from R3 and R4.
- A beat narrower than a word cannot be streamed: at N_u < 8, B's row holds only N_u of a word's 8 int8. R2c adds the design check that refuses it, naming the fix.
- The tiled layout (GeMMX's, D218) is not built; row-major B at N = 64 will meet 2-way bank conflicts the ideal estimate does not show.
