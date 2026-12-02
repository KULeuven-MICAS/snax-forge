# Dry run 7: gesummv, the scales moved past their sums

Every number here is as the tools printed it when written; no test checks them (D98).

gesummv is $y = \alpha A x + \beta B x$: two matvecs over two matrices that share x, each scaled, then added (`kernels/polybench/gesummv.py`; `gesummv_types.py` with A, B and x at int8, alpha, beta and y at int32, presets as bicg's, open item 152). NPBench writes `alpha * A @ x`, which parses as $(\alpha A) x$: each scale multiplies a whole N × N matrix. Can the tool move the scales, and what do the halves gain from sharing x? `recipes/gesummv/` at 32 × 32 (int64) and 64 × 64 (int8) on SNAX-GVSoC and vsim.

## 1. The forms

Each `id` (D188) names the halves, then what ends the kernel: `dot2` the linked dot group per half, `scale_add` the two scales on `simd` units and an add, `axpby` one `simd` unit taking both sums, `shared` one dot group for both halves (D165), `ports` everything on shared movers (D169), `fork` x read once (D189).

| Recipe | `id` | Size, type | Accelerators | Estimate (cycles) |
|---|---|---|---:|---:|
| `gesummv_v1` | `gesummv_dot2_scale_add` | 32 × 32, int64 | 5 groups | 128 + 130 + 128 + 130 + 4 |
| `gesummv_v2` | `gesummv_dot2_axpby` | 32 × 32, int64 | 3 groups | 130 + 130 + 4 |
| `gesummv_v1_1` | `gesummv_dot2_scale_add_i8_o32` | 64 × 64, int8 | 5 groups | 512 + 514 + 512 + 514 + 8 |
| `gesummv_v1_1_1` | `..._ports_i8_o32` | 64 × 64, int8 | 1 (5 groups) | as `gesummv_v1_1` |
| `gesummv_v2_1` | `gesummv_dot2_axpby_i8_o32` | 64 × 64, int8 | 3 groups | 514 + 514 + 8; `pipeline` 522 |
| `gesummv_v2_1_1` | `..._shared_i8_o32` | 64 × 64, int8 | 2 groups | 1 028 + 8 |
| `gesummv_v2_1_2` | `..._ports_i8_o32` | 64 × 64, int8 | 1 (3 groups) | as `gesummv_v2_1` |
| `gesummv_v3` | `gesummv_dot2_axpby_fork_i8_o32` | 64 × 64, int8 | 2 groups | 514 + 8 |

int64 at 32 × 32: the literal form holds A, B, αA and βB, 130 KiB at 64 × 64 against L1's 128, and the runtime keeps its stack at L1's top (open item 171). At int8 the literal's scaled matrices are int32: 32 KiB beside A's and B's 8.

## 2. Moving the scales: `factor_out`

$\sum_j (\alpha A_{ij}) x_j = \alpha \sum_j A_{ij} x_j$, so the scale can follow the sum: N multiplies a half instead of $N^2$. `factor_out alpha` (D198), selected at the scalar, takes the nest scaling A and the product and sum after it, drops the N × N scaled container, lets the product read A and the sum write `tmp1_sum`, and puts the scale in the sum's reader. Here that reader is the add, so after both halves it reads `out = in3 * in1 + in4 * in2` (alpha, `tmp1_sum`, beta, `tmp3_sum`): one axpby, `k1 * a + k2 * b` with k1 and k2 from CSRs. Exact in integers mod $2^w$ when every type from the scale to the sum is at least the sum's width w; refused for floats (D28), a baked scalar, and a scalar scaling several nests. `unfactor_out` undoes it bit for bit.

Worked example (N = 2, α = 3, β = 2), $A = \begin{pmatrix} 1 & 2 \cr 3 & 4 \end{pmatrix}$, $B = \begin{pmatrix} 0 & 1 \cr 1 & 0 \end{pmatrix}$, x = (1, 2):

| Container | Import | After `factor_out` alpha and beta |
|---|---|---|
| tmp0 = αA | (3, 6; 9, 12) | gone |
| tmp1_sum = A x | – | (5, 11) |
| tmp3_sum = B x | – | (2, 1) |
| out | (15, 33) + (4, 2) = (19, 35) | 3 · (5, 11) + 2 · (2, 1) = (19, 35) |

At int8 the kernel's cast (`x.astype(OP_TYPE)`) keeps the product at int32, so the step is exact; with x left uncast the product is int8 and the step is refused, naming the cast.

## 3. The hardware of `gesummv_v3`

One group of two chains on one read of x (D189), the sums through L1, then the axpby:

```mermaid
flowchart LR
  LA[("L1: A")] --> M1["vmul, W lanes"]
  LX[("L1: x")] --> FK["fork: x's beat taken<br/>when both vmuls are ready"]
  FK --> M1
  FK --> M2["vmul, W lanes"]
  LB[("L1: B")] --> M2
  M1 --> L1k["link"] --> S1["vsum, T = N/W"] --> T1[("L1: tmp1_sum")]
  M2 --> L2k["link"] --> S2["vsum, T = N/W"] --> T3[("L1: tmp3_sum")]
  T1 --> AX["axpby, W lanes<br/>k1 · a + k2 · b<br/>k1, k2 from CSRs"]
  T3 --> AX
  AX --> LY[("L1: y")]
```

The two chains run in step, so the group takes one half's time: 514 cycles at W = 8 where the two passes take 1 028. A fork joins the chains at their read; their sums meet again only in L1, because a unit fed by two links in one group (the join) is not built (open item 172). The `SimdLanes` axpby is X99's: at int32 and W = 1, 3 841 µm² and 4.42 pJ a fire, two multipliers beyond the add.

## 4. Building them

Each half is two steps by reuse (D166): `lift matvec` at its product nest, `apply_recipe matvec_v2`. The literal form binds each scale nest directly (`bake_scalar csr`, `tag_map`, `split_map`, `bind simd`) and the add by `lift vecadd`, `apply_recipe vecadd_v1`; the reordered forms take `factor_out alpha`, `factor_out beta` first and bind the add as the axpby (`split_map`, `bind simd`). `gesummv_v2_1_1` adds `share` (the second dot group onto the first), `gesummv_v2_1_2` `share_ports` on `tmp1_sum` and `tmp3_sum`, `gesummv_v3` `fork_read x`:

    pixi run sandbox recipes/gesummv/gesummv_v2_1.json
    10 steps, each equal to the input graph on the reference check

In the editor `factor_out` is offered on alpha and beta, `unfactor_out` on a factored scalar. A `share_ports` accelerator draws its movers in one `shared_port_mux` box: in `gesummv_v2_1_2`, reader0 serves A, B and `tmp1_sum` in turn (`PORT_MUX_SEL`), reader1 x, x and `tmp3_sum`, writer0 `tmp1_sum`, `tmp3_sum` and y.

- **The model.** A one-stream `SimdLanes` op runs at an opType that holds its input (the literal's int8 A scaled by an int32 alpha read from a CSR), as D143 and the Chisel have it; SNAX-GVSoC's check had asked for the input's type. A run prices a shared mover's beats at the channels each user takes (lanes 0 to n − 1 for a user of n), as the estimate prices each port.
- **The RTL.** No new block: every SV byte for byte. `gesummv_v1_1` (the widened scale) and `gesummv_v2_1` (the axpby with both scalars from CSRs) join `forge-set full`.

## 5. The runs

All runs on `--set design.data=full` (every input uniform over its dtype, as the netlists' runs and `paper/forms.csv`), data 0 errors. Energy is the program window's, from the first step to the result check, in the six parts: datapath, control, streamers, crossbar, banks, and the DMA with the L2 ↔ L1 transfers; the streamers, the crossbar and the DMA pay their idle floor every cycle, the run over its window, the static estimate over its own cycles (Estimate). Area is without the 433 000 µm² of L1 banks; vsim only where given. W = 8:

| # | Form | Size, type | Estimate | Window | vsim | Verdict | Dynamic (nJ) | Static (nJ) | Without banks (µm²) |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | `gesummv_v1` | 32, int64 | 520 | 983 | – | – | 178.00 | 158.25 | 888 958 |
| 2 | `gesummv_v2` | 32, int64 | 264 | 707 | – | – | 106.41 | 94.30 | 665 198 |
| 3 | `gesummv_v1_1` | 64, int8 | 2 060 | 2 438 | – | – | 175.59 | 165.89 | 298 842 |
| 4 | `gesummv_v1_1_1` | 64, int8 | 2 060 | 2 468 | – | – | 161.00 | 163.20 | 135 299 |
| 5 | `gesummv_v2_1` | 64, int8 | 1 036 | 1 366 | 1 433 | NEAR, in the fill | 61.02 | 55.90 | 188 739 |
| 6 | `gesummv_v2_1`, `pipeline` | 64, int8 | 522 | 912 | 951 | NEAR, in the fill | 54.68 | 51.11 | 188 739 |
| 7 | `gesummv_v2_1_1` | 64, int8 | 1 036 | 1 377 | – | – | 59.50 | 54.91 | 158 153 |
| 8 | `gesummv_v2_1_2` | 64, int8 | 1 036 | 1 379 | – | – | 58.09 | 55.53 | 141 782 |
| 9 | `gesummv_v3` | 64, int8 | 522 | 918 | 960 | NEAR 0.2 % | 51.22 | 46.58 | 180 593 |

By W (int8, 64 × 64), x read once against the two engines side by side:

| W | Window, `v3` / `v2_1` `pipeline` | vsim | Dynamic nJ | Without banks (µm²) |
|---|---|---|---|---|
| 8 | 918 / 912 | 960 / 951 | 51.22 / 54.68 | 180 593 / 188 739 |
| 16 | 663 / 657 | – | 50.02 / 52.98 | 326 161 / 341 955 |
| 32 | 531 / 535 | – | 51.66 / 54.30 | 617 849 / 646 727 |

- **Counters.** The second dot (514–519) and the axpby (11) within their fill of the estimate (517, 11). The first dot runs 533–534 against 517: the program starts it, then loads B, whose copy wins banks from its readers (open item 173); `gesummv_v3`, which loads everything first, gives 518. The literal's scales run 528 against 514, their own int8 reader against their int32 writer (open item 175). On vsim every counter is within its fill but `gesummv_v3`'s dot, 514 against 518 (one beyond).
- **The window and the inputs.** The window moves with the inputs' values by code placement alone: `gesummv_v3` takes 918 cycles here and 892 on the kernel's own small inputs (vsim 960 and 919), with the same counters and the accelerator's 513 cycles from start to done in both. Alpha and beta reach their CSRs as constants: 3 and 2 fit a `csrwi`, full-range values need a `lui` and an `addi` each, and the result check grows by one instruction, so `forge_core_0` starts 4 bytes later and is 20 bytes longer. Its 32-byte instruction-cache blocks fall elsewhere, and each new block costs the core about 10 cycles: 6 more before the start, 9 after the done, 11 to the check. `gesummv_v2_1` moves the other way for the same reason (1 366 against 1 372).
- **Energy** 4.6–21.4 % above static, the literal's shared movers 1.4 % below. The gap is the floor over the cycles the estimate leaves out (the loads, the configuration, the waits): for `gesummv_v3` 4.64 nJ, of which 4.60 are the floor (9.0 pJ a cycle) over the energy run's program window, 1 033 cycles in the quiet build that waits on each start, against the estimate's 522.

## 6. How to read it

- **The rewrite.** At int64 `gesummv_v2` takes 28 % off the window (707 against 983), 40 % off the energy (106.41 against 178.00 nJ) and a quarter off the area. At int8 the literal pays more: each scale reads A at int8 and writes it back at int32 (38.3 nJ a scale's run: banks 15.0, streamers 11.0, crossbar 5.8, datapath 4.7, the DMA's floor 1.8), and each dot then reads the scaled matrix at int32, 2 560 bank reads against 1 024. `gesummv_v2_1` takes 44 % off the window (1 366 against 2 438), 65 % off the energy (61.02 against 175.59 nJ) and 37 % off the area.
- **Sharing.** One dot group for both halves (`gesummv_v2_1_1`) saves 16 % of the area and 2.5 % of the energy for 11 cycles; shared movers (`gesummv_v2_1_2`) save 25 % of the area and 4.8 % of the energy for 13 cycles, fewer movers and crossbar inputs paying a lower floor. On the literal, shared movers save 55 % of the area (135 299 against 298 842 µm²) and 8.3 % of the energy for 30 cycles, the shared set writing every port's CSRs at each section.
- **Two engines at once.** `pipeline` runs the halves side by side: 912 against 1 366 cycles and 10.4 % less energy, the streamers', crossbar's and DMA's floor paid over fewer cycles outweighing the two dots' bank conflicts.
- **x read once.** `gesummv_v3` runs in the side-by-side time (918 against 912) from one group, saving x's second read and a configuration: 6.3 % less energy than `pipeline` and 4 % less area. Over W it keeps 4.9–6.3 % less energy and 4–5 % less area, its cycles within 1 % of `pipeline`'s (663 against 657 at W = 16, 531 against 535 at W = 32). Its energy no longer falls with W (51.22, 50.02, 51.66 nJ): the datapath, control and DMA fall, the streamers' and crossbar's floor grows with the channels. Its area grows with the lanes (the axpby at int32 is 3 841 µm² a lane).

## 7. What this gives the designer

At 64 × 64, int8, best first:

| Measure | Forms |
|---|---|
| Cycles | `gesummv_v3` W = 32 (531), `gesummv_v2_1` W = 32 `pipeline` (535), `gesummv_v2_1` W = 16 `pipeline` (657), `gesummv_v3` W = 16 (663), `gesummv_v2_1` `pipeline` (912), `gesummv_v3` (918), `gesummv_v2_1` (1 366) |
| Energy | `gesummv_v3` W = 16 (50.02), W = 8 (51.22), W = 32 (51.66), `gesummv_v2_1` W = 16 `pipeline` (52.98), W = 32 `pipeline` (54.30), W = 8 `pipeline` (54.68), `gesummv_v2_1_2` (58.09), `gesummv_v2_1` (61.02) |
| Area without banks | `gesummv_v1_1_1` (135 299), `gesummv_v2_1_2` (141 782), `gesummv_v2_1_1` (158 153), `gesummv_v3` (180 593), `gesummv_v2_1` (188 739) |

**`factor_out` first, always:** it is exact and only removes work. Then **`gesummv_v3`** for energy at any W, within 1 % of `pipeline`'s cycles; for the least area, the two passes on shared movers (`gesummv_v2_1_2`) at 1.5× the window. The literal form's shared movers are smaller still, at 2.7× `gesummv_v3`'s window and 3.1× its energy.

How far this holds: vsim 4.3–4.9 % above SNAX-GVSoC's windows where run, every counter within its fill or open items 173–175; SNAX-GVSoC's program-window energy 1.02, 1.01 and 1.05 of the netlist's on `gesummv_v2_1`, its `pipeline` and `gesummv_v3` (59.6, 53.9, 48.9 nJ; snax-forge-experiments X122), the scalar forms priced at W = 1 and copied over lanes (X99). The halves' sums still meet in L1; the join (open item 172) would keep them in the group, worth 4N int32 accesses and the axpby's own pass.
