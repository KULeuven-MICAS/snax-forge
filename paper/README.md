# paper

The data behind the paper's figures, made again by one command. Each set is a JSON list of design points (a recipe and its `--set`s); `paper/run.py` puts every point through the design step and the ideal estimate, and with `--run` through the flow on SNAX-GVSoC with `--energy`, into one CSV per set in `paper/data/`. The figures are drawn elsewhere from those CSVs. This folder serves the submission and is kept or dropped after it.

## The sets

| Set | Points | What they vary |
|---|---|---|
| `forms.json` | 22 | each tier A kernel's forms at int8, 64 × 64, W = 8: a tree from a shared base, branches by technique (`branch`, `label`) |
| `e2e.json` | 30 | the int8 MLP (`mlp_int`) at 256-256-128-16, batch 1: its three sets M1 shared (`mlp_int_v1`), M2 per layer (`mlp_int_v2`) and M3 chained (`mlp_int_col3_v1`, layer 3's bank at W3 = min(W, 8) lanes and R3 = 16 / W3 rows, since a bank of one row does not bind); and the image pipeline (`gray_blur_threshold`) at 128 × 128: I1 per stage (`gray_blur_threshold_v1`, four units through L1; at W = 1 it is I3) and I2 chained (`gray_blur_threshold_v2`, two linked groups); each at W = 1, 2, 4, 8, 16, 32 |
| `limits.json` | 36 | at int64, 64 × 64: mvt only: `mvt_v4` contiguous and padded (one engine against the layout) and `mvt_v5_3` (`mvt_v5` at int64) sequential and pipelined, contiguous and padded (two engines at once); W = 4, 8, 16, 32 on 32 banks, and 16 and 64 banks at W = 8 with L1 kept at 128 KiB; `mvt_v5_3` at W = 32 needs 165 crossbar inputs, so its points raise `l1.max_xbar_inputs` to 256 |
| `kws.json` | 7 | keyword spotting (DS-CNN) at its own sizes, int8 with int32 sums: the conv in the column form (`conv2d_int_v1`, a `Mac` of 64 lanes) and the row form (`conv2d_int_v2`, 4 lanes × 64 copies), the depthwise's taps (`dwconv2d_int_v1`, 9 lanes × 8 copies), the pointwise's inner array at 512 and 256 (`pwconv2d_int_v2`), and the whole model as separate accelerators (`ds_cnn_v1`) and as one accelerator sharing its movers (`ds_cnn_v1_1`, D222); all under `padded_rows`, their last graph alone checked against the kernel (`"check": "last"`; the tests check every step at the recipes' defaults) |
| `gemm.json` | 16 | matmul (`matmul_*`) and gemm (`gemm_types`) at int8 in, int32 out, 64³: the row form with B copied transposed by the DMA, the column form (a bank of R = 4 rows), the outer array (8 copies of that bank), the inner array (`dot_v3` of 8 copied M_u × 8, M_u = 2, 4, 8: 128, 256 and 512 multiply-adds a cycle, `W` in the CSV) row-major and tiled (D218), at 512 also padded and interleaved (D219); gemm as written, factored, and on the inner array row-major, tiled and interleaved |

Every point takes `--set design.data=full`: inputs uniform over each dtype (D199). A set's `"check": "last"` checks only each recipe's last graph against the kernel, one reference run where every step's would take hours (`false` checks none).

## Running them

```sh
pixi run paper forms                    # the estimate only: seconds a point, no SNAX-GVSoC
pixi run paper limits --run -j 8        # also each flow with --energy, in the image
pixi run paper forms --run --only mvt_column atax_read_once   # those rows replaced in the CSV
```

Without `--run`, a row keeps its run columns from the CSV while its recipe and sets are unchanged, so the estimate can be refreshed alone. A point that fails keeps its row with the reason in `status`, and the command exits 1.

`paper/data/<set>.csv` has one row per point, in the set's order:

| Columns | From |
|---|---|
| `set`, `id`, `kernel`, `branch`, `label`, `row`, `layout`, `W`, `banks`, `schedule`, `recipe`, `sets` | the set |
| `est_cycles`, `est_accelerator_cycles`, `est_copy_cycles`, `est_bank_bound`, `xbar_inputs`, `xbar_groups` | the ideal estimate (CONTRACTS, "Estimate"); `est_bank_bound` the largest group's fewest cycles of L1 time; `xbar_inputs` the TCDM crossbar's inputs (streamer channels, cores and AXI); `xbar_groups` the streamer channels by accelerator, `name:channels` in the graph's order (a shared set's movers counted once) |
| `static_<part>_nj`, `static_nj`, `clock_ns`, `k_dyn_design`, `area_<part>_um2`, `area_um2`, `area_design_um2`, `leak_uw`, `leak_<part>_uw`, `static_leak_nj`, `static_fixed_leak_nj`, `static_idle_nj`, `static_total_nj` | the cost model's six parts (datapath, control, streamers, crossbar, memory, DMA) on the tables' prices (`static_nj` their sum) and, in area and leakage, the core and the rest of the cluster (CONTRACTS, "Cost model"); `area_um2` all of them, `area_design_um2` the datapath, control, streamers and crossbar; the leakage power (`leak_uw` the six parts', and per part with the core and the rest). At the platform's clock `clock_ns` with its factors (D201 · D224) over `est_cycles`: the six parts' leakage (`static_leak_nj`), the core's and the rest's (`static_fixed_leak_nj`), their idle floor (`static_idle_nj`), and `static_total_nj` the whole cluster, `static_nj` by `k_dyn_design` and the three others |
| `cycles`, `default_cycles`, `dynamic_<part>_nj`, `dynamic_nj`, `leak_design_nj`, `leak_core_nj`, `leak_rest_nj`, `idle_nj`, `total_nj`, `passed` | with `--run`: the quiet build's program windows (`cycles`, as the gate level counts them; the default build's program window `default_cycles` beside), the energy run's dynamic energy by part over them (`program`, not boot or the result check, on the tables' prices), the background lines (the leakage of the design, the core and the rest, and the idle floor) over `cycles` at `clock_ns` with its factors, and `total_nj` the whole cluster, `dynamic_nj` by `k_dyn_design` and the four lines (CONTRACTS, "Profile and trace") |
| `status` | `ok`, or why the point was refused or failed |

## What the estimate says

From `pixi run paper forms`, `limits` and `gemm` (checked by `tests/paper/`):

- `mvt_column` (`mvt_v5`, sequential): 1028 cycles, 43.41 nJ static, 951 435 µm² with the banks, the DMA, the core and the rest; `mvt_dma_copy`: 11 951 cycles, 754.27 nJ, of which 10 923 cycles and 319.82 nJ (the DMA's bursts) are the copy.
- `mvt_contiguous_w8` and `mvt_padded_w8`: the same 1028 cycles and 309.37 nJ, as the estimate does not see bank conflicts (D155); at W = 32, 260 cycles against a bank bound of 520.
- The MLP's three sets take the same cycles within 3 % at each W (the layers run in turn, and the weights set the time): at W = 32, M1 3154 cycles and 248 k µm² of design, M3 3081 and 270 k, M2 3144 and 298 k. M1 has the smallest design at every W. The estimate leaves out the core's 115–175 cycles a task (SNAX-GVSoC at the small size), where M3's two tasks against M1's five do differ.
- The image pipeline at 128 × 128: I2 chained takes half I1's cycles at each W (two groups against four, in turn; 1019 against 2033 at W = 32, 32 518 against 65 030 at W = 1) with less design (268.6 k against 387.1 k µm² at W = 32). The design grows little up to W = 8, where the streamers' word sets it (I1 about 121 k µm², I2 85 k), then with the lanes. Energy falls with W, from 1006 to 372 nJ for I1 and 580 to 278 nJ for I2, as the per-cycle parts shrink with the cycles. On SNAX-GVSoC each window is a near-fixed 1.2k cycles over the estimate (the DMA's R, G, B in and T out, about 1044, and the core's control), so I2's lead falls from 1.96× at W = 1 to 1.48× at W = 32. The picks, as the MLP's: I1 and I2 at W = 8 and W = 32, and I3 (I1 at W = 1).
- `mvt_pipeline_padded_w32` (`mvt_v5_3`) needs 165 crossbar inputs (5W + 5: each engine's A and its vector or seed lanes, the core and AXI), past the 128 of SNAX's crossbar (`l1.max_xbar_inputs`): its point raises the limit to 256, SNAX-GVSoC's most (D85), and the estimate prices its crossbar extrapolated. Without the raise it is refused at design.
- matmul at 64³, int8 in, int32 out (`pixi run paper gemm`): the column form 32 770 cycles and 68.8 k µm² of design, the outer array (8 copies of its bank) 4 098 and 393.7 k, the inner array 2 049, 1 025 and 513 at 128, 256 and 512 multiply-adds a cycle (198.8 k, 325.7 k, 582.5 k µm²). The inner array at 128 has half the outer array's design and takes half its cycles, at 475.6 nJ against 715.5: its tree sums 8 products before one accumulate where the bank's MACs accumulate each. Its layouts (row-major, padded, tiled, interleaved) take the same estimate, as the estimate does not see bank conflicts (D155); on SNAX-GVSoC they do not (STATUS, GEMM1).
- Keyword spotting (`pixi run paper kws`): the conv 5002 cycles in the column form and 1251 in the row form (797 k µm² of design against 440 k), the depthwise 1001, the pointwise 1025 at 512 and 2049 at 256. The whole model takes 16 509, its layers' cycles in turn (5002 + 4 · 1001 + 4 · 1600 + about 1100 for the pool and the classifier; its pointwise unit is copied over a row's 5 pixels, 320 multiply-adds a cycle), at 997.1 k µm² of design and 102 crossbar inputs. On one accelerator sharing its movers it takes the same cycles at 661.0 k µm² and 56 inputs: the streamers fall from 416 k to 219 k µm² and the crossbar from 320 k to 180 k.
