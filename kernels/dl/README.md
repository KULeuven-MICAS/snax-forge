# Deep-learning kernels

Neural-network layers and small models. NPBench's sources keep their `float32` (`float-staged`) until their integer form is written; the integer forms are the ones the flow runs: int8 data, int32 sums, a shift and a clamp between layers, no float. Later layers (conv and the like) come here too.

| Kernel | What | Types | Runs on the flow |
|---|---|---|---|
| `mlp_int` | three dense layers at batch 1, requantized between them | int8 in, int32 sums and out | yes |
| `mlp_int_col3` | `mlp_int` with layer 3 stored for the column form | int8 in, int32 sums and out | yes |
| `mlp` | NPBench's MLP, with softmax | float32 | no (staged) |
| `encoder_int` | one transformer encoder layer: four heads of attention with an integer softmax, then the FFN | int8 data, int32 sums, E int16 | not yet |
| `softmax` | row-wise softmax | float32 | no (staged) |
| `conv2d_bias` | 2-D convolution plus a bias | int64 | no (staged) |
| `lenet` | LeNet-5 | float32 | no (staged) |
| `resnet` | a ResNet basic block | float32 | no (staged) |

## mlp_int

`mlp_int.py`, `mlp_int_col3.py` · int8 data, int32 sums · NPBench's `mlp` at batch 1 in integers

$$z_l = W_l a_{l-1} + b_l, \qquad a_l = \min\Big(\max\Big(\Big\lfloor \frac{z_l}{2^{s_l}} \Big\rfloor, 0\Big), 127\Big) \quad (l = 1, 2), \qquad \mathit{out} = z_3$$

with $a_0 = x$, $W_l$ of shape $(D_l, D_{l-1})$, the sums $z_l$ and biases $b_l$ int32, the activations $a_l$ int8.

Per layer, the passes are:

1. the product $W_l a_{l-1}$, a matvec: $D_{l-1} D_l$ multiply-adds into $D_l$ sums;
2. the bias added to each sum (the fold's seed once bound);
3. the requantization of layers 1 and 2: a right shift by $s_l$, then a clamp to $[0, 127]$, whose lower bound is the relu.

- Sizes: 64-64-64-32 and 256-256-128-16. Both fit L1 whole (about 11 KiB and 102 KiB with every z and a), so no tiling through L2. The large size has 16 classes, not NPBench-like 10: in the column form a row of w3 must be whole words, 8 int8 a word.
- The output is the logits $z_3$, int32. NPBench's softmax is dropped: it does not change which class is largest.
- The shift is 10 for both layers at both sizes, so one requant unit serves both. The rule $s_l = \mathrm{round}(\log_2 \sigma(z_l)) - 6$ on full-range data gives (10, 9) for the small size and (10, 10) for the large; the small size's layer 2 takes 10 too, since a shared unit needs the same shift (D165). About half the outputs are 0 after the relu, and at most 8 % clamp at 127.
- The bias is drawn from $\pm 2^{15}$, the same order as the sums, on full-range data too (the spec's `ranges`, D209); over the whole int32 range it would swamp them.
- Each weight matrix is stored in the layout its form reads along rows: $(D_{\text{out}}, D_{\text{in}})$ with `w @ a` (a dot per output, the row form) or $(D_{\text{in}}, D_{\text{out}})$ with `w.T @ a` (one input broadcast to the output lanes, the column form), chosen per layer (D208): `mlp_int` stores all three in the row form's layout, `mlp_int_col3` layer 3 in the column form's, for the chained set. Both take the same inputs, w3 transposed, and give the same logits. A vector first (`a @ w`) does not import.
- The casts are written out (`a.astype(np.int32)`) and the literals typed (`np.int32(1024)`): NumPy wraps int8 arithmetic, and DaCe widens an untyped literal's result to 64 bits.

Example, one layer with $D_{l-1} = 4$, $D_l = 3$ and $s = 2$ ($\lfloor z/4 \rfloor$), $W_l$ in the row form's layout:

$$a_{l-1} = \begin{pmatrix}3 \cr -2 \cr 5 \cr 1\end{pmatrix}, \quad W_l = \begin{pmatrix}20 & 5 & 10 & -4 \cr -7 & 30 & -12 & 9 \cr 40 & -60 & 50 & 30\end{pmatrix}, \quad b_l = \begin{pmatrix}10 \cr -20 \cr 5\end{pmatrix}$$

$$z_l = \begin{pmatrix}60 - 10 + 50 - 4 + 10 \cr -21 - 60 - 60 + 9 - 20 \cr 120 + 120 + 250 + 30 + 5\end{pmatrix} = \begin{pmatrix}106 \cr -152 \cr 525\end{pmatrix}, \quad \Big\lfloor \frac{z_l}{4} \Big\rfloor = \begin{pmatrix}26 \cr -38 \cr 131\end{pmatrix}, \quad a_l = \begin{pmatrix}26 \cr 0 \cr 127\end{pmatrix}$$

The second output is cut to 0 by the relu, the third clamped to 127.

## encoder_int

`encoder_int.py` · int8 data, int32 sums, E int16 · one transformer encoder layer, I-BERT's integer softmax

$\mathrm{rq}_s(z) = \mathrm{clamp}(\lfloor z / 2^s \rfloor, -128, 127)$ is the MLP's shift and clamp. With X of shape (L, D), every W stored (D_in, D_out) and read as X W:

$$Q, K, V = \mathrm{rq}_{10}(X W_{q,k,v}), \qquad A = \mathrm{clamp}(\lfloor O W_o / 2^8 \rfloor + X), \qquad G = \mathrm{clamp}(\lfloor A W_1 / 2^{10} \rfloor, 0, 127), \qquad Y = \mathrm{clamp}(\lfloor G W_2 / 2^{10} \rfloor + A)$$

Per head h of H = 4 (its d_h = D / 4 columns of Q, K and V), the scores shifted into int8 and I-BERT's exp at scale 1/16:

$$\hat S = \mathrm{rq}_8(Q_h K_h^{\mathsf T}), \qquad m_i = \max_j \hat S_{ij}, \qquad z = \lfloor (m_i - \hat S_{ij}) / 11 \rfloor, \qquad p = \hat S_{ij} - m_i + 11 z$$

$$E_{ij} = \big((p + 21)(p + 21) + 245\big) \gg z, \qquad c_i = \sum_j E_{ij}, \qquad f_i = \lfloor 2^{23} / c_i \rfloor, \qquad O_{ic} = \mathrm{clamp}\big(\lfloor (E V_h)_{ic} f_i / 2^{23} \rfloor\big)$$

- **The exp.** At scale S = 1/16 a score $\hat S$ stands for $\hat S / 16$; I-BERT writes $\tilde x = -z \ln 2 + p$ with $p \in (-\ln 2, 0]$ and $e^{\tilde x} = 2^{-z} e^p$, $e^p \approx 0.3585 (p + 1.353)^2 + 0.344$. In integers $q_{\ln 2} = \lfloor 16 \ln 2 \rfloor = 11$, $q_b = \lfloor 16 \cdot 1.353 \rfloor = 21$, $q_c = \lfloor 0.344 \cdot 256 / 0.3585 \rfloor = 245$ (`claude/hw-tier-c.md` in the project). E is at most $21^2 + 245 = 686$ (at the row's max), so int16.
- **The divide after the product with V.** $\sum_j E_{ij} V_{jc} / c_i$ is a weighted average of V, so $|U| \le 128 c$ and $|U f| \le 2^{30}$: int32 holds it. One divide per row, $f_i$, and one multiply per output; c is at least 686, so f < 2^14.
- **The shifts.** The scores' shift 8 was chosen over 6 to 10 on uniform data: at 7 or less scores clamp (25 % at 6, 3 % at 7), at 10 the softmax is nearly flat (a mean top probability of 0.07 against 1/32); at 8 about 0.01 % clamp and the mean top probability is 0.32. Wo's shift is 8 since O, an average, spreads less than the sums of the other products, which take 10 as the MLP's.
- **Against float.** O is within 3.4 LSB of the float softmax at the same scale, the polynomial's and the floors' error, not the hardware's.
- **The form.** Q, K and V are written head-major by one map each (K as Kᵀ, h, c, i), the scores and E V as 3-D products batched over the heads, the exp as one map, the normalization's map writing O back as (L, D). H is a constant, so a head's width is `D // 4`; the NumPy reference (`encoder_int_ref`) takes it from x. No mask, no LayerNorm, no biases; relu for GELU.
- Sizes: L 32, D 64, F 256 (1.70 M multiply-adds: the FFN 61 %, the projections 31 %, the attention's two products 8 %; about 70 KiB of L1) and L 8, D 32, F 64 for checks on the RTL.

Example, one row of $\hat S = (16, 32, 48)$ and one column of $V_h$, $(10, -20, 30)$:

| Step | Key 0 | Key 1 | Key 2 |
|---|---|---|---|
| $m - \hat S$ | 32 | 16 | 0 |
| $z = \lfloor (m - \hat S) / 11 \rfloor$ | 2 | 1 | 0 |
| $p = \hat S - m + 11 z$ | −10 | −5 | 0 |
| $(p + 21)^2 + 245$ | 366 | 501 | 686 |
| $E = \ldots \gg z$ | 91 | 250 | 686 |

$c = 1027$, $f = \lfloor 2^{23} / 1027 \rfloor = 8168$, $U = 91 \cdot 10 - 250 \cdot 20 + 686 \cdot 30 = 16490$, $O = \lfloor 16490 \cdot 8168 / 2^{23} \rfloor = 16$; the float softmax of (1, 2, 3) gives (0.090, 0.245, 0.665) and 15.96.

## softmax

`softmax.py` · tier C · float32

$$m_r = \max_j x_{rj}, \quad e_{rj} = \exp(x_{rj} - m_r), \quad
\mathit{out}_{rj} = e_{rj} \Big/ \sum_k e_{rk}$$

- Three phases per row (max, exp and sum, divide), each a reduction that gates the next; a row of SM elements fits in the unit.
- Integer form in tier C: an integer max, exp by polynomial or table, an integer divide (I-BERT).
- Its 4-D strides (`H*SM**2`) are outside the expression grammar (`**`).

## mlp

`mlp.py` · tier E · float32

$$x_1 = \mathrm{relu}(x W_1 + b_1), \quad x_2 = \mathrm{relu}(x_1 W_2 + b_2), \quad
\mathit{out} = \mathrm{softmax}(x_2 W_3 + b_3)$$

- Three GeMM, bias and activation layers, each a barrier; requantization between them in tier E.
- Each weight matrix is reused over the N batch rows.
- Nested DaCe programs (`relu`, `softmax`) that DaCe inlines.

## conv2d_bias

`conv2d_bias.py` · tier E · int64

$$\mathit{out}_{n,i,j,c} = b_c + \sum_{p,q,k} x_{n,\,i+p,\,j+q,\,k}\; w_{p,q,k,c}$$

- Each input element is used up to K² times: im2col (conv as GeMM, E6) or a line buffer.
- One reduction over three axes (p, q, k); the output channel `c` is the natural lane axis.
- The `i`, `j` loops are Python loops, so control flow (7 states), not maps.

## lenet

`lenet.py` · tier E · float32

$$\mathit{out} = \mathrm{fc}_3 \circ \mathrm{relu} \circ \mathrm{fc}_2 \circ \mathrm{relu} \circ \mathrm{fc}_1
\circ \mathrm{pool} \circ \mathrm{relu} \circ \mathrm{conv}_2 \circ \mathrm{pool} \circ \mathrm{relu} \circ \mathrm{conv}_1 (x)$$

- Eight layers, each a barrier; the conv layers carry a bias.
- 2 × 2 maxpool: a max over a window with stride 2, a non-unit stride in the streamer.
- At 16 × 16 the weights are about 60 KiB of the 70 KiB, `fc2w` alone 40 KiB.

## resnet

`resnet.py` · tier E · float32

$$\mathit{out} = \mathrm{relu}\big(\mathrm{bn}(\mathrm{conv}_{1\times1}(\mathrm{relu}(\mathrm{bn}(\mathrm{conv}_{3\times3}(
\mathrm{relu}(\mathrm{bn}(\mathrm{pad}(\mathrm{conv}_{1\times1}(x))))))))) + x\big), \quad
\mathrm{bn}(y) = \frac{y - \mu}{\sqrt{\sigma + \epsilon}}$$

- Batchnorm is multi-phase: the mean over the batch, then σ, then the normalisation, with a square root and a divide (multi-cycle units).
- The skip connection keeps `x` in L1 to the end, or reads it again.
- The 1 × 1 convs are GeMMs; the 3 × 3 runs on a zero-padded copy.
