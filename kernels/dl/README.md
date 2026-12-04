# Deep-learning kernels

Neural-network layers and small models. NPBench's sources keep their `float32` (`float-staged`) until their integer form is written; the integer forms are the ones the flow runs: int8 data, int32 sums, a shift and a clamp between layers, no float. Later layers (conv and the like) come here too.

| Kernel | What | Types | Runs on the flow |
|---|---|---|---|
| `mlp_int` | three dense layers at batch 1, requantized between them | int8 in, int32 sums and out | yes |
| `mlp_int_col3` | `mlp_int` with layer 3 stored for the column form | int8 in, int32 sums and out | yes |
| `conv2d_int` | a 10 × 4 conv at stride 2 with a bias and a requant, keyword spotting's first layer | int8 values (x stored int32), int32 sums, int8 out | yes |
| `dwconv2d_int` | a depthwise 3 × 3 conv with a bias and a requant | int8 in and out, int32 sums | yes |
| `pwconv2d_int` | a pointwise (1 × 1) conv as a matmul over the pixels, with a bias and a requant | int8 in and out, int32 sums | yes |
| `ds_cnn` | keyword spotting's DS-CNN whole: the conv, four depthwise-separable pairs, an average pool and a classifier | int8 activations and weights (x stored int32), int32 sums, int32 logits | yes |
| `mlp` | NPBench's MLP, with softmax | float32 | no (staged) |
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

## conv2d_int, dwconv2d_int, pwconv2d_int

`conv2d_int.py`, `dwconv2d_int.py`, `pwconv2d_int.py` · int8 data, int32 sums · the layers of MLPerf Tiny's keyword spotting (DS-CNN), at its sizes, with random data

$$z[i, j, o] = b[o] + \sum_{t} x[S i + k_h, S j + k_w, c]   w[\ldots], \qquad \mathit{out} = \min\Big(\max\Big(\Big\lfloor \frac{z}{2^{s}} \Big\rfloor, 0\Big), 127\Big)$$

summed over the taps t: (c, k_h, k_w) for the conv with $w[k_h, k_w, c, o]$; (k_h, k_w) with c = o for the depthwise, $w[k_h, k_w, c]$; c alone for the pointwise, a matmul with the P = H W pixels as rows.

| Kernel | Input | Output | Taps a sum | Shift s |
|---|---|---|---|---|
| `conv2d_int` | 58 × 12 × 1 (49 × 10 padded), stride 2 | 25 × 5 × 64 | 40 | 10 |
| `dwconv2d_int` | 27 × 7 × 64 (25 × 5 padded) | 25 × 5 × 64 | 9 | 9 |
| `pwconv2d_int` | 125 × 64 | 125 × 64 | 64 | 10 |

Three small examples, without the bias and the requant, show what each layer mixes.

**Conv: a window slides over the image and sums every tap of every input channel.** A 4 × 4 image with one channel, a 2 × 2 kernel at stride 2 (so the windows do not overlap) and one output channel:

$$x = \begin{pmatrix} 1 & 2 & 3 & 4 \cr 5 & 6 & 7 & 8 \cr 9 & 10 & 11 & 12 \cr 13 & 14 & 15 & 16 \end{pmatrix}, \quad w = \begin{pmatrix} 1 & 0 \cr 0 & 1 \end{pmatrix} \quad \Rightarrow \quad z = \begin{pmatrix} 1 + 6 & 3 + 8 \cr 9 + 14 & 11 + 16 \end{pmatrix} = \begin{pmatrix} 7 & 11 \cr 23 & 27 \end{pmatrix}$$

Output pixel (i, j) reads the window starting at row 2i, column 2j. With several input channels the sum runs over them too, and each output channel has its own kernel: keyword spotting's first layer sums 10 × 4 taps of its one channel into each of 64 output channels.

**Depthwise: the same window, but each channel stays on its own.** A 3 × 3 window (already padded) with two channels and a 3 × 3 kernel per channel gives one output pixel with two channels:

$$x_0 = \begin{pmatrix} 1 & 2 & 3 \cr 4 & 5 & 6 \cr 7 & 8 & 9 \end{pmatrix}, \quad w_0 = \begin{pmatrix} 1 & 1 & 1 \cr 1 & 1 & 1 \cr 1 & 1 & 1 \end{pmatrix} \quad \Rightarrow \quad z_0 = 45, \qquad x_1 = \begin{pmatrix} 2 & 2 & 2 \cr 2 & 2 & 2 \cr 2 & 2 & 2 \end{pmatrix}, \quad w_1 = \begin{pmatrix} 0 & 0 & 0 \cr 0 & 3 & 0 \cr 0 & 0 & 0 \end{pmatrix} \quad \Rightarrow \quad z_1 = 6$$

Channel 0 never sees channel 1: a depthwise layer mixes neighbouring pixels within a channel, 9 taps a sum, and the channel count stays the same (64 in, 64 out).

**Pointwise: no neighbours, each pixel mixes its channels.** Two pixels with three channels each, and a 3 × 2 weight matrix giving two output channels:

$$x = \begin{pmatrix} 1 & 2 & 3 \cr 4 & 5 & 6 \end{pmatrix}, \quad w = \begin{pmatrix} 1 & 0 \cr 0 & 1 \cr 1 & 1 \end{pmatrix} \quad \Rightarrow \quad z = x w = \begin{pmatrix} 4 & 5 \cr 10 & 11 \end{pmatrix}$$

Row p of z is pixel p's new channels, from pixel p alone: a 1 × 1 conv is a matmul with the pixels as rows (125 × 64 times 64 × 64 in keyword spotting). A depthwise layer followed by a pointwise one is the depthwise-separable block: the first mixes space, the second mixes channels.

**The requant** then adds the bias and scales z back to int8: with s = 10, z = 47 600 gives ⌊47 600 / 1024⌋ = 46, and z = −3 000 gives −3, clamped to 0.

- Each kernel takes its input padded, as TF's "same" does: half the padding, rounded down, on top and at the left (the conv's 9 rows as 4 and 5, its 2 columns as 1 and 1; the depthwise's one pixel all round). The padding is data, written by `make_inputs` and data.h.
- The conv's input is stored as int32 with its values over int8's range (`ranges`): with Cin = 1 a window row is 4 pixels from column 2j, so as int8 it would start mid-word, as int32 it is two whole words.
- The shift brings $\sigma(z) / 2^s$ to about 40–50: a product of two full-range int8 has $\sigma \approx 5461$, a sum of K of them $5461 \sqrt{K}$, and the bias from $\pm 2^{15}$ adds $\sigma \approx 18900$. On the draws about half the outputs are 0 after the relu and 0.1 % clamp at 127.
- The conv and the depthwise are written as a product over the window (a `dace.map` with a tasklet) and a sum over its taps, the shape DaCe's matmul imports as, so they import as a product nest and a fold; their `ref` is the same in NumPy, one slice of x a tap. The pointwise imports as `matmul`.

## ds_cnn

MLPerf Tiny's keyword-spotting model, the three layer kernels above written into one program, then a pool and a classifier. The activations go through L1 in buffers the layers share:

| Layer | Reads | Writes | Shift |
|---|---|---|---|
| conv | x (58 × 12 × 1, int32) | the interior of `pa` (27 × 7 × 64) | 10 |
| depthwise k (k = 1 … 4) | `pa` for k = 1, 3, `pb` for k = 2, 4 | `d` (25 × 5 × 64) | 9 |
| pointwise k | `d` | the interior of the other padded buffer, `act` for k = 4 | 10 |
| pool | `act`: s[c] = the sum of its 125 pixels | a9 (64) | 7 |
| classifier | a9, wf (12 × 64), bf | out (12 logits), no requant | |

- `pa` and `pb` come in at zero and only their interiors are ever written, so their border is the depthwise's padding, as data. `d` and `act` are scratch.
- The pointwise keeps the pixels as (i, j) rather than 125 in a row: every address stays affine in the loops, so its output lands in the next padded buffer's interior (pixel (i, j) at row i + 1, column j + 1) with no copy between layers.
- The four pairs' weights are stacked on a first dimension of 4 (`wd` 4 × 3 × 3 × 64, `wp` 4 × 64 × 64, `bd` and `bp` 4 × 64).
- `ds_cnn_ref` runs the same layer by layer in NumPy with int64 sums.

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
