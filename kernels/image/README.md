# Image kernels

Image-processing pipelines on uint8 pixels: a few passes over the whole image, each pass a map over the pixels that reads the previous pass's array. Integer only.

| Kernel | What | Types | Runs on the flow |
|---|---|---|---|
| `gray_blur_threshold` | grayscale, a 1-2-1 blur along the rows then down the columns, a threshold | uint8 in and out, uint16 and int16 inside | yes |
| `blur_rows` | the 1-2-1 blur along the rows alone, `gray_blur_threshold`'s second pass (the halo link's own check) | uint8 in and out, uint16 inside | yes |

## gray_blur_threshold

`gray_blur_threshold.py` · uint8 · an RGB image of H × W pixels to a black-and-white image of its interior, (H − 2) × (W − 2)

The four passes, with $i$ the row and $j$ the column, each index from 0:

$$Y_{i,j} = \Big\lfloor \frac{77 R_{i,j} + 150 G_{i,j} + 29 B_{i,j}}{256} \Big\rfloor \qquad \text{(grayscale, } H \times W\text{)}$$

$$X_{i,j} = \Big\lfloor \frac{Y_{i,j} + 2 Y_{i,j+1} + Y_{i,j+2}}{4} \Big\rfloor \qquad \text{(blur along the rows, } H \times (W-2)\text{)}$$

$$V_{i,j} = \Big\lfloor \frac{X_{i,j} + 2 X_{i+1,j} + X_{i+2,j}}{4} \Big\rfloor \qquad \text{(blur down the columns, } (H-2) \times (W-2)\text{)}$$

$$T_{i,j} = \begin{cases} 255 & V_{i,j} \ge t \cr 0 & \text{else} \end{cases} = 255 \cdot \min\big(\max(V_{i,j} - t + 1, 0), 1\big) \qquad \text{(threshold, } (H-2) \times (W-2)\text{)}$$

- The border is skipped: each blur drops the two pixels it has no neighbour for, so T is the image's interior, and $T_{i,j}$ is pixel $(i + 1, j + 1)$. Padding the border with zeros instead would need extra code for the edge columns in the kernel and in the hardware, for pixels no one looks at.
- Sizes: 64 × 64 and 128 × 128 (`ROWS`, `COLS` in the code). Both fit L1 whole (28 KiB and 112 KiB with every pass through L1).
- R, G and B are three planes, so grayscale reads three streams of the same shape; interleaved RGB would need a stride-3 read.
- 77, 150 and 29 are BT.601's luma weights (0.299, 0.587, 0.114) times 256, rounded to add up to 256, so white stays 255. The divides are shifts (by 8, by 2).
- The blur's neighbours are shifted reads of one array: `Y[:, :-2]`, `Y[:, 1:-1]`, `Y[:, 2:]` along the rows, `X[:-2]`, `X[1:-1]`, `X[2:]` down the columns.
- Two 1-D passes are not one 3 × 3 pass with $\lfloor \cdot / 16 \rfloor$: the floor is taken twice (28 % of pixels differ by one on random data). The reference is the two passes.
- The threshold $t$ is a scalar argument (a CSR, so one program serves any $t$), default 128, drawn over 110–146 with full-range data so that T holds both values; the compare is written with `max` and `min` at int16.
- The casts are written out and the literals typed (`np.uint16(77)`, `np.int16(255)`): NumPy wraps uint8 arithmetic (the grayscale sum reaches 65,280), and DaCe widens an untyped literal's result to 64 bits.

### Example

An 8-wide image of 6 rows, a bright square on a dark background, $t = 150$. R, G, B are 60, 50, 40 outside the square and 230, 210, 170 inside it (rows 1–4, columns 3–6), so Y is $\lfloor 13280/256 \rfloor = 51$ outside and $\lfloor 54140/256 \rfloor = 211$ inside:

$$Y = \begin{pmatrix}51&51&51&51&51&51&51&51\cr 51&51&51&211&211&211&211&51\cr 51&51&51&211&211&211&211&51\cr 51&51&51&211&211&211&211&51\cr 51&51&51&211&211&211&211&51\cr 51&51&51&51&51&51&51&51\end{pmatrix}$$

The row blur softens the square's left and right edges; X has 6 columns, $X_{i,j}$ centred on pixel $(i, j + 1)$:

$$X = \begin{pmatrix}51&51&51&51&51&51\cr 51&91&171&211&211&171\cr 51&91&171&211&211&171\cr 51&91&171&211&211&171\cr 51&91&171&211&211&171\cr 51&51&51&51&51&51\end{pmatrix}, \qquad X_{1,1} = \Big\lfloor \frac{51 + 2 \cdot 51 + 211}{4} \Big\rfloor = 91$$

The column blur softens the top and bottom edges; V has 4 rows, $V_{i,j}$ centred on pixel $(i + 1, j + 1)$:

$$V = \begin{pmatrix}51&81&141&171&171&141\cr 51&91&171&211&211&171\cr 51&91&171&211&211&171\cr 51&81&141&171&171&141\end{pmatrix}, \qquad V_{0,2} = \Big\lfloor \frac{51 + 2 \cdot 171 + 171}{4} \Big\rfloor = 141$$

The threshold keeps what is at least 150; the square comes back with its corners rounded off, where both blurs pulled the value down (141 < 150):

$$T = \begin{pmatrix}0&0&0&255&255&0\cr 0&0&255&255&255&255\cr 0&0&255&255&255&255\cr 0&0&0&255&255&0\end{pmatrix}$$

### In memory

Each row of every array is W pixels long in L1, so a row of an 8-wide image is one 64-bit word and every row starts on a word. X, V and T have W − 2 columns, so their rows end in 2 pad columns. The row blur reads Y as one stream through the halo link, and the two windows a row that run into the next row land exactly on those pad columns; the last row's two run into one pad word after the image. The column blur and the threshold carry them along. The output check compares the valid columns only, so the pads are never checked. In the example (pads after the bar):

$$X = \left(\begin{array}{cccccc|cc}51&51&51&51&51&51&51&51\cr 51&91&171&211&211&171&91&51\cr 51&91&171&211&211&171&91&51\cr 51&91&171&211&211&171&91&51\cr 51&91&171&211&211&171&91&51\cr 51&51&51&51&51&51&38&12\end{array}\right), \qquad T = \left(\begin{array}{cccccc|cc}0&0&0&255&255&0&0&0\cr 0&0&255&255&255&255&0&0\cr 0&0&255&255&255&255&0&0\cr 0&0&0&255&255&0&0&0\end{array}\right)$$

$X_{1,6} = \lfloor (211 + 2 \cdot 51 + 51)/4 \rfloor = 91$ takes $Y_{1,6}$, $Y_{1,7}$ and $Y_{2,0}$, the next row's first pixel; $X_{5,7} = \lfloor (51 + 0 + 0)/4 \rfloor = 12$ runs into the pad word.
