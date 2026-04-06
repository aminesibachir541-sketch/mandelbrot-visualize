# Mathematical Guide: The Mandelbrot Set and This Visualizer

This note explains the iteration rule, how escape-time coloring works, why smooth (renormalized) coloring removes banding, and how vectorized numerical code evaluates many points together.

## The iteration: \(z_{n+1} = z_n^2 + c\)

Fix a complex number \(c\). Starting from \(z_0 = 0\), define

\[
z_{n+1} = z_n^2 + c,\quad n = 0,1,2,\ldots
\]

The **Mandelbrot set** is the set of all \(c\) for which the sequence \((z_n)\) remains bounded as \(n \to \infty\). Points whose orbits stay finite belong to the set; points whose orbits grow without bound lie **outside** it.

In practice we never iterate forever. We use a large cutoff \(N\) (maximum iteration count). If the orbit has not exceeded a chosen escape threshold by step \(N-1\), we treat \(c\) as **interior** (or at least not yet escaped) for rendering purposes.

## Escape-time algorithm and the threshold 2

A standard sufficient condition for divergence is based on the **escape radius** \(R = 2\):

- If at some step \(n\) we have \(|z_n| > 2\), then the orbit is guaranteed to diverge, so \(c\) is **outside** the Mandelbrot set.

**Why 2?** If \(|z| > 2\) and \(|c| \le 2\) (true for all interesting views of the set near the origin), one can show that \(|z_{n+1}| > |z_n|\) and the modulus grows without bound. Thus exceeding 2 is a clean, conservative test for escape.

The **escape-time algorithm** proceeds as follows for each pixel’s parameter \(c\):

1. Set \(z \leftarrow 0\), \(n \leftarrow 0\).
2. While \(n < N\) and \(|z| \le 2\): update \(z \leftarrow z^2 + c\) and increment \(n\).
3. If \(|z| > 2\) at termination of the loop, record the escape **iteration** (the step at which escape was detected) and classify the point as **exterior**. Otherwise classify it as **interior** (for that \(N\)).

The raw iteration count, plotted as a color index, produces **banding**: many points escape in the same integer number of steps, so visible rings appear. **Smooth coloring** addresses this by assigning a fractional “escape time” that varies continuously near the boundary.

## Smooth coloring: double logarithms and renormalization

When a point escapes at iteration index \(n\) (0-based in code) with final modulus \(|z| > 2\), a common **renormalized** or **smooth** iteration value is

\[
\nu = n + 1 - \frac{\log(\log |z|)}{\log 2}.
\]

Here \(\log\) denotes the natural logarithm. The term \(\log(\log |z|)\) is a **double logarithm** of the magnitude: the inner \(\log |z|\) measures how far outside the critical circle the orbit has grown; the outer \(\log\) compresses that scale so that small changes in \(|z|\) at escape translate into smooth changes in \(\nu\).

**Intuition.** Right at escape, \(|z|\) is only slightly above 2, so \(\log |z|\) is small but positive. Adjusting the integer count \(n\) by a fraction derived from \(\log(\log |z|)\) interpolates between successive escape bands, **removing the staircase effect** of pure integer iteration coloring.

**Implementation note.** For numerical stability, \(|z|\) must be strictly greater than 2 and \(\log |z|\) must be positive when this formula is applied; practical code clamps values slightly away from singularities so \(\log(\log |z|)\) is never undefined.

Interior points (no escape within \(N\) steps) are typically assigned a fixed value (e.g. the maximum iteration count) so they map to a distinct color region in the palette.

## Vectorization with NumPy

A naive approach evaluates the Mandelbrot iteration **per pixel** in nested Python `for` loops. That is slow because each arithmetic step is a Python object operation.

**Vectorization** means expressing the same mathematics as **array operations**: one complex array holds \(c\) for every pixel; another holds the current \(z\) values for all pixels at once. Each iteration performs

- \(z \leftarrow z^2 + c\)

using whole-array arithmetic (implemented in C/Fortran inside NumPy).

A boolean **mask** tracks which points are still “active” (not yet escaped). After each update, points with \(|z| > 2\) are marked escaped; their iteration index and final \(z\) are stored, and they are removed from the active set. The loop runs at most \(N\) times over **arrays**, not over individual Python scalars in the inner loop.

This visualizer’s engine follows that pattern: arrays of \(c\) and \(z\) with the same shape (for example one row or the full grid), vectorized complex squaring and addition, and mask-based escape detection. The result is that **thousands or millions of points** are advanced in parallel each step, which is orders of magnitude faster than per-pixel Python loops for the same mathematics.

---

Together, the escape test \(|z| > 2\), the smooth value \(\nu\) with \(\log(\log |z|)\), and NumPy vectorization are the scientific and engineering core of the images this program produces.
