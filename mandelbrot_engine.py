"""
MandelbrotEngine — vectorized escape-time Mandelbrot with smooth (renormalized) coloring.

Escape-time logic
-----------------
For each c in the complex plane we iterate z <- z^2 + c starting at z = 0.
If |z| exceeds the escape radius (2) before ``max_iter`` iterations, c is
outside the set. The raw iteration count produces visible bands because escape
happens on integer boundaries.

Smooth coloring (renormalization)
---------------------------------
When |z| > 2 at iteration n (0-based), a continuous "smooth" iteration is:

    nu = n + 1 - log(log(|z|)) / log(2)

This removes banding by blending between integer escape times. Interior points
(those that never escape) are assigned ``max_iter`` as their smooth value.

Chunked rendering
-----------------
``render_region`` evaluates one horizontal row at a time so callers can update
progress UI after each row and abort mid-render via ``cancel_check``.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np

# Default region similar to classic Mandelbrot views
DEFAULT_CENTER_RE = -0.5
DEFAULT_CENTER_IM = 0.0
DEFAULT_HALF_WIDTH_RE = 2.0  # real axis spans [center - half, center + half]


class MandelbrotEngine:
    """
    NumPy-vectorized Mandelbrot computation with per-row progress and cancellation.
    """

    ESCAPE_RADIUS = 2.0

    def view_extents(
        self,
        width: int,
        height: int,
        center_re: float,
        center_im: float,
        half_width_re: float,
    ) -> Tuple[float, float, float, float]:
        """
        Return (re_min, re_max, im_min, im_max) matching pixel aspect ratio.

        ``half_width_re`` is half the visible span on the real axis; the imaginary
        span is scaled so one pixel corresponds to equal distance in both axes.
        """
        span_re = 2.0 * half_width_re
        span_im = span_re * (height / width)
        re_min = center_re - half_width_re
        re_max = center_re + half_width_re
        im_max = center_im + 0.5 * span_im
        im_min = center_im - 0.5 * span_im
        return re_min, re_max, im_min, im_max

    def complex_grid(
        self,
        width: int,
        height: int,
        re_min: float,
        re_max: float,
        im_min: float,
        im_max: float,
    ) -> np.ndarray:
        """
        Build a height x width array of c values using broadcasting (row-major).

        Screen y increases downward, so imaginary values decrease with row index.
        """
        re = np.linspace(re_min, re_max, width, dtype=np.float64)
        im = np.linspace(im_max, im_min, height, dtype=np.float64)
        c = re[np.newaxis, :] + 1j * im[:, np.newaxis]
        return c

    def escape_smooth(
        self,
        c: np.ndarray,
        max_iter: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Vectorized escape-time with smooth iteration counts.

        Returns:
            smooth: float64 array, same shape as ``c``; exterior uses renormalized
                iteration, interior uses ``max_iter``.
            escaped: bool array indicating divergence within ``max_iter``.
        """
        z = np.zeros_like(c, dtype=np.complex128)
        active = np.ones(c.shape, dtype=bool)
        iteration = np.zeros(c.shape, dtype=np.int32)
        escaped = np.zeros(c.shape, dtype=bool)

        for i in range(max_iter):
            z[active] = z[active] * z[active] + c[active]
            newly = active & (np.abs(z) > self.ESCAPE_RADIUS)
            escaped[newly] = True
            iteration[newly] = i
            active[newly] = False
            if not np.any(active):
                break

        smooth = np.full(c.shape, float(max_iter), dtype=np.float64)
        if np.any(escaped):
            mag = np.abs(z[escaped])
            # Smooth formula needs |z| > 2 at escape; clamp so log(log(|z|)) is never NaN.
            mag_e = np.maximum(mag, self.ESCAPE_RADIUS + 1e-9)
            inner_log = np.log(mag_e)
            inner_log = np.maximum(inner_log, 1e-9)
            nu_e = (
                iteration[escaped].astype(np.float64)
                + 1.0
                - (np.log(inner_log) / np.log(2.0))
            )
            smooth[escaped] = nu_e

        return smooth, escaped

    def smooth_to_rgb(self, smooth: np.ndarray, max_iter: int) -> np.ndarray:
        """
        Map smooth iteration values to RGB uint8 using a cyclic HSV-like palette.

        Avoids extra dependencies (no matplotlib); hue cycles with sqrt scaling
        for nicer distribution at high iteration counts.

        Non-finite values are drawn as black (handled via ``valid`` mask).
        """
        s = np.asarray(smooth, dtype=np.float64)
        valid = np.isfinite(s)
        s_safe = np.where(valid, s, 0.0)
        t = np.clip(s_safe / max(float(max_iter), 1), 0.0, 1.0)
        hue = (np.sqrt(t) * 12.0 + 0.6) % 1.0
        sat = 0.85 + 0.15 * t
        val = np.where(s_safe >= max_iter - 1e-9, 0.0, 0.2 + 0.8 * t)

        h6 = hue * 6.0
        i = np.floor(h6).astype(np.int32)
        f = h6 - i
        p = val * (1.0 - sat)
        q = val * (1.0 - sat * f)
        tcol = val * (1.0 - sat * (1.0 - f))

        r = np.zeros_like(val)
        g = np.zeros_like(val)
        b = np.zeros_like(val)

        m0 = i % 6 == 0
        r[m0], g[m0], b[m0] = val[m0], tcol[m0], p[m0]
        m1 = i % 6 == 1
        r[m1], g[m1], b[m1] = q[m1], val[m1], p[m1]
        m2 = i % 6 == 2
        r[m2], g[m2], b[m2] = p[m2], val[m2], tcol[m2]
        m3 = i % 6 == 3
        r[m3], g[m3], b[m3] = p[m3], q[m3], val[m3]
        m4 = i % 6 == 4
        r[m4], g[m4], b[m4] = tcol[m4], p[m4], val[m4]
        m5 = i % 6 == 5
        r[m5], g[m5], b[m5] = val[m5], p[m5], q[m5]

        rgb = np.stack([r, g, b], axis=-1)
        rgb = np.where(valid[..., np.newaxis], rgb, 0.0)
        out = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        return out

    def render_row(
        self,
        width: int,
        re: np.ndarray,
        im_value: float,
        max_iter: int,
    ) -> np.ndarray:
        """Compute one image row (width pixels) as RGB uint8 of shape (width, 3)."""
        c_row = re + 1j * np.float64(im_value)
        c = c_row.reshape(1, width)
        smooth, _ = self.escape_smooth(c, max_iter)
        rgb = self.smooth_to_rgb(smooth, max_iter)
        return rgb.reshape(width, 3)

    def render_region(
        self,
        width: int,
        height: int,
        center_re: float,
        center_im: float,
        half_width_re: float,
        max_iter: int,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Optional[np.ndarray]:
        """
        Render full image as uint8 RGB array shape (height, width, 3).

        Processes **one row at a time** so ``progress_callback(done_rows, total_rows)``
        can run after each row (for live QProgressBar updates). If
        ``cancel_check()`` returns True before a row, returns ``None`` immediately.

        Args:
            progress_callback: Called as ``(completed_rows, height)`` after each row.
            cancel_check: If provided, called before each row; abort when True.
        """
        if width < 1 or height < 1:
            return None

        re_min, re_max, im_min, im_max = self.view_extents(
            width, height, center_re, center_im, half_width_re
        )
        out = np.zeros((height, width, 3), dtype=np.uint8)
        re = np.linspace(re_min, re_max, width, dtype=np.float64)

        if height <= 1:
            im_vals = np.array([(im_max + im_min) * 0.5], dtype=np.float64)
        else:
            im_vals = np.linspace(im_max, im_min, height, dtype=np.float64)

        for y in range(height):
            if cancel_check is not None and cancel_check():
                return None
            out[y, :, :] = self.render_row(width, re, float(im_vals[y]), max_iter)
            if progress_callback is not None:
                progress_callback(y + 1, height)

        return out
