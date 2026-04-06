# Mandelbrot Visualizer

An interactive Mandelbrot set explorer built with Python, NumPy (vectorized escape-time rendering with smooth coloring), and PyQt6 (pan, zoom, threaded rendering, and export).

**Requirements:** PyQt6 and NumPy (see `requirements.txt`).

**Run:** `python mandelbrot_gui.py`

## Documentation

Educational and technical notes for readers who want more depth than the source comments alone:

- [MATH_GUIDE.md](MATH_GUIDE.md) — The iteration \(z_{n+1} = z_n^2 + c\), escape-time classification with escape radius 2, smooth coloring via double-logarithm renormalization, and NumPy vectorization.
- [HISTORY.md](HISTORY.md) — From early work by Julia and Fatou through Mandelbrot’s 1980 exploration at IBM, early low-resolution plots, and the idea of complexity arising from simple rules.
- [APPLICATIONS.md](APPLICATIONS.md) — Fractal geometry in computer graphics, telecommunications, medicine, and finance.
