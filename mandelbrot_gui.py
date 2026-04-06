# Requirements (see also requirements.txt):
#   PyQt6>=6.4.0
#   numpy>=1.24.0
#
# Run: python mandelbrot_gui.py

"""
PyQt6 front-end: pan, zoom, threaded rendering with row progress, preview debounce.
"""

from __future__ import annotations

import math
import sys
import threading
from typing import Optional

import numpy as np
from PyQt6.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QImage, QKeyEvent, QMouseEvent, QPixmap, QWheelEvent
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from mandelbrot_engine import (
    DEFAULT_CENTER_IM,
    DEFAULT_CENTER_RE,
    DEFAULT_HALF_WIDTH_RE,
    MandelbrotEngine,
)


class RenderJobController:
    """
    Separate epochs for preview vs full renders so a scheduled full render does not
    invalidate an in-flight preview until the full job actually starts.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._preview_epoch = 0
        self._full_epoch = 0

    def new_preview_id(self) -> int:
        with self._lock:
            self._preview_epoch += 1
            return self._preview_epoch

    def new_full_id(self) -> int:
        with self._lock:
            self._preview_epoch += 1
            self._full_epoch += 1
            return self._full_epoch

    def invalidate_all(self) -> None:
        with self._lock:
            self._preview_epoch += 1
            self._full_epoch += 1

    def preview_is_live(self, job_id: int) -> bool:
        with self._lock:
            return job_id == self._preview_epoch

    def full_is_live(self, job_id: int) -> bool:
        with self._lock:
            return job_id == self._full_epoch


def _numpy_rgb_to_qimage(rgb: np.ndarray) -> QImage:
    """Build a QImage from H×W×3 uint8 array with correct row stride alignment."""
    h, w, _ = rgb.shape
    raw = np.ascontiguousarray(rgb)
    row_bytes = w * 3
    align = (4 - (row_bytes % 4)) % 4
    if align:
        stride = row_bytes + align
        padded = np.zeros((h, stride), dtype=np.uint8)
        padded[:, :row_bytes] = raw.reshape(h, row_bytes)
        return QImage(
            padded.data,
            w,
            h,
            stride,
            QImage.Format.Format_RGB888,
        ).copy()
    return QImage(
        raw.data,
        w,
        h,
        raw.strides[0],
        QImage.Format.Format_RGB888,
    ).copy()


class RenderWorker(QObject):
    """Runs MandelbrotEngine off the GUI thread; reports per-row progress."""

    finished = pyqtSignal(object, int, bool, bool)  # arr|None, job_id, cancelled, is_preview
    progress = pyqtSignal(int, int, int, bool)  # done_rows, total_rows, job_id, is_preview
    do_render = pyqtSignal(int, int, float, float, float, int, int, bool)

    def __init__(self, job_state: RenderJobController) -> None:
        super().__init__()
        self._job_state = job_state
        self._engine = MandelbrotEngine()
        self.do_render.connect(self._run)

    @pyqtSlot(int, int, float, float, float, int, int, bool)
    def _run(
        self,
        width: int,
        height: int,
        center_re: float,
        center_im: float,
        half_width_re: float,
        max_iter: int,
        job_id: int,
        is_preview: bool,
    ) -> None:
        def cancel_check() -> bool:
            if is_preview:
                return not self._job_state.preview_is_live(job_id)
            return not self._job_state.full_is_live(job_id)

        def on_prog(done: int, total: int) -> None:
            self.progress.emit(done, total, job_id, is_preview)

        arr = self._engine.render_region(
            width,
            height,
            center_re,
            center_im,
            half_width_re,
            max_iter,
            progress_callback=on_prog,
            cancel_check=cancel_check,
        )
        if arr is None:
            self.finished.emit(None, job_id, True, is_preview)
        else:
            self.finished.emit(arr, job_id, False, is_preview)


class MandelbrotCanvas(QLabel):
    """Displays the fractal and handles pan/zoom pointer input."""

    viewChanged = pyqtSignal()
    renderRequested = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setScaledContents(True)
        self.setMinimumSize(640, 480)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet("background-color: #1a1a1e;")

        self._center_re = DEFAULT_CENTER_RE
        self._center_im = DEFAULT_CENTER_IM
        self._half_width_re = DEFAULT_HALF_WIDTH_RE
        self._dragging = False
        self._last_pos: Optional[QMouseEvent] = None
        self._hover_complex: tuple[float, float] = (self._center_re, self._center_im)

    @property
    def center_re(self) -> float:
        return self._center_re

    @property
    def center_im(self) -> float:
        return self._center_im

    @property
    def half_width_re(self) -> float:
        return self._half_width_re

    @property
    def zoom_level(self) -> float:
        """Display zoom: larger = more magnification (default view = 1)."""
        return DEFAULT_HALF_WIDTH_RE / self._half_width_re

    def reset_view(self) -> None:
        self._center_re = DEFAULT_CENTER_RE
        self._center_im = DEFAULT_CENTER_IM
        self._half_width_re = DEFAULT_HALF_WIDTH_RE
        self.viewChanged.emit()
        self.renderRequested.emit()

    def _content_size(self) -> tuple[int, int]:
        return max(1, self.width()), max(1, self.height())

    def pixel_to_complex(self, px: float, py: float) -> tuple[float, float]:
        """Map widget pixel (origin top-left) to complex plane; matches stretched pixmap fill."""
        w, h = self._content_size()
        re_min, re_max, im_min, im_max = MandelbrotEngine().view_extents(
            w, h, self._center_re, self._center_im, self._half_width_re
        )
        re = re_min + (px / w) * (re_max - re_min)
        im = im_max - (py / h) * (im_max - im_min)
        return re, im

    def wheelEvent(self, event: QWheelEvent) -> None:
        w, h = self._content_size()
        if w <= 0 or h <= 0:
            return
        pos = event.position()
        mx, my = float(pos.x()), float(pos.y())
        cre, cim = self.pixel_to_complex(mx, my)

        delta = event.angleDelta().y()
        if delta == 0:
            return
        # delta > 0: wheel up → zoom in (smaller half-width)
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        old_half = self._half_width_re
        new_half = float(np.clip(old_half / factor, 1e-16, 1e6))

        u = mx / w
        v = my / h
        self._center_re = cre + new_half * (1.0 - 2.0 * u)
        self._center_im = cim + (v - 0.5) * (2.0 * new_half) * (h / w)
        self._half_width_re = new_half

        self.viewChanged.emit()
        self.renderRequested.emit()
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_pos = event
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        w, h = self._content_size()
        self._hover_complex = self.pixel_to_complex(
            float(event.position().x()), float(event.position().y())
        )
        self.viewChanged.emit()

        if self._dragging and self._last_pos is not None:
            dx = event.position().x() - self._last_pos.position().x()
            dy = event.position().y() - self._last_pos.position().y()
            span_re = 2.0 * self._half_width_re
            span_im = span_re * (h / w)
            self._center_re -= dx * span_re / w
            self._center_im += dy * span_im / h
            self._last_pos = event
            self.renderRequested.emit()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._last_pos = None
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_complex = (self._center_re, self._center_im)
        self.viewChanged.emit()
        super().leaveEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        top = self.window()
        if isinstance(top, MandelbrotWindow):
            if event.key() == Qt.Key.Key_Up:
                top.bump_max_iter(32)
                event.accept()
                return
            if event.key() == Qt.Key.Key_Down:
                top.bump_max_iter(-32)
                event.accept()
                return
        super().keyPressEvent(event)

    def hover_complex(self) -> tuple[float, float]:
        return self._hover_complex


class MandelbrotWindow(QMainWindow):
    """Main window: sidebar stats, progress, worker thread, preview/full debounce."""

    PREVIEW_SCALE = 0.5
    FULL_DEBOUNCE_MS = 200
    PREVIEW_MAX_ITER_CAP = 384
    DYNAMIC_ITER_CAP = 2000

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Mandelbrot — PyQt6 / NumPy")
        self.resize(1100, 720)

        self._job_state = RenderJobController()
        self._preview_seq = 0
        self._last_full_qimage: Optional[QImage] = None
        self._progress_preview_id: int = 0
        self._progress_full_id: int = 0

        self._full_debounce = QTimer(self)
        self._full_debounce.setSingleShot(True)
        self._full_debounce.setInterval(self.FULL_DEBOUNCE_MS)
        self._full_debounce.timeout.connect(self._start_full_render)

        self._canvas = MandelbrotCanvas()
        self._canvas.viewChanged.connect(self._update_labels)
        self._canvas.renderRequested.connect(self._queue_render)

        self._lbl_re = QLabel()
        self._lbl_im = QLabel()
        self._lbl_zoom = QLabel()
        self._lbl_iter = QLabel()
        for lb in (self._lbl_re, self._lbl_im, self._lbl_zoom, self._lbl_iter):
            lb.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(True)
        self._progress.setFormat("Render: %p%")

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(64, 8192)
        self._slider.setSingleStep(32)
        self._slider.setPageStep(256)
        self._slider.setValue(256)
        self._slider.valueChanged.connect(self._on_slider_iter)

        self._dynamic_iter = QCheckBox("Dynamic iteration (by zoom, cap 2000)")
        self._dynamic_iter.setChecked(False)
        self._dynamic_iter.toggled.connect(self._on_dynamic_toggled)

        reset_btn = QPushButton("Reset View")
        reset_btn.clicked.connect(self._canvas.reset_view)

        stop_btn = QPushButton("Stop")
        stop_btn.clicked.connect(self._stop_render)

        save_btn = QPushButton("Save Image…")
        save_btn.clicked.connect(self._save_image)

        side = QFrame()
        side.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Raised)
        side.setFixedWidth(230)
        sv = QVBoxLayout(side)
        sv.addWidget(QLabel("<b>View</b>"))
        sv.addWidget(QLabel("Cursor Re:"))
        sv.addWidget(self._lbl_re)
        sv.addWidget(QLabel("Cursor Im:"))
        sv.addWidget(self._lbl_im)
        sv.addWidget(QLabel("Zoom level:"))
        sv.addWidget(self._lbl_zoom)
        sv.addWidget(QLabel("Iterations (effective):"))
        sv.addWidget(self._lbl_iter)
        sv.addSpacing(8)
        sv.addWidget(QLabel("<b>Depth</b>"))
        sv.addWidget(self._slider)
        sv.addWidget(self._dynamic_iter)
        sv.addWidget(QLabel("<small>Keys: ↑ / ↓ (focus canvas)</small>"))
        sv.addSpacing(8)
        sv.addWidget(reset_btn)
        sv.addWidget(stop_btn)
        sv.addWidget(save_btn)
        sv.addStretch()
        sv.addWidget(QLabel("<b>Progress</b>"))
        sv.addWidget(self._progress)

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.addWidget(self._canvas, stretch=1)
        root.addWidget(side)
        self.setCentralWidget(central)

        self._thread = QThread(self)
        self._worker = RenderWorker(self._job_state)
        self._worker.moveToThread(self._thread)
        self._worker.finished.connect(
            self._on_render_finished,
            Qt.ConnectionType.QueuedConnection,
        )
        self._worker.progress.connect(
            self._on_render_progress,
            Qt.ConnectionType.QueuedConnection,
        )
        self._thread.start()

        self._update_labels()
        try:
            self._queue_render()
        except Exception as exc:
            print(f"Initial render scheduling failed (UI still runs): {exc}")

    def effective_max_iter(self, for_preview: bool) -> int:
        base = int(self._slider.value())
        if self._dynamic_iter.isChecked():
            z = max(self._canvas.zoom_level, 1e-9)
            adj = int(base * math.sqrt(z))
            base = max(64, min(self.DYNAMIC_ITER_CAP, adj))
        if for_preview:
            return min(base, self.PREVIEW_MAX_ITER_CAP)
        return base

    def bump_max_iter(self, delta: int) -> None:
        v = self._slider.value() + delta
        v = max(self._slider.minimum(), min(self._slider.maximum(), v))
        self._slider.setValue(v)

    def _on_slider_iter(self, v: int) -> None:
        self._update_labels()
        self._queue_render()

    def _on_dynamic_toggled(self, _checked: bool) -> None:
        self._update_labels()
        self._queue_render()

    def _update_labels(self) -> None:
        re, im = self._canvas.hover_complex()
        self._lbl_re.setText(f"{re:.14g}")
        self._lbl_im.setText(f"{im:.14g}")
        self._lbl_zoom.setText(f"{self._canvas.zoom_level:.6g}×")
        eff_full = self.effective_max_iter(for_preview=False)
        eff_prev = self.effective_max_iter(for_preview=True)
        if self._dynamic_iter.isChecked():
            self._lbl_iter.setText(f"{eff_full}  (slider {self._slider.value()})")
        else:
            self._lbl_iter.setText(str(eff_full))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._queue_render()

    def closeEvent(self, event) -> None:
        self._job_state.invalidate_all()
        self._thread.quit()
        self._thread.wait(5000)
        super().closeEvent(event)

    def _queue_render(self) -> None:
        self._preview_seq += 1
        seq = self._preview_seq
        QTimer.singleShot(0, lambda s=seq: self._coalesced_preview(s))
        self._full_debounce.start()

    def _coalesced_preview(self, seq: int) -> None:
        if seq != self._preview_seq:
            return
        self._start_preview_render()

    def _start_preview_render(self) -> None:
        w, h = self._canvas.width(), self._canvas.height()
        if w < 4 or h < 4:
            return
        pw = max(2, int(w * self.PREVIEW_SCALE))
        ph = max(2, int(h * self.PREVIEW_SCALE))
        jid = self._job_state.new_preview_id()
        self._progress_preview_id = jid
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFormat("Preview: %p%")
        mi = self.effective_max_iter(for_preview=True)
        self._worker.do_render.emit(
            pw,
            ph,
            self._canvas.center_re,
            self._canvas.center_im,
            self._canvas.half_width_re,
            mi,
            jid,
            True,
        )

    def _start_full_render(self) -> None:
        w, h = self._canvas.width(), self._canvas.height()
        if w < 4 or h < 4:
            return
        jid = self._job_state.new_full_id()
        self._progress_full_id = jid
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFormat("Full: %p%")
        mi = self.effective_max_iter(for_preview=False)
        self._worker.do_render.emit(
            w,
            h,
            self._canvas.center_re,
            self._canvas.center_im,
            self._canvas.half_width_re,
            mi,
            jid,
            False,
        )

    def _stop_render(self) -> None:
        self._job_state.invalidate_all()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFormat("Stopped")

    def _save_image(self) -> None:
        if self._last_full_qimage is None or self._last_full_qimage.isNull():
            QMessageBox.information(
                self,
                "Save Image",
                "No full-resolution render available yet. Wait for the full render "
                f"({self.FULL_DEBOUNCE_MS} ms after you stop interacting), then try again.",
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save fractal as PNG",
            "",
            "PNG Images (*.png)",
        )
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        if not self._last_full_qimage.save(path, "PNG"):
            QMessageBox.warning(self, "Save Image", f"Could not save to:\n{path}")

    def _on_render_progress(
        self, done: int, total: int, job_id: int, is_preview: bool
    ) -> None:
        if is_preview:
            if job_id != self._progress_preview_id:
                return
        else:
            if job_id != self._progress_full_id:
                return
        if total <= 0:
            return
        self._progress.setRange(0, 100)
        self._progress.setValue(int(100 * done / total))

    def _on_render_finished(
        self,
        arr: object,
        job_id: int,
        cancelled: bool,
        is_preview: bool,
    ) -> None:
        if is_preview:
            if not self._job_state.preview_is_live(job_id):
                return
        else:
            if not self._job_state.full_is_live(job_id):
                return
        if cancelled or arr is None:
            return
        rgb = arr  # ndarray
        if not isinstance(rgb, np.ndarray):
            return
        qimg = _numpy_rgb_to_qimage(rgb)
        pm = QPixmap.fromImage(qimg)
        if is_preview:
            self._canvas.setPixmap(pm)
        else:
            self._canvas.setPixmap(pm)
            self._last_full_qimage = qimg.copy()
        self._progress.setValue(100)
        self._progress.setFormat("Done")


def main() -> None:
    app = QApplication(sys.argv)
    try:
        win = MandelbrotWindow()
    except Exception as exc:
        print(f"Window setup failed: {exc}")
        win = QMainWindow()
        win.setWindowTitle("Mandelbrot — error")
        win.setCentralWidget(
            QLabel(f"Could not start the main window:\n{exc}")
        )
        win.resize(480, 120)
    print("GUI Initialized successfully")
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
