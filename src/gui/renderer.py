"""Canvas rendering helpers for 3D optical bench, 2D screen, PDE wave field, and chart."""

import math
import tkinter as tk
from typing import List

from src.maths_framework.vector3d import Vector3D
from src.services.scene_projector import SceneProjector3D, wavelength_to_hex
from src.services.simulator import DoubleSlitSimulator


class CanvasRenderer:
    """Stateless renderer drawing simulation views onto Tkinter canvases."""

    FG_MUTED = "#94a3b8"
    ACCENT = "#38bdf8"

    @classmethod
    def draw_3d_bench(
        cls,
        canvas: tk.Canvas,
        simulator: DoubleSlitSimulator,
        yaw_deg: float,
        pitch_deg: float,
    ) -> None:
        """Render the rotatable 3D optical bench using custom Matrix4x4 projection."""
        canvas.delete("all")
        w = max(200, canvas.winfo_width())
        h = max(200, canvas.winfo_height())

        projector = SceneProjector3D(
            viewport_width=w,
            viewport_height=h,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            camera_distance=5.4,
            fov_deg=48.0,
        )
        cfg = simulator.config
        beam_color = wavelength_to_hex(cfg.wavelength_nm)

        for gx in (-2.0, -1.0, 0.0, 1.0, 2.0):
            p1, p2 = projector.project_polyline([Vector3D(gx, -0.95, -1.3), Vector3D(gx, -0.95, 1.3)])
            canvas.create_line(p1.x, p1.y, p2.x, p2.y, fill="#1e293b")
        for gz in (-1.2, -0.6, 0.0, 0.6, 1.2):
            p1, p2 = projector.project_polyline([Vector3D(-2.2, -0.95, gz), Vector3D(2.0, -0.95, gz)])
            canvas.create_line(p1.x, p1.y, p2.x, p2.y, fill="#1e293b")

        gun_box = projector.project_polyline([
            Vector3D(-2.2, -0.18, -0.18), Vector3D(-1.55, -0.18, -0.18),
            Vector3D(-1.55, 0.18, -0.18), Vector3D(-2.2, 0.18, -0.18),
        ])
        canvas.create_polygon([v for pt in gun_box for v in (pt.x, pt.y)], fill="#334155", outline="#94a3b8", width=2)
        g_tip = projector.project(Vector3D(-1.55, 0.0, 0.0))
        b_mid = projector.project(Vector3D(-0.25, 0.0, 0.0))
        canvas.create_line(g_tip.x, g_tip.y, b_mid.x, b_mid.y, fill=beam_color, width=3, dash=(6, 4))

        bar = projector.project_polyline([
            Vector3D(-0.25, -0.85, -1.15), Vector3D(-0.25, 0.85, -1.15),
            Vector3D(-0.25, 0.85, 1.15), Vector3D(-0.25, -0.85, 1.15),
        ])
        canvas.create_polygon([v for pt in bar for v in (pt.x, pt.y)], fill="#1e293b", outline="#64748b", width=2)

        slit_z = min(0.65, 0.14 + cfg.slit_separation_mm * 0.35)
        slit_hw = max(0.03, min(0.11, cfg.slit_width_mm * 0.35))
        slits: List[float] = []
        if cfg.slit_mode in ("both", "left"):
            slits.append(-slit_z)
        if cfg.slit_mode in ("both", "right"):
            slits.append(slit_z)

        for sz in slits:
            quad = projector.project_polyline([
                Vector3D(-0.24, -0.52, sz - slit_hw), Vector3D(-0.24, 0.52, sz - slit_hw),
                Vector3D(-0.24, 0.52, sz + slit_hw), Vector3D(-0.24, -0.52, sz + slit_hw),
            ])
            canvas.create_polygon([v for pt in quad for v in (pt.x, pt.y)], fill=beam_color, outline="#ffffff")
            s_pt = projector.project(Vector3D(-0.24, 0.0, sz))
            for tz in (-0.95, -0.45, 0.0, 0.45, 0.95):
                e_pt = projector.project(Vector3D(1.75, 0.0, tz))
                canvas.create_line(s_pt.x, s_pt.y, e_pt.x, e_pt.y, fill="#1e3a5f", dash=(3, 5))

        if cfg.detector_on:
            dp = projector.project(Vector3D(-0.1, 0.72, -slit_z))
            canvas.create_oval(dp.x - 8, dp.y - 8, dp.x + 8, dp.y + 8, fill="#ef4444", outline="#fecaca", width=2)
            canvas.create_text(dp.x, dp.y - 16, text="DETECTOR ON", fill="#fca5a5", font=("Helvetica", 8, "bold"))

        scr = projector.project_polyline([
            Vector3D(1.75, -0.85, -1.25), Vector3D(1.75, 0.85, -1.25),
            Vector3D(1.75, 0.85, 1.25), Vector3D(1.75, -0.85, 1.25),
        ])
        canvas.create_polygon([v for pt in scr for v in (pt.x, pt.y)], fill="#0b1120", outline=cls.ACCENT, width=2)

        half_w = cfg.screen_half_width_mm
        for hit in simulator.hits[-1600:]:
            pt = projector.project(Vector3D(1.74, hit.z_norm * 0.76, (hit.y_mm / half_w) * 1.18))
            canvas.create_rectangle(pt.x - 1.5, pt.y - 1.5, pt.x + 1.5, pt.y + 1.5, fill=beam_color, outline="")

        for pos, text, col in (
            (Vector3D(-1.85, 0.42, 0.0), "Particle Source", cls.FG_MUTED),
            (Vector3D(-0.25, 1.05, 0.0), "Double-Slit Barrier", cls.FG_MUTED),
            (Vector3D(1.75, 1.05, 0.0), "Detection Screen", cls.ACCENT),
        ):
            p = projector.project(pos)
            canvas.create_text(p.x, p.y, text=text, fill=col, font=("Helvetica", 9, "bold"))
        canvas.create_text(
            12, 14, anchor="nw",
            text="3D Interactive View (Drag mouse or use Yaw/Pitch sliders to orbit)",
            fill=cls.FG_MUTED, font=("Helvetica", 9),
        )

    @classmethod
    def draw_2d_screen(cls, canvas: tk.Canvas, simulator: DoubleSlitSimulator) -> None:
        """Render the 2D theoretical intensity strip and individual screen impacts."""
        canvas.delete("all")
        w, h = max(200, canvas.winfo_width()), max(200, canvas.winfo_height())
        pad_x, pad_y, band_h = 40, 42, 56
        plot_w = w - 2 * pad_x
        scatter_top = pad_y + band_h + 26
        scatter_h = max(80, h - scatter_top - 30)

        cfg = simulator.config
        beam_color = wavelength_to_hex(cfg.wavelength_nm)
        rb, gb, bb = int(beam_color[1:3], 16), int(beam_color[3:5], 16), int(beam_color[5:7], 16)

        canvas.create_text(
            pad_x, 16, anchor="nw",
            text="2D Front View — Theoretical Fringe Band (top) & Individual Particle Hits (bottom)",
            fill=cls.FG_MUTED, font=("Helvetica", 9),
        )
        probs = simulator.probabilities
        max_p = max(probs) if probs else 1.0
        bin_w = plot_w / max(1, len(probs))
        for idx, p in enumerate(probs):
            inten = math.sqrt(p / max_p) if max_p > 0 else 0.0
            col = f"#{int(rb * inten):02x}{int(gb * inten):02x}{int(bb * inten):02x}"
            x0 = pad_x + idx * bin_w
            canvas.create_rectangle(x0, pad_y, x0 + bin_w + 1, pad_y + band_h, fill=col, outline="")
        canvas.create_rectangle(pad_x, pad_y, pad_x + plot_w, pad_y + band_h, outline="#475569")

        canvas.create_rectangle(
            pad_x, scatter_top, pad_x + plot_w, scatter_top + scatter_h,
            fill="#000000", outline=cls.ACCENT,
        )
        half_w = cfg.screen_half_width_mm
        for hit in simulator.hits[-3000:]:
            px = pad_x + ((hit.y_mm + half_w) / (2.0 * half_w)) * plot_w
            py = scatter_top + 6 + ((hit.z_norm + 1.0) * 0.5) * (scatter_h - 12)
            canvas.create_oval(px - 1.5, py - 1.5, px + 1.5, py + 1.5, fill=beam_color, outline="")

    @classmethod
    def draw_pde_wave(cls, canvas: tk.Canvas, simulator: DoubleSlitSimulator) -> None:
        """Render the live 2D FDTD scalar wave equation propagation field."""
        canvas.delete("all")
        w, h = max(200, canvas.winfo_width()), max(200, canvas.winfo_height())
        grid = simulator.pde_grid
        rows, cols = len(grid), len(grid[0]) if grid else 1
        pad = 30
        cw, ch = (w - 2 * pad) / cols, (h - 2 * pad - 20) / rows

        canvas.create_text(
            pad, 10, anchor="nw",
            text="2D Wave PDE Field (Custom FDTD Solver: d^2u/dt^2 = c^2 * Laplacian(u))",
            fill=cls.FG_MUTED, font=("Helvetica", 9),
        )
        wall_x = cols // 2
        for y in range(rows):
            for x in range(cols):
                val = grid[y][x]
                if x == wall_x and abs(val) < 1e-12:
                    color = "#64748b"
                elif abs(val) < 0.02:
                    continue
                else:
                    clamped = max(-1.0, min(1.0, val * 1.6))
                    mag = int(abs(clamped) * 245)
                    color = f"#00{mag:02x}ff" if clamped > 0 else f"#{mag:02x}2080"
                x0, y0 = pad + x * cw, pad + 18 + y * ch
                canvas.create_rectangle(x0, y0, x0 + cw + 0.5, y0 + ch + 0.5, fill=color, outline="")

    @classmethod
    def draw_chart(cls, canvas: tk.Canvas, simulator: DoubleSlitSimulator) -> None:
        """Draw the theoretical probability curve overlaid with the empirical hit histogram."""
        canvas.delete("all")
        w, h = max(200, canvas.winfo_width()), max(140, canvas.winfo_height())
        pl, pr, pt, pb = 45, 25, 28, 28
        pw, ph = w - pl - pr, h - pt - pb

        probs, emp = simulator.probabilities, simulator.normalized_histogram()
        n = len(probs)
        max_y = max(max(probs, default=1e-6), max(emp, default=0.0), 1e-6)
        beam_color = wavelength_to_hex(simulator.config.wavelength_nm)

        canvas.create_line(pl, pt, pl, pt + ph, fill="#475569")
        canvas.create_line(pl, pt + ph, pl + pw, pt + ph, fill="#475569")
        canvas.create_text(
            pl, 8, anchor="nw",
            text="Screen Probability Distribution: Theoretical Wave Curve (solid) vs. Empirical Histogram (bars)",
            fill=cls.FG_MUTED, font=("Helvetica", 9),
        )
        bw = pw / max(1, n)
        for i, val in enumerate(emp):
            if val <= 0.0:
                continue
            bh = (val / max_y) * ph
            x0 = pl + i * bw
            canvas.create_rectangle(x0, pt + ph - bh, x0 + max(1.5, bw), pt + ph, fill="#1d4ed8", outline="")

        coords: List[float] = []
        for i, val in enumerate(probs):
            coords.extend((pl + (i / max(1, n - 1)) * pw, pt + ph - (val / max_y) * ph))
        if len(coords) >= 4:
            canvas.create_line(*coords, fill=beam_color, width=2)

        hw = simulator.config.screen_half_width_mm
        canvas.create_text(pl, h - 10, text=f"-{hw:.0f} mm", fill=cls.FG_MUTED, font=("Helvetica", 8))
        canvas.create_text(pl + pw / 2, h - 10, text="0 mm", fill=cls.FG_MUTED, font=("Helvetica", 8))
        canvas.create_text(pl + pw, h - 10, text=f"+{hw:.0f} mm", fill=cls.FG_MUTED, font=("Helvetica", 8))
