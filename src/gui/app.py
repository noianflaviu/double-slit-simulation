"""Interactive 2D/3D desktop GUI for the Double-Slit Experiment Simulator."""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Optional, Tuple

from src.gui.renderer import CanvasRenderer
from src.services.models import ConfigValidationError, ExperimentConfig
from src.services.scene_projector import wavelength_to_hex
from src.services.simulator import PRESETS, DoubleSlitSimulator
from src.services.validator import ExperimentValidator


class DoubleSlitApp:
    """Presentation layer (Tier 3) wrapping DoubleSlitSimulator in a Tkinter desktop UI."""

    BG_DARK = "#0f172a"
    BG_PANEL = "#1e293b"
    BG_CANVAS = "#020617"
    FG_TEXT = "#f8fafc"
    FG_MUTED = "#94a3b8"
    ACCENT = "#38bdf8"
    DANGER = "#f87171"
    SUCCESS = "#4ade80"

    def __init__(self, root: tk.Tk) -> None:
        """Initialize the main application window, simulator state, and widgets."""
        self._root = root
        self._root.title("Double-Slit Experiment Simulator (Wave-Particle Duality)")
        self._root.geometry("1280x840")
        self._root.minsize(1040, 680)
        self._root.configure(bg=self.BG_DARK)

        self._simulator = DoubleSlitSimulator(PRESETS["Green Laser (532 nm)"])
        self._running = False
        self._after_id: Optional[str] = None
        self._drag_last: Optional[Tuple[int, int]] = None
        self._syncing = False

        self._preset_var = tk.StringVar(value="Green Laser (532 nm)")
        self._view_mode_var = tk.StringVar(value="3d")
        self._slit_mode_var = tk.StringVar(value="both")
        self._detector_var = tk.BooleanVar(value=False)

        self._wl_var = tk.StringVar(value="532.0")
        self._sep_var = tk.StringVar(value="0.25")
        self._width_var = tk.StringVar(value="0.05")
        self._dist_var = tk.StringVar(value="1.0")
        self._batch_var = tk.StringVar(value="40")

        self._yaw_var = tk.DoubleVar(value=-32.0)
        self._pitch_var = tk.DoubleVar(value=20.0)
        self._status_var = tk.StringVar(value="Ready. Adjust parameters and press Start Stream.")
        self._metrics_var = tk.StringVar(value="")

        self._configure_styles()
        self._build_layout()
        self._sync_inputs_from_config(self._simulator.config)
        self._simulator.step_wave_field(steps=12)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._root.after(80, self._redraw_all)

    def _configure_styles(self) -> None:
        """Configure cross-platform dark styling using the clam ttk theme."""
        style = ttk.Style(self._root)
        style.theme_use("clam")
        style.configure("TFrame", background=self.BG_DARK)
        style.configure("Panel.TFrame", background=self.BG_PANEL)
        style.configure("TLabelframe", background=self.BG_PANEL, foreground=self.ACCENT, bordercolor="#334155")
        style.configure("TLabelframe.Label", background=self.BG_PANEL, foreground=self.ACCENT, font=("Helvetica", 10, "bold"))
        style.configure("TLabel", background=self.BG_PANEL, foreground=self.FG_TEXT)
        style.configure("TButton", background="#334155", foreground=self.FG_TEXT, padding=6, borderwidth=0)
        style.map("TButton", background=[("active", "#475569")])
        style.configure("Accent.TButton", background="#0284c7", foreground="#ffffff", padding=6, font=("Helvetica", 10, "bold"))
        style.map("Accent.TButton", background=[("active", "#0369a1")])
        style.configure("TRadiobutton", background=self.BG_PANEL, foreground=self.FG_TEXT)
        style.map("TRadiobutton", background=[("active", self.BG_PANEL)])
        style.configure("TCheckbutton", background=self.BG_PANEL, foreground=self.FG_TEXT)
        style.map("TCheckbutton", background=[("active", self.BG_PANEL)])

    def _build_layout(self) -> None:
        """Construct the left control panel and right visualization area."""
        main_frame = ttk.Frame(self._root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        sidebar = ttk.Frame(main_frame, style="Panel.TFrame", width=335)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="DOUBLE-SLIT LAB", bg=self.BG_PANEL, fg=self.ACCENT, font=("Helvetica", 14, "bold")).pack(anchor="w", padx=12, pady=(12, 2))
        tk.Label(sidebar, text="Quantum Wave-Particle Duality", bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Helvetica", 9)).pack(anchor="w", padx=12, pady=(0, 8))

        preset_frame = ttk.LabelFrame(sidebar, text="Experiment Presets")
        preset_frame.pack(fill=tk.X, padx=10, pady=2)
        preset_combo = ttk.Combobox(preset_frame, textvariable=self._preset_var, values=list(PRESETS.keys()), state="readonly")
        preset_combo.pack(fill=tk.X, padx=8, pady=6)
        preset_combo.bind("<<ComboboxSelected>>", self._on_preset_selected)

        param_frame = ttk.LabelFrame(sidebar, text="Physical Parameters")
        param_frame.pack(fill=tk.X, padx=10, pady=2)
        self._sliders: Dict[str, ttk.Scale] = {}
        self._add_param_row(param_frame, "Wavelength (nm):", self._wl_var, 200.0, 900.0, "wl")
        self._add_param_row(param_frame, "Slit Sep d (mm):", self._sep_var, 0.05, 1.50, "sep")
        self._add_param_row(param_frame, "Slit Width a (mm):", self._width_var, 0.01, 0.40, "width")
        self._add_param_row(param_frame, "Screen Dist L (m):", self._dist_var, 0.2, 5.0, "dist")
        ttk.Button(param_frame, text="Apply Typed Parameters", command=self._apply_current_inputs).pack(fill=tk.X, padx=8, pady=(4, 6))

        mode_frame = ttk.LabelFrame(sidebar, text="Slit Configuration & Observer")
        mode_frame.pack(fill=tk.X, padx=10, pady=2)
        radio_row = ttk.Frame(mode_frame, style="Panel.TFrame")
        radio_row.pack(fill=tk.X, padx=8, pady=(4, 2))
        for label, value in (("Both", "both"), ("Left Only", "left"), ("Right Only", "right")):
            ttk.Radiobutton(radio_row, text=label, variable=self._slit_mode_var, value=value, command=self._apply_current_inputs).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Checkbutton(mode_frame, text="Which-Path Detector ON (Collapse Wave)", variable=self._detector_var, command=self._apply_current_inputs).pack(anchor="w", padx=8, pady=(2, 6))

        view_frame = ttk.LabelFrame(sidebar, text="Visualization & 3D Camera")
        view_frame.pack(fill=tk.X, padx=10, pady=2)
        view_row = ttk.Frame(view_frame, style="Panel.TFrame")
        view_row.pack(fill=tk.X, padx=8, pady=4)
        for label, value in (("3D Bench", "3d"), ("2D Screen", "2d"), ("2D Wave PDE", "pde")):
            ttk.Radiobutton(view_row, text=label, variable=self._view_mode_var, value=value, command=self._redraw_all).pack(side=tk.LEFT, padx=(0, 6))

        for lbl, var, lo, hi in (("3D Yaw:", self._yaw_var, -85.0, 85.0), ("3D Pitch:", self._pitch_var, -45.0, 60.0)):
            row = ttk.Frame(view_frame, style="Panel.TFrame")
            row.pack(fill=tk.X, padx=8, pady=2)
            ttk.Label(row, text=lbl, width=9).pack(side=tk.LEFT)
            ttk.Scale(row, from_=lo, to=hi, variable=var, command=lambda _v: self._redraw_main_canvas()).pack(side=tk.LEFT, fill=tk.X, expand=True)

        ctrl_frame = ttk.LabelFrame(sidebar, text="Particle Beam Controls")
        ctrl_frame.pack(fill=tk.X, padx=10, pady=2)
        batch_row = ttk.Frame(ctrl_frame, style="Panel.TFrame")
        batch_row.pack(fill=tk.X, padx=8, pady=4)
        ttk.Label(batch_row, text="Particles / tick:").pack(side=tk.LEFT)
        ttk.Entry(batch_row, textvariable=self._batch_var, width=8).pack(side=tk.RIGHT)

        self._toggle_btn = ttk.Button(ctrl_frame, text="Start Stream", style="Accent.TButton", command=self._toggle_stream)
        self._toggle_btn.pack(fill=tk.X, padx=8, pady=2)
        btn_row = ttk.Frame(ctrl_frame, style="Panel.TFrame")
        btn_row.pack(fill=tk.X, padx=8, pady=2)
        ttk.Button(btn_row, text="+500 Burst", command=lambda: self._emit_burst(500)).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(btn_row, text="Reset Hits", command=self._reset_hits).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(ctrl_frame, text="Export Profile CSV", command=self._export_csv).pack(fill=tk.X, padx=8, pady=(2, 6))

        tk.Label(sidebar, textvariable=self._metrics_var, bg=self.BG_PANEL, fg=self.FG_TEXT, justify=tk.LEFT, font=("Courier", 9)).pack(fill=tk.X, padx=12, pady=(4, 2))
        self._status_lbl = tk.Label(sidebar, textvariable=self._status_var, bg=self.BG_PANEL, fg=self.SUCCESS, wraplength=305, justify=tk.LEFT, font=("Helvetica", 9))
        self._status_lbl.pack(fill=tk.X, padx=12, pady=(2, 8))

        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._main_canvas = tk.Canvas(right_frame, bg=self.BG_CANVAS, highlightthickness=1, highlightbackground="#334155")
        self._main_canvas.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        self._main_canvas.bind("<Configure>", lambda _e: self._redraw_main_canvas())
        self._main_canvas.bind("<ButtonPress-1>", self._on_canvas_drag_start)
        self._main_canvas.bind("<B1-Motion>", self._on_canvas_drag_move)

        self._chart_canvas = tk.Canvas(right_frame, height=210, bg=self.BG_CANVAS, highlightthickness=1, highlightbackground="#334155")
        self._chart_canvas.pack(fill=tk.X)
        self._chart_canvas.bind("<Configure>", lambda _e: self._redraw_chart())

    def _add_param_row(self, parent: ttk.Widget, label: str, var: tk.StringVar, low: float, high: float, key: str) -> None:
        """Add a synchronized label, editable text box, and slider for a physics parameter."""
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill=tk.X, padx=8, pady=2)
        ttk.Label(row, text=label, width=17).pack(side=tk.LEFT)
        entry = ttk.Entry(row, textvariable=var, width=8)
        entry.pack(side=tk.RIGHT)
        entry.bind("<Return>", lambda _e: self._apply_current_inputs())
        slider = ttk.Scale(parent, from_=low, to=high, command=lambda val, v=var: self._on_slider_moved(v, val))
        slider.pack(fill=tk.X, padx=10, pady=(0, 3))
        self._sliders[key] = slider

    def _on_slider_moved(self, var: tk.StringVar, raw_val: str) -> None:
        """Update the corresponding entry text and rebuild simulation when a slider moves."""
        if self._syncing:
            return
        numeric = float(raw_val)
        var.set(f"{numeric:.3f}" if numeric < 1.0 else f"{numeric:.1f}")
        self._apply_current_inputs(show_popup=False)

    def _sync_inputs_from_config(self, cfg: ExperimentConfig) -> None:
        """Synchronize all UI inputs and sliders from a validated ExperimentConfig."""
        self._syncing = True
        try:
            self._wl_var.set(f"{cfg.wavelength_nm:.1f}")
            self._sep_var.set(f"{cfg.slit_separation_mm:.3f}")
            self._width_var.set(f"{cfg.slit_width_mm:.3f}")
            self._dist_var.set(f"{cfg.screen_distance_m:.2f}")
            self._slit_mode_var.set(cfg.slit_mode)
            self._detector_var.set(cfg.detector_on)
            self._sliders["wl"].set(cfg.wavelength_nm)
            self._sliders["sep"].set(cfg.slit_separation_mm)
            self._sliders["width"].set(cfg.slit_width_mm)
            self._sliders["dist"].set(cfg.screen_distance_m)
        finally:
            self._syncing = False

    def _set_status(self, message: str, is_error: bool = False) -> None:
        """Display a success or error status message without crashing the GUI."""
        self._status_var.set(message)
        self._status_lbl.configure(fg=self.DANGER if is_error else self.SUCCESS)

    def _on_preset_selected(self, _event: tk.Event) -> None:
        """Apply a selected experimental preset."""
        name = self._preset_var.get()
        cfg = PRESETS[name]
        self._simulator.update_config(cfg)
        self._simulator.step_wave_field(steps=10)
        self._sync_inputs_from_config(cfg)
        self._set_status(f"Loaded preset: {name}")
        self._redraw_all()

    def _apply_current_inputs(self, show_popup: bool = True) -> None:
        """Validate raw GUI input fields via ExperimentValidator and update the simulator."""
        raw = {
            "wavelength_nm": self._wl_var.get(),
            "slit_separation_mm": self._sep_var.get(),
            "slit_width_mm": self._width_var.get(),
            "screen_distance_m": self._dist_var.get(),
            "slit_mode": self._slit_mode_var.get(),
            "detector_on": self._detector_var.get(),
        }
        try:
            cfg = ExperimentValidator.parse_raw_config(raw)
        except ConfigValidationError as exc:
            self._set_status(f"Invalid input: {exc}", is_error=True)
            if show_popup:
                messagebox.showerror("Validation Error", str(exc))
            return

        self._simulator.update_config(cfg)
        self._simulator.step_wave_field(steps=10)
        self._sync_inputs_from_config(cfg)
        self._set_status("Parameters validated and applied.")
        self._redraw_all()

    def _read_batch_size(self) -> Optional[int]:
        """Safely parse and validate the particles-per-tick entry box."""
        try:
            return ExperimentValidator.validate_particle_count(int(self._batch_var.get().strip()))
        except (ValueError, ConfigValidationError) as exc:
            self._set_status(f"Invalid batch size: {exc}", is_error=True)
            messagebox.showerror("Validation Error", f"Particles per tick must be an integer (1..50000).\n{exc}")
            return None

    def _toggle_stream(self) -> None:
        """Start or pause continuous particle emission and wave field stepping."""
        if self._running:
            self._running = False
            if self._after_id is not None:
                self._root.after_cancel(self._after_id)
                self._after_id = None
            self._toggle_btn.configure(text="Start Stream")
            self._set_status("Stream paused.")
            return
        if self._read_batch_size() is None:
            return
        self._running = True
        self._toggle_btn.configure(text="Pause Stream")
        self._set_status("Streaming particles...")
        self._tick()

    def _tick(self) -> None:
        """Perform one animation frame of particle emission and PDE wave stepping."""
        if not self._running:
            return
        batch = self._read_batch_size()
        if batch is None:
            self._toggle_stream()
            return
        self._simulator.emit_particles(batch)
        if self._view_mode_var.get() == "pde":
            self._simulator.step_wave_field(steps=2)
        self._redraw_all()
        self._after_id = self._root.after(45, self._tick)

    def _emit_burst(self, count: int) -> None:
        """Emit an immediate burst of particles onto the detection screen."""
        self._simulator.emit_particles(count)
        if self._view_mode_var.get() == "pde":
            self._simulator.step_wave_field(steps=4)
        self._set_status(f"Emitted +{count} particles.")
        self._redraw_all()

    def _reset_hits(self) -> None:
        """Clear accumulated particle hits while keeping current physics parameters."""
        self._simulator.reset_particles()
        self._set_status("Detection screen cleared.")
        self._redraw_all()

    def _export_csv(self) -> None:
        """Export theoretical and empirical detection profiles to a CSV file."""
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(self._simulator.export_profile_csv())
            self._set_status(f"Exported CSV to {path}")
        except OSError as exc:
            self._set_status(f"Export failed: {exc}", is_error=True)
            messagebox.showerror("Export Error", str(exc))

    def _on_canvas_drag_start(self, event: tk.Event) -> None:
        """Record starting mouse coordinates for 3D camera orbit dragging."""
        self._drag_last = (event.x, event.y)

    def _on_canvas_drag_move(self, event: tk.Event) -> None:
        """Orbit the 3D camera smoothly when dragging on the 3D bench canvas."""
        if self._view_mode_var.get() != "3d" or self._drag_last is None:
            return
        dx, dy = event.x - self._drag_last[0], event.y - self._drag_last[1]
        self._drag_last = (event.x, event.y)
        self._yaw_var.set(max(-85.0, min(85.0, self._yaw_var.get() + dx * 0.45)))
        self._pitch_var.set(max(-45.0, min(60.0, self._pitch_var.get() + dy * 0.45)))
        self._redraw_main_canvas()

    def _redraw_all(self) -> None:
        """Refresh metrics readout, main visualization canvas, and bottom intensity graph."""
        m = self._simulator.summary_metrics()
        cfg = self._simulator.config
        regime = f"Single Slit ({cfg.slit_mode})" if cfg.slit_mode != "both" else (
            "Classical (Detector ON)" if cfg.detector_on else "Quantum Interference"
        )
        self._metrics_var.set(
            f"Regime:  {regime}\nHits:    {int(m['total_hits']):,}\n"
            f"Fringe:  {m['fringe_spacing_mm']:.2f} mm\nColor:   {wavelength_to_hex(cfg.wavelength_nm)}"
        )
        self._redraw_main_canvas()
        self._redraw_chart()

    def _redraw_main_canvas(self) -> None:
        """Render the selected visualization mode (3D Bench, 2D Screen, or 2D Wave PDE)."""
        mode = self._view_mode_var.get()
        if mode == "3d":
            CanvasRenderer.draw_3d_bench(self._main_canvas, self._simulator, self._yaw_var.get(), self._pitch_var.get())
        elif mode == "2d":
            CanvasRenderer.draw_2d_screen(self._main_canvas, self._simulator)
        else:
            CanvasRenderer.draw_pde_wave(self._main_canvas, self._simulator)

    def _redraw_chart(self) -> None:
        """Draw the theoretical probability curve overlaid with the empirical histogram."""
        CanvasRenderer.draw_chart(self._chart_canvas, self._simulator)

    def _on_close(self) -> None:
        """Cleanly cancel pending animation ticks before closing the window."""
        self._running = False
        if self._after_id is not None:
            self._root.after_cancel(self._after_id)
        self._root.destroy()


def launch_app() -> None:
    """Create the root Tkinter window and run the Double-Slit Experiment Simulator."""
    root = tk.Tk()
    DoubleSlitApp(root)
    root.mainloop()


if __name__ == "__main__":
    launch_app()
