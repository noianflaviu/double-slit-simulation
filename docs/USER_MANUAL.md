# Double-Slit Experiment Simulator — Step-by-Step User Manual

## 1. Launching the Application
Activate the virtual environment and run `python main.py` (or `python3 main.py`) from the repository root.

![Main 3D Interface](screenshots/01_main_3d_view.png)

## 2. Presets & Physical Parameters
1. Pick a ready-made setup from **Experiment Presets** (e.g., *Green Laser 532 nm*, *Red He-Ne Laser 633 nm*, *Detector Active*, *Single Slit Diffraction*).
2. Adjust **Wavelength**, **Slit Separation d**, **Slit Width a**, or **Screen Distance L** via sliders, or type custom numbers and click **Apply Typed Parameters**.

## 3. Running the Particle Stream
1. Click **Start Stream** to fire particles continuously or **+500 Burst** for an instant batch.
2. Watch individual hits accumulate into interference fringes while the empirical histogram (blue bars) converges to the theoretical quantum curve (solid line).
3. Use **Reset Hits** to clear the screen or **Export Profile CSV** to save the numerical profile.

![2D Detection Screen](screenshots/02_2d_screen_view.png)

## 4. Wave-Particle Duality & Detector Collapse
1. Check **Which-Path Detector ON (Collapse Wave)** to observe the interference fringes collapse into a classical sum of two single-slit patterns.
2. Switch **Slit Configuration** to **Left Only** or **Right Only** for single-slit Fraunhofer diffraction.

![Detector Active Mode](screenshots/03_detector_on.png)

## 5. 3D Orbit & 2D Wave PDE Field
1. In **3D Bench** mode, drag directly on the canvas or move **3D Yaw / 3D Pitch** sliders to orbit the apparatus.
2. Switch to **2D Wave PDE** and press **Start Stream** to watch the custom FDTD solver propagate waves through the slits.

![2D Wave PDE Field](screenshots/04_pde_wave_view.png)

## 6. Crash-Proof Input Validation
Invalid inputs (text, negative values, empty fields, or `slit_width >= slit_separation`) are caught by `ExperimentValidator` with a clear dialog and status message instead of crashing.

![Validation Error Dialog](screenshots/05_validation_error.png)
