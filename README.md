# Double-Slit Experiment Simulator (Wave-Particle Duality)

Interactive **2D & 3D desktop simulation** of Young's Double-Slit Experiment demonstrating wave-particle duality, built from scratch in Python 3 using a **3-tier layered architecture** and a **custom mathematics framework** (no NumPy/SciPy).

## Key Features
- **Custom Mathematics Framework (`src/maths_framework/`):** built from scratch with strict validation and **100% unit test coverage** (`ComplexNumber`, `Vector3D`, `Matrix4x4`, `WaveEquation2DSolver`).
- **Simulation & Validation Services (`src/services/`):** quantum interference vs. which-path detector collapse, single-slit diffraction, 3D projection, spectral wavelength color mapping, CSV export, and crash-proof validation (**100% coverage**).
- **Interactive Desktop GUI (`src/gui/`):** rotatable 3D optical bench, 2D detection screen, live 2D Wave PDE field, synchronized sliders/entries, presets, and theoretical vs. empirical probability chart.

## Architecture (3-Tier Layered)
~~~text
src/
├── maths_framework/   # Tier 1: ComplexNumber, Vector3D, Matrix4x4, WaveEquation2DSolver
├── services/          # Tier 2: ExperimentValidator, DoubleSlitSimulator, SceneProjector3D
└── gui/               # Tier 3: Tkinter desktop application & CanvasRenderer
~~~

## Installation & Quick Start
1. Clone the repository:
~~~bash
git clone [https://github.com/noianflaviu/double-slit-simulation.git](https://github.com/noianflaviu/double-slit-simulation.git)
cd double-slit-simulation
~~~
2. Create a virtual environment and install dependencies (macOS / Linux):
~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~
   Or on Windows (PowerShell):
~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
~~~
3. Launch the desktop application:
~~~bash
python main.py
~~~

## Tests & Coverage (100%)
~~~bash
pytest --cov=src/maths_framework --cov=src/services --cov-report=term-missing --cov-report=html:docs/coverage_report
~~~
- Summary table: [`docs/coverage_summary.txt`](docs/coverage_summary.txt)
- Full HTML coverage report: `docs/coverage_report/index.html`

## Documentation & User Manual
- Auto-generated API docs: `docs/api/index.html` (generated with `pdoc src -o docs/api`)
- Step-by-step User Manual: [`docs/USER_MANUAL.md`](docs/USER_MANUAL.md)
