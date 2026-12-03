# RPhys Wave Tank: Calibration and Simulation

Tools for the RPhys wave-tank experiment: stereo camera calibration, dry 3D
measurement validation, a browser-based CAD viewer with synthetic waves and
camera rays, and experimental hardware scripts.

Start with the camera tools to establish measurement geometry, or run the web
simulator to explore the assembly visually. The simulator currently uses
manually specified camera positions; it does not load the saved camera
calibration or reconstruct waves from video.

## Repository layout

| Location | Purpose |
| --- | --- |
| [camera/](camera/README.md) | ChArUco detection, lens calibration, stereo geometry, tank alignment, and measurement validation. |
| [wave-cad-sim/](wave-cad-sim/README.md) | Interactive CAD assembly, synthetic wave surface, and stereo ray visualization. |
| `main.py` | Host script sending sinusoidal paddle commands over serial. |
| `servos/main.py` | MicroPython firmware controlling two PWM servos from serial commands. |
| `ultrasonic/main.py` | Host script reading sensor output over serial. |
| `point_graphing/` | HTTP point-data client; see its script arguments and requirements. |

The hardware scripts contain device-specific serial paths and GPIO settings.
Review those settings and the physical setup before running them; the host
paddle script sends commands continuously, and the servo firmware initializes
the motors when started.

## Camera tools

Start with the [camera workflow](camera/WORKFLOW.md) for the exact commands.
Run `python -m camera --help` from the repository root to list the tools.
Use the browser calibration assistant for intrinsics, stereo and world alignment.
Follow with saved reference measurements, wave recording, and video-native
annotation and analysis.

The [calibration reference](camera/CALIBRATION_REFERENCE.md) explains file schemas
and coordinate conventions. The [known-board diagnostic](camera/diagnostics/README.md)
explains how to compare a saved pair with known board geometry.

## Web simulator

Requires Node.js 22.13 or newer. From the repository root:

```bash
cd wave-cad-sim
```

Copy your original `Full Assembly.stl` to `public/full-assembly.stl`. This large
CAD file is intentionally excluded from Git and must be supplied separately.
The viewer assumes STL coordinates are meters and CAD Z points upward.

```bash
npm ci
npm run dev
```

Open `http://localhost:3000`. Drag to orbit, scroll to zoom, adjust wave
amplitude/frequency/phase speed, change ray density, toggle scene layers, and
pause or resume the animation.

This is a synthetic 2.5D digital twin, not validated free-surface CFD. It does
not simulate overturning, splashing, turbulence, or air entrainment. Camera
placement and dashboard timing/synchronization readouts are illustrative;
they do not report actual camera measurements.

## Verification

From the repository root, with the Python environment active:

```bash
python -m pytest camera/tests/test_charuco_geometry_diagnostic.py
```

From `wave-cad-sim/`, after supplying the CAD asset and installing dependencies:

```bash
npm run lint
npm test
```

`npm test` builds the simulator and checks the rendered interface and asset
wiring. These checks do not establish experimental calibration accuracy or
validate the wave physics. Keep generated reports under `outputs/`, and keep
virtual environments, caches, and generated media out of new commits.
