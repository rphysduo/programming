# Wave-analysis package reference

For installation and every operating stage, use the repository's
[canonical camera workflow](../WORKFLOW.md). It replaces the overlapping
physical-analysis and automation workflow documents.

## Module responsibilities

| Module | Responsibility |
|---|---|
| `session_io.py`, `reports.py` | Original-frame identity, timestamp/hash/video audits |
| `annotations.py`, `annotation_web.py`, `static/annotate.js` | Revisioned human observations and browser editor |
| `stereo.py` | Existing stereo geometry, diagnostic export and status retention |
| `config.py`, `profiles.py`, `pipeline.py` | Measured conventions, slice/gap selection, profiles and outputs |
| `wave_features.py` | Supported slopes, height/wavelength, geometric shape and linear references |
| `tracking.py`, `auto_tracking.py` | Reviewed identities and provisional motion/packet links |
| `suggestions.py`, `automation_cli.py` | Human-initialized image proposals and held-out evaluation |
| `dataset.py`, `prediction.py` | Complete-trial readiness, causal baselines and model application |
| `plots.py` | Headless plots that preserve missing regions |

Manual point status, geometric validity and independent physical accuracy remain
separate. Image traces do not by themselves become stereo surface points.
Unknown uncertainty/outcomes stay unavailable. Tests and demonstrations use
synthetic inputs and do not establish experimental wave accuracy.

Run `python -m camera analyze --help` from the repository root. Public stage functions
remain in their existing modules; this documentation cleanup changes no APIs.
