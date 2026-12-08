# RPhys Jupyter notebooks

- [Calibration history](RPhys_calibration_history.ipynb) covers camera calibration, stereo alignment, and known-dimension checks.
- [Wave tank final results](Wave_tank_final_results.ipynb) covers wave annotations, crest tracking, breaking times, trough geometry, and outlier sensitivity.

Clone the repository to keep the notebooks with their inputs. From the repository root, launch JupyterLab with:

```bash
jupyter lab results_graphs/notebooks
```

Both notebooks include saved outputs. To run all cells, use a Python 3 kernel with IPython and Matplotlib. The calibration notebook reads the existing calibration archive and regenerates its figures under `calibration_figures/`. The final-results notebook reads the frozen tables and figures in [wave-results](wave-results/). Its analysis script also uses NumPy, pandas, and SciPy.
