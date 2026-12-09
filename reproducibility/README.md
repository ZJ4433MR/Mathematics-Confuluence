# Reproducibility

Run the primary CSDI comparison from the repository root.

    python -m pip install -r reproducibility/requirements.txt
    python reproducibility/primary_results.py

The script uses archived paired task scores and a 10,000-replicate circular
date-block bootstrap. The two reported path reductions should round to 45.80%
and 48.48%. The score intervals are signed percentage changes.

- `config/schedule.json` lists test windows, masks, checkpoints, random
  seeds, ensemble sizes, and diffusion steps.
- `config/mask_plan.json` records each mask's SHA-256, kernel bandwidth,
  and native missing-coordinate count.
- `config/experiment.json` gives method and analysis settings and input
  checksums. The four original CSDI state dictionaries are in `checkpoints/`.
  Obtain the AQI36 checkpoint from the upstream PriSTI benchmark and verify it
  against the listed SHA-256.
- `results/paired.csv.gz` contains scores by dataset, window, mask,
  checkpoint, method, and reveal direction. `Center` denotes Confluence.
  `path` and `cross` are the squared kernel discrepancies, scaled by
  10^6. `ES` and `CRPS` refer to forecasts after true first reveals.
  The other tables cover the reported additional analyses.
- `metrics.py` contains the archived scoring routines.

The experiments use the daily 12 Industry Portfolios from the Kenneth R. French
Data Library, ETTh1 from ETDataset, and AQI36 from the PriSTI benchmark. Obtain
the original time series from those sources. The repository contains the
inference correction, exact analysis inputs and reported scores. Generating
new diffusion trajectories requires a compatible CSDI or PriSTI sampler and
the preprocessing described in the manuscript.
