# Figure_gen_for_NARDL

Generate thesis-ready NARDL fit/asymmetry plots for all countries using the built-in dataset.

## Files
- make_thesis_figures_nardl.py : driver to create plots
- nardl_example.py : NARDL utilities (estimation, long-run effects)
- multi_transport_analysis.py : embedded dataset loader
- multi_transport_data.py : supporting data definitions

## Usage
```bash
python3 make_thesis_figures_nardl.py
```
Outputs: `thesis_figures_nardl/{country}_{transport}_nardl_thesis.png`

## Requirements
pandas, numpy, matplotlib, statsmodels, scipy
