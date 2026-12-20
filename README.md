# Hierarchical post-selection of resource states for the RHG lattice

Reproduction package for the paper by David Dentelski.

[Supplementary Material (PDF)](supplementary/Supplementary_Material.pdf) · [Simulation guide](SIMULATIONS.md)

## Rebuild the paper results

Use Python 3.12 with assertions enabled. The following commands run from the root of a fresh checkout on Linux. On Windows use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
python verify.py --inputs-only
python reproduce.py --all
python verify.py
python -m unittest discover -s tests -v
```

All inputs for the figures and supplementary tables are in this repository. Once the dependencies are installed, the rebuild works offline. It does not launch simulations. Generated files go to `build/`.

To generate a single figure, run `python reproduce.py --figure 6`, replacing 6 with any figure number below. To generate just the tables, run `python reproduce.py --tables`. The full build also writes `build/table_rows.json` and a standalone LaTeX project in `build/supplementary/`. To compile it, enter that directory and run `tectonic --untrusted main.tex`. A first build may need network access to fetch TeX packages. A compiled copy is included above.

## Replay original simulations

For a first comparison, run `python simulate.py memory --layers 4 --distance 5 --p 0.3 --shots 25000`. The standard memory should give two X failures and six Z failures. For a broader check, `python check_replay.py memory --workers 4` compares 367 archived checkpoints spanning every reported memory setting.

For Fig. 9, run `python analysis/tsim_data.py` to verify the 410 recorded Tsim jobs offline. For an exact simulation replay, use the separate Linux environment and `replay_tsim.py` commands in the [simulation guide](SIMULATIONS.md).

The [simulation guide](SIMULATIONS.md) gives commands for all experiment families, including full runs, independent replications and the two Zenodo evidence archives. The selected-batch checks compare exact integer results. They do not rerun the full production sample.

## Figure index

| Fig. | PDF in `build/figures/` | What it shows | Source in `analysis/` |
|---|---|---|---|
| 1 | resource.pdf | RHG resource geometry | figures.py |
| 2 | checks.pdf | Syndrome checks | assembly.py |
| 3 | depths.pdf | Memory error reduction vs. duration | plots.py |
| 4 | usage.pdf | Peak live qubits | plots.py |
| 5 | gap_comparison.pdf | Retry locations and gap scores | gap_data.py |
| 6 | gate_means.pdf | Mean error across all tested products | gate_plots.py |
| 7 | gate_products_3.pdf | Clifford products at 0.3% | gate_plots.py |
| 8 | algorithm_random.pdf | Five-qubit random Clifford circuits | algorithm_plots.py |
| 9 | algorithm_magic.pdf | Injection and teleportation with Tsim | algorithm_plots.py |
| 10 | low_noise.pdf | Memory at lower noise | low_noise.py |
| 11 | assembly.pdf | Spatial assembly | assembly.py |
| 12 | comparison.pdf | Memory comparisons | plots.py |
| 13 | preparations.pdf | Qubit preparations including retries | plots.py |
| 14 | gate_products_4.pdf | Clifford products at 0.4% | gate_plots.py |
| 15 | gate_products_5.pdf | Clifford products at 0.5% | gate_plots.py |
| 16 | tailored.pdf | Six observable-specific comparisons | tailored_data.py |

## Supplementary tables and evidence

`analysis/make_tables.py` generates the numerical rows. The files in `supplementary/templates/` supply headings, notes and layout.

| Tables | Evidence |
|---|---|
| S1–S2 | Boundary convention and assembly geometry in `rhg_sweep/` and `experiments/memory/` |
| S3–S6 | `data/measurements.csv`, 117 primary configurations and the alternative allocation in Sec. IX B |
| S7–S13 | Memory counts above, `data/low_noise_d5.csv` and the three `data/low_p_*/` reports |
| S14–S19 | `data/gap_confirmation_v1/` including the separate CPU benchmark |
| S20–S31 | `data/gate_measurements.csv`, `gate_all_means.csv`, `clifford_histograms.json`, `S_d9_p3_T5_histogram.json` and final H records |
| S32–S34 | `data/h_memory_v1/` and the S case of `data/clifford_six_confirmation/` |
| S35–S41 | `data/circuits/` for five-qubit random circuits and `data/tsim/` for injection and teleportation |

For the empty-syndrome check below S14, `data/gap_confirmation_v1/empty_syndrome.csv` gives the target pass probability and the conditional mass of all patterns scoring at least as well as the empty pattern for each adjustable test. The table build checks the affected configurations and recomputes the median from the individual reductions.

`reference.json` stores SHA-256 checksums of the released inputs, the 16 manuscript PDFs and each table's numerical rows with whitespace normalized. The reference values are independent of the generated files. After a full build, `verify.py` checks the inputs, all 955 rows and all 16 exact PDFs. A different renderer can change a PDF's bytes. Use `--allow-pdf-differences` only to diagnose that case and inspect the reported figures separately.

The companion evidence archives contain the retained simulation batches, timing code and an audit script. They are optional for rebuilding the figures and tables. See [the simulation guide](SIMULATIONS.md) for sampling, seed conventions and limits on exact replay.
