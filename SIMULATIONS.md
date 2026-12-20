# Simulation guide

Use the Python 3.12 environment described in the [README](README.md). Run from the repository root. Each invocation creates a unique directory under `build/runs/`, prints its path and records the settings. No cloud account is needed.

## Short local checks

```sh
python simulate.py memory --distance 5 --layers 5 --p 0.3 --shots 5000
python simulate.py memory --distance 7 --layers 8 --p 0.25 --shots 1000
python simulate.py clifford --gate S --distance 5 --layers 9 --p 0.4
python simulate.py clifford --gate CX --distance 5 --layers 5 --p 0.3
```

The CLI uses **percent**. The value 0.3 means a physical error probability of 0.003. Distance is the smaller distance. Memory compares selected distance d with unselected d+2 and tests X and Z on the same draw. Each 25,000-shot S or CNOT block records the joint failure mask, so observable averages preserve correlations. The fixed first segment uses the same standard arm.

For a statistically independent memory or S/CNOT replicate pass `--seed` with a fresh positive 32-bit integer. Keep the emitted settings and batches. With no override the runner is deterministic. To sample the reported arm sizes, omit `--shots` and append `--full`. This may take billions of samples per setting. A short test is only a software check.

* Memory covers T = 4 through 16 at d = 5, 7, 9 for 0.3, 0.4, 0.5%. At 0.20 and 0.25% it covers the same durations at d = 5, 7 and T = 8, 12, 16 at d = 9. The `series=primary` rows select the main schedule. Historical schedule variants are separate in the CSV.
* Frozen memory inputs are in `experiments/memory/`, `data/low_noise_d5_plans.json` and the three low-noise study JSON files. Run `python experiments/memory/rebuild_d5.py` to independently regenerate the 26 low-noise d = 5 schedules and check their costs, checks and peaks.
* S and CX cover T = 5 and 9 at each of the three main rates and distances. Plans are in `experiments/clifford/plans/`. The H plans there preserve the original catalog for validation. Use the dedicated H runner below for the reported results.

## Compiled samplers

Use x86-64 Linux with a C++20 compiler (g++), x86-64-v3 support, and Python 3.12 with assertions enabled. WSL is supported. For a separate environment matching the compiled sampler checks, install `experiments/clifford/requirements-lock.txt`. The per-study locks record the original dependencies. Each sampler builds its libraries in a new output directory. The `--workers` option limits Linux CPU affinity. It defaults to two CPUs.

```sh
python simulate.py hadamard
python simulate.py hadamard_repeat
python simulate.py phase_followup
python simulate.py gap
python simulate.py circuits --group p03_d57
python simulate.py circuits --group remaining
```

Append `--full` only when intending to run the production plan. Without it these commands perform small checks. The H check covers all 18 main settings and five paired follow-ups. The repeat covers the independent d = 5, T = 5, 0.3% H comparison. The phase follow-up supplies the sixth paired comparison. For gap tests, the frozen score data are in `experiments/gap/frozen.zip`. The CPU timing study is separate and its runtime depends on the host. Instructions are in the evidence archive.

The circuit groups form one data set. The first group supplies earlier 0.3% results for the two smaller distance pairs. The second supplies the remaining jobs. The two sampler versions preserve the original random streams. Gate order is shared in `experiments/circuits/gate_orders.zip`. The runner keeps the two magic-state protocols and five-qubit random circuits. To run a specific job, pass `--job N` with a zero-based index in the corresponding plan after that filter. Each short job samples one block per nonempty arm. The full group without an index also rebuilds its reports. Full jobs run sequentially on a local host.

## Reproduction and uncertainty

The paper values are reconstructed from the archived observations in `data/`. Resampling is a separate test. The 25,000-shot memory streams use the prefix and saturation master seeds 826194573 and 963157284, the low-noise d = 5 seed 584213907 and the seeds in the d = 7, 9 study files. The S/CX block runner defaults to 1467226073. The compiled studies carry plan-specific seeds in the experiment directories or circuit plans. The retained batch files preserve the original checkpoints and seed metadata where available.

The main memory data combine several campaigns, including reuses of earlier standard draws and schedule extensions. The unified runner applies the final policies and arm sizes. It does not promise identical bit streams for those historical campaigns. The independent H confirmation is kept separate from the original run. For S at d = 9, T = 5, p = 0.3%, only observable marginals and the X/Z overlap were retained. The analysis reproduces the conservative variance bound described in the supplement. It does not infer an unobserved joint histogram. The first circuit group's compact counts, resources and plan are available even though its individual checkpoints were not retained in this archive.

The evidence archive's `audit.py` compares retained batches and reports against this checkout. No new random draws are needed for that audit. Changes to gate order, post-selection policies, terminations or sample counts define a different experiment.
