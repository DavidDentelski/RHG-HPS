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

The two circuit groups cover the five-qubit random Clifford circuits. The first group supplies 0.3% results for the two smaller distance pairs and the second supplies all other settings. Gate order is shared in `experiments/circuits/gate_orders.zip`. To run one job, pass `--job N` with a zero-based index after filtering to five-qubit random circuits. Short jobs sample one block per nonempty arm. Full groups rebuild their reports sequentially on a local host.

## Injection and teleportation with Tsim (Fig. 9 and Tables S35–S40)

The 18 supplied-state comparisons use Tsim for every quantum outcome. For the published values, run `python analysis/tsim_data.py` to validate the batches, then `python reproduce.py --figure 9` and `python reproduce.py --tables`. Those steps use the base environment and need no Tsim installation.

For a physical replay use a separate Linux x86-64 environment with Python 3.12, g++ and assertions enabled. The interface uses the compiled channel map of bloqade-tsim 1.1.0. Keep the pinned versions.

```sh
python3.12 -m venv .venv-tsim
. .venv-tsim/bin/activate
python -m pip install -r experiments/tsim/requirements-lock.txt
python replay_tsim.py --list
python replay_tsim.py --job inject_transfer_w2_L00_d5_p5_000_local
python replay_tsim.py --job teleport_transfer_w2_L00_d5_p5_000_local
python replay_tsim.py --job inject_transfer_w2_L00_d5_p3_000_0000
```

A job runs A (standard), B (ordinary HPS) and C (observable-aware HPS) in order and checks every recorded field. Timing and peak process memory vary by host and are excluded. The injected d = 5, 0.5% example has 2,584, 6,702 and 6,739 failures. Use `--smoke` for ideal-circuit checks and 2,048 retained samples per arm across the grid. These short runs test the interface and do not reproduce the full-sample statistics. Use `--all` for all 410 full jobs (311,562,240 retained draws), a long CPU run. The default is one process at a time. Set `--workers N` according to available CPU and memory. Each invocation writes a new directory under `build/runs/`.

* `data/tsim/plan.json` fixes the quotas and seeds. The two local jobs at d = 5 and 0.5% use master 750196232. The other 408 jobs use the first eight SHA-256 bytes of the string `4525016027208003368-<job ID>` as a big-endian integer. Each job derives independent streams for setting choices, physical faults and Tsim sampling. B and C consume successive draws of shared quantum samplers. Replaying C requires running B first.
* `data/tsim/batches.jsonl` contains one record per job and arm. The two branch counts are `matching` and their failures are `wrong`. The sums of preparations and squared preparations are `paid` and `paid2`. The audit rederives all 4,510 stream seeds, checks quotas and budgets, and aggregates before forming ratios. Rates in the plan are per mille. The denominator is the retained count `n`, not the proposal count `generated`.
* The runner uses the shared assembly code in `experiments/circuits/remaining/` and both groups' original circuit specifications and resource targets. Tsim samples standard circuit noise directly. For HPS, `bridge.py` maps the accepted physical faults to the compiled Tsim circuit and checks detector agreement shot by shot. Tsim samples both detectors and final outcomes. Correlated matching supplies the correction. A uniformly chosen setting matches the decoded choice with probability one half for each physical history. Matching implements feed-forward in the simulator and never triggers an assembly retry.
* Earlier injection and teleportation counts in `data/circuits/` and the historical replay fixtures are retained for auditing those campaigns. Their outcome counts are excluded from the figures and tables. Only five-qubit random-circuit results come from those reports.

## Exact replay of selected production batches

Run these commands in the same environment as the simulations. They read the original plans and recompute fresh samples. The reference records live in `tests/replay/`. No external archive is needed.

```sh
python check_replay.py memory --workers 4
python check_replay.py clifford --workers 4
python check_replay.py hadamard
python check_replay.py hadamard_repeat
python check_replay.py phase_followup
python check_replay.py gap --workers 4
python check_replay.py circuits --group p03_d57
python check_replay.py circuits --group remaining
```

On Linux x86-64, `python check_replay.py all` runs the historical checks below sequentially with one worker by default. The larger circuit models need several GiB per process. Increase the worker count only if enough memory is available. Each invocation creates a directory under `build/replay/`. A failed comparison returns a nonzero exit status. Run the separate Tsim checks above for the final injection and teleportation results. A production sweep with `--full` is much more expensive.

| Study | Reference sample | What must agree |
|---|---|---|
| Memory | 367 checkpoints across 117 main, five alternative and 58 lower-noise configurations | Accepted shots, X and Z failures and their intersection, sum, squared sum and maximum of preparation counts |
| S and CNOT | First confirmation block for all 90 distinct arms, plus two separately identified S scouting blocks | Full failure histogram, cost moments and stream digest |
| H and follow-ups | 21 H blocks, two independent repeat blocks and one paired S block | Full records including the paired outcomes and costs. H arms that reuse memory draws are covered by the memory check |
| Gap | 162 first blocks in 72 settings, including 45 feasible whole-segment comparisons and their references | Draw counts, job signatures and SHA-256 digests of the result arrays, excluding CPU time |
| Historical circuit campaigns | 68 and 238 arm records across 20 and 70 settings respectively | All nonempty arms of the first job for circuit index zero at each setting. The check compares every simulation field including failure masks, joint outputs where applicable, seed and cost moments |

For algorithms, the first job for each setting is identified by the suffix `_0000`. The production unit is 2,048 draws. Shortened jobs have different scheduling metadata. Their checksums are verified before comparing the simulation fields. The two campaigns share circuit key 3084457171 and sampling master seed 3045599843. Statistical summaries of random circuits use the full 40-circuit ensembles.

### Memory stream selection

`experiments/memory/replay.json` maps each reported configuration to the original schedule and separate random streams for the selected and standard arms. It records restarts as pairs of the starting block and the new seed. The historical reference often comes from a different campaign than the selected arm. The index starts at zero within each extension. The released runner resolves those indices from a continuous block number. It also preserves the original region order and the few cutoffs that differ from the final grid.

A production block contains 25,000 shots. Some saved checkpoints aggregate four consecutive blocks. In `tests/replay/memory.json` each row contains T, smaller distance, rate **per mille**, series, arm, first block, seven integer values and a provenance label. The integers are n, X, Z, both, sum of preparations, sum of squared preparations and maximum preparations. The CLI accepts rates in **percent**.

```sh
python simulate.py memory --layers 4 --distance 5 --p 0.3 --shots 25000
python simulate.py memory --layers 8 --distance 9 --p 0.3 --variant Base --shots 25000
python simulate.py memory --layers 12 --distance 7 --p 0.3 --variant Prior --shots 25000
python simulate.py memory --layers 6 --distance 7 --p 0.4 --start-block 40 --shots 25000
```

The first command gives two X failures and six Z failures in the standard arm. The last command starts at the first extension of a reused standard arm. The original records for both six-layer extensions are in `tests/replay/depth_extensions.jsonl`. `Prior` applies to T = 8 at d = 7 or 9 and T = 12 or 16 at d = 7. `Base` applies to T = 8 at d = 9. All five variants use 0.3%.

For an exact comparison keep the original block size, seeds, draw order, policies and pinned numerical libraries. A shortened final block changes the random draws. Use `--seed` for an independent experiment. The S/CNOT confirmation runner defaults to master seed 1467226073 and draws five 5,000-shot slices per block. The H, gap and circuit campaigns carry their own frozen inputs. Results can depend on the CPU instruction set and compiled libraries. Wall-clock times vary by host.

### Checking the Zenodo archives

Unpack the source, `RHG_evidence.zip` and `RHG_recovered_batches.zip` side by side. From the source directory run

```sh
python ../RHG_evidence/audit.py .
python verify_recovered.py ../RHG_recovered_batches
```

The first archive includes copies of the Tsim job plan and records and checks them against the source files. The second contains all 14,192 production blocks for S at d = 9, T = 5, p = 0.3% and 88,339 batches from the earlier circuit campaign. Its audit checks both S histograms, circuit seeds and all 2,150 original count and preparation rows. Only the random circuits from that campaign enter the published algorithm tables.

The S mean reduction is 46.1125%. Figure 6 and Table S30 use the joint failure histogram in `data/S_d9_p3_T5_histogram.json` to obtain the 95% interval [44.2988%, 47.8671%]. The two scouting blocks are excluded.
