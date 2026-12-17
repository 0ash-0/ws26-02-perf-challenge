# Operation LegacyFlow

[Leaderboard](https://hkust-asc.github.io/ws26-02-perf-challenge/) · [繁體中文](README.zh.md)

Speed up the particle simulation in `legacy_sim.py`. Replace `solve` in `solution.py`, check both outputs, then [open a pull request](#submit-a-pull-request) **before 00:00 HKT on Sunday, 27 December 2026**. We encourage AI tools and existing libraries. You must be able to explain your changes.

This is an individual take-home for HKUST ASC27 training. Everyone seeking a place on a team must submit, including students who already have teammates. You do not need a winning time to join.

## Start here

1. **First time on the cluster?** Follow sections 1 and 2 of the [Cluster Guide](CLUSTER_GUIDE.md) to get your account and set up `ssh asc-lab`.
2. **Already logged in?** [Run your first Slurm job](#your-first-slurm-job). Look for two `PASS` lines before editing `solution.py`.
3. Check the [rules and scoring](#rules-and-evaluation), then [submit your solution](#submit-a-pull-request).

## Background

Imagine a sheet with a heat source at each particle. First, each particle compares its features with every other particle to decide how much energy to deposit. Next, those deposits add up on the sheet. Finally, each cell exchanges energy with its four neighbours and reacts to its own value. The edges wrap around. This is a synthetic workload, not a physical heat model.

For a real particle-to-mesh application, see [Particle Mesh Ewald in GROMACS](https://manual.gromacs.org/current/reference-manual/functions/long-range-electrostatics.html). PME uses FFTs for long-range electrostatics. No FFT is required here.

## Entrypoint and `float64` specification

Keep the `solve` signature and return types in [solution.py](solution.py).

```python
def solve(P, M, grid, coords, steps, dt) -> tuple[np.ndarray, np.ndarray]:
    ...
    return final_grid, energy
```

### Inputs and outputs

Each of the N particles has D features and a position on a grid with H rows and W columns. Return both outputs as NumPy arrays.

```text
Input        Shape     Type      Meaning
P            (N, D)    float64   Particle features
M            (D, D)    float64   Interaction matrix
grid         (H, W)    float64   Initial field
coords       (N, 2)    int64     (row, column) for each particle
steps        scalar    int       Number of updates, steps >= 0
dt           scalar    float     Time per update

Output       Shape     Type      Meaning
final_grid   (H, W)    float64   Field after all updates
energy       (N,)      float64   Energy deposited by each particle
```

The following pseudocode describes the FP64 reference in [legacy_sim.py](legacy_sim.py).

### 1. Compute particle energy

Each particle compares its features with every particle, including itself. Apply softmax across each row of scores.

```text
S[i, j]   = sum_{a,b}(P[i, a] * M[a, b] * P[j, b]) / sqrt(D)
A[i, :]   = softmax(S[i, :])
U[i, d]   = sum_j(A[i, j] * P[j, d])
energy[i] = sum_d(U[i, d]^2)
```

### 2. Add energy to the grid

Coordinates satisfy `0 <= r < H` and `0 <= c < W`. When particles share a cell, add **every** contribution.

```text
current = copy(grid)
for each particle i:
    r, c = coords[i]
    current[r, c] += energy[i]
```

### 3. Apply the periodic five-point stencil

Repeat the update for `steps` rounds. Read all cells from the previous round and wrap around each edge. With zero steps, return the grid from stage 2.

```text
repeat steps times:
    next_grid = new array of shape (H, W)
    for each cell (r, c):
        center = current[r, c]
        up     = current[(r - 1) % H, c]
        down   = current[(r + 1) % H, c]
        left   = current[r, (c - 1) % W]
        right  = current[r, (c + 1) % W]

        lap = up + down + left + right - 4.0 * center
        rhs = 0.2 * lap - 0.1 * tanh(center) + 0.05 * sin(center)
        next_grid[r, c] = center + dt * rhs

    current = next_grid
final_grid = current
```

### Accuracy check

Every element in both outputs must be finite and satisfy this single tolerance test.

```text
abs(got - ref) <= 1e-6 + 1e-5 * abs(ref)
```

When the reference is zero, the allowed error is `1e-6`. The reported maximum absolute and relative errors are diagnostics.

## Your first Slurm job

Run `ssh asc-lab` on your laptop to log in to `slurm-head`. Edit files there. Slurm queues requests for shared hardware. `srun` opens a shell on a compute node, `slurm-cn01` or `slurm-cn02`. Only build and benchmark there. All three nodes share your home directory.

1. Copy the shared starter once (if you do not already have `~/ws26-02-perf-challenge`):

```bash
cp -R /shared/ws26-02-perf-challenge "$HOME/"
cd ~/ws26-02-perf-challenge
```

2. Open an interactive GPU shell, load a module, and run the baseline demo:

```bash
srun --partition=gpu --gpus-per-node=1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash
module load python/3.12-sci
python3 eval.py --suite demo
exit
```

3. Check for two `PASS` lines. Edit `solution.py` with `nano solution.py`. The full suite is too slow for the unchanged starter. Once you have a faster version, use `sbatch` on the login node to run all four public tests and five timing trials in the background:

```bash
job=$(sbatch --parsable run_slurm.sh)
squeue -j "$job"
cat "slurm-$job.out"
```

`PD` means waiting, `R` means running. Check the output file again after the job leaves the queue. Cancel with `scancel "$job"`. For an interactive run, repeat step 2 with `python3 eval.py --suite public --trials 5` instead of the demo.

`module avail` lists software. `module load` selects a stack for your current shell. `run_slurm.sh` reads `modules.txt` separately. Choose `python/3.12-sci` (default) or `pytorch/2.6-cu124`. Add `gcc/13` or `cuda/12.4` if needed, one module per line. Request one GPU with `--gpus-per-node=1`, or one per task with `--ntasks=1 --gpus-per-task=1`.

## Rules and evaluation

- Use libraries such as NumPy, SciPy, Numba, PyTorch or BLAS, or write C, C++, OpenMP or CUDA for V100 `sm_70`. Check that your code runs with the listed modules and no downloads.
- **Optional build hook:** If your solution compiles native code, place the build commands in `build.sh`; `eval.py` runs `build.sh` before importing `solution.py`.
- **Integrity:** Do not modify `legacy_sim.py`, `spec.py`, or `eval.py`, hardcode input shapes, cache outputs across calls, or access private grading paths.
- We run reviewed submissions on one Tesla V100 PCIe 32 GB, 4 vCPUs and 8 GB of RAM for up to 15 minutes. We time `solve` including transfers and synchronization. Build and import time do not count.
- **Scoring.** After warming up each workload, we run three trials with fresh inputs. Each trial adds the wall times for three workloads covering attention, diffusion and repeated grid writes. The median of those three totals sets your score. Lower wins. Every output must pass, including warmups.
- **Reference runs.** Optimized CUDA (mixed precision) took **87.62 ms**, PyTorch CUDA took **559.33 ms** and NumPy took **44,301.50 ms** on the official suite. The [leaderboard](https://hkust-asc.github.io/ws26-02-perf-challenge/) marks these runs `REF`. They hold no rank. The smaller public tests measure a different workload.

## Counterexample check (`--verify-hack`)

On a compute node, try a legal input against your own code first. This example places all particles in one cell. Change `make_hack_example.py` to test your own idea within `HACK_BOUNDS` in `spec.py`. Those bounds apply only to counterexamples.

```bash
python3 make_hack_example.py
python3 eval.py --verify-hack example_hack.npz --solution solution.py
```

Exit codes: `0` means the counterexample broke the target, `1` means the target passed (`[HACK DEFENDED] Target PASSED`), and `2` means the `.npz` input violates `HACK_BOUNDS`.

## Submit a pull request

Because `slurm-head` has no `git`, copy your files to your laptop with `scp` (see [CLUSTER_GUIDE.md](CLUSTER_GUIDE.md)) and submit a Pull Request with **one flat folder** `submissions/<github-handle>/` containing:

- `submissions/<github-handle>/README.md` (brief summary of your approach and public results)
- `submissions/<github-handle>/modules.txt` (one module per line: `python/3.12-sci` or `pytorch/2.6-cu124`, plus optional `gcc/13` and/or `cuda/12.4`)
- `submissions/<github-handle>/solution.py`
- Optional: `submissions/<github-handle>/build.sh` and helper source files

Match the case of your GitHub handle. Use UTF-8 text files up to 1 MiB each, at most 64 files. Fork the repository, upload the folder to your fork, then open a PR against `hkust-asc:main`. Keep your name, HKUST email and cluster username out of the PR. The submission checker checks file layout, modules and Python syntax. It does not run your code. A maintainer reviews the PR before grading.

## Schedule and team matching

All times are Hong Kong time. December dates are in 2026 and January dates are in 2027.

| When | What to do |
| --- | --- |
| By Dec 19 | Get access and run the demo. |
| Dec 20 to 26 | Open your initial PR before Dec 27 at 00:00. Review can happen later. |
| Dec 27 to 28 | Email a valid `.npz`, target PR and explanation to `hkustascteam@gmail.com`. Authors can patch confirmed failures before Dec 29 at 00:00. We credit finders separately, without changing their times. |
| Dec 29 to Jan 3 | Tell the organizers privately if you need teammates. |
| Jan 8 | Confirm team members and advisor with the organizers. |
| Jan 10 | [ASC27 registration deadline](https://www.asc-events.net/StudentChallenge/ASC27/Register.php). |

Every genuine submission qualifies for matching, even without a ranked time. Existing teams can stay together. In each round, students looking for teammates can invite one person each, in leaderboard order. An invitation needs both students' consent. The organizers help anyone still unmatched form teams of five undergraduates with a faculty advisor.
