# Running the study on a GPU machine or a cluster

You need one NVIDIA GPU with about 16 GB free, 8 CPU cores, 64 GB memory, about 60 GB of disk space, and internet access. No account is needed for the dataset.

## 1. One-time setup (about 10 minutes)

```bash
bash hpc/setup_env.sh
```

This makes a Python environment in `.venv`, installs PyTorch and the other packages, and runs all tests. One of them runs the whole study on made-up data, on the GPU if there is one. At the end, `flexonce check` lists what is ready.

If `python3` is older than 3.10, load a newer one first (`module avail python`, then for example `module load python/3.11`).

## 2. Start the study

On a machine you are logged in to, including a JupyterLab terminal:

```bash
bash hpc/run_here.sh
```

It runs in the background, so you can close the browser tab. In a JupyterLab or Open OnDemand session, the study stops when the session's time runs out. Start a new session and run the same command again: it continues where it stopped.

On a SLURM cluster, from the project folder:

```bash
sbatch hpc/run.sbatch
```

If your cluster needs a partition or an account, fill in the two lines at the top of `hpc/run.sbatch`.

For a first look with 24 people, put `CONFIG=configs/quick.yaml` in front of either command.

## 3. Follow it

```bash
tail -f logs/main-*.out
```

| Stage | What happens | Time |
|---|---|---|
| 1/5 | fetches only the needed parts of the 463 GB archive (293 GB) and keeps 33 GB of them | depends on the connection: 50 minutes at 100 MB/s |
| 2/5 | signal numbers, fingerprints and windows | about 20 minutes |
| 3/5 | the closed-form method, all its checks, the model file | about 10 minutes |
| 4/5 | 128 comparison networks, three at a time | about 4 hours on an L40S |
| 4/5, afterwards | the three later questions: does time alone give the signs away, fewer electrodes, and 10 networks that learn every turn of the band | about 45 minutes |
| 5/5 | statistics, figures, tables | a minute |

After stage 3 there is already a first `results_main.zip`. It is replaced at the end.

## 4. Results

The run ends by writing `results_main.zip` in the project folder: tables, figures, `RESULTS.md`, the model, and the logs. It holds no recordings, except an excerpt of one participant for the demo page.

## If something goes wrong

| What you see | What to do |
|---|---|
| `This session ... has no GPU` | Start a new session with 1 GPU. Everything that was fetched is kept. |
| `PyTorch ... cannot use this machine's GPU` | The GPU driver is older than PyTorch expects: `TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash hpc/setup_env.sh` |
| `... recordings are missing` | Run the same command once more: finished recordings are kept. |
| `CUDA out of memory` | `WORKERS=1 bash hpc/run_here.sh` |
| `... networks failed` | Run the same command once more. If they fail again, send the last 60 lines of the log. |
| The run stopped for any other reason | Send the last 40 lines: `tail -n 40 logs/main-*.out` |

To write the tables, figures and the ZIP again from the finished work (about a minute): `.venv/bin/flexonce report`

Starting again never repeats finished work. If the settings or the code of the method changed, the earlier results folder is renamed and kept.
