# FlexOnce

**Wear it any way. Show it once.**

A wristband that senses muscles learns a new hand sign from one example of two seconds. The sign still works after the band was taken off and put on again.

> The main study has not run yet. The questions and the statistics are fixed in [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md).

## The problem

Muscle signals at the wrist can control watches, glasses and computers without a camera and without a touch. Two things stand in the way of personal hand signs:

- **Putting the band on again.** Every time it sits a little differently, and every electrode sees other muscles.
- **New signs.** A system that knows ten gestures does not know yours, and nobody wants to repeat a new one fifty times.

## The idea

1. **The band finds its own position.** Every wrist has a pattern around it, like a fingerprint. The band learns it from ordinary movement and slides it over the pattern of the last time. This also works if the band is upside down or the wrong way round. No gesture and no trained model are needed.
2. **It removes what is usual** for this wrist and this moment.
3. **It compares with experience.** From other people it has learned which differences between two muscle signals matter and which do not. This takes one matrix calculation, no training loop.
4. **One example is enough** to keep a new sign as 120 numbers.

Details are in [docs/METHODS.md](docs/METHODS.md).

## Try it

On made-up people, without the dataset, in about a minute:

```bash
git clone https://github.com/Tipusultan199/flexonce
cd flexonce
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
flexonce try
pytest
```

The full study (one GPU), step by step in [docs/HPC.md](docs/HPC.md):

```bash
bash hpc/setup_env.sh
bash hpc/run_here.sh          # or: sbatch hpc/run.sbatch
```

## Data and license

The study uses [emg2pose](https://github.com/facebookresearch/emg2pose) by Meta (CC BY-NC-SA 4.0). The recordings are not part of this repository. The code is under the MIT license. Files that are learned from the dataset (the model) are under CC BY-NC-SA 4.0, like the dataset. This project is independent and not affiliated with Meta or Apple.

---

Author: Tipu Sultan ([website](https://tipusultan199.github.io))
