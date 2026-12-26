# FlexOnce

[![tests](https://github.com/Tipusultan199/flexonce/actions/workflows/ci.yml/badge.svg)](https://github.com/Tipusultan199/flexonce/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)

**Wear it any way. Show it once.**

A wristband that senses muscles learns a new hand sign from one example of two seconds. The sign still works after the band was taken off and put on again, for people the method has never learned from. There is no neural network in it, and nothing has to be trained on the device.

![Moving picture of the demo in three scenes: the signs are recognized after one example each; the band is turned and they are lost; the band finds its position and they are recognized again](docs/demo.gif)

*The [demo](#try-it) at real speed, with real muscle signals from Meta's public dataset. The method learned nothing from this person, who has the median accuracy of all test people. The two wears are real. The turn by five electrodes is simulated by renumbering them.*

## Results

Tested on 160 people the method had not learned from. Five signs that are in no training data (🤙 shaka, 🖖 vulcan, ✌️ peace, 🤘 horns, 👌 OK) were each taught with one example. Then the band was taken off and put on again. Guessing gives 23%.

| Right answers (95% interval) | 1 example | 5 examples |
|---|---:|---:|
| **FlexOnce** | **74.6%** (72.6 to 76.5) | **83.4%** (81.5 to 85.2) |
| Contrastive network, links muscle signals with the hand pose | 69.8% (67.8 to 71.7) | 79.6% (77.7 to 81.5) |
| Exercise network, knows the training exercises | 68.7% (66.7 to 70.7) | 78.8% (76.9 to 80.7) |
| The same signal numbers, compared directly | 67.4% (65.4 to 69.5) | 77.4% (75.2 to 79.4) |
| Matching network, links two wears | 67.3% (65.4 to 69.2) | 77.3% (75.4 to 79.1) |
| Pose network, estimates the hand pose | 51.1% (49.5 to 52.7) | 58.8% (57.0 to 60.7) |

These five comparisons were [fixed before the test](docs/ANALYSIS_PLAN.md). FlexOnce is better than each of them, by 4.8 to 23.5 points with one example (p < 0.001, corrected for five tests). The networks are my own versions of common ideas, not the published systems. They learned from the same people, practiced with small random turns of the band, and got the best of six settings.

### The steps matter more than the network

![Accuracy of the signal numbers and of four networks, each compared directly and with the FlexOnce steps](docs/results/figures/main.png)

The same networks gain 6.3 to 24.1 points when they also use the steps of FlexOnce. The best of them then reaches 76.1%. That is only 1.5 points more than FlexOnce, which has no network at all.

### The band finds its own position

![Left: the band is turned around the wrist in software. FlexOnce stays at 75%. A network trained with small turns falls to the level of guessing, a network trained with all turns stays at 63%. Right: real wears in which the band sat in the same place, half an electrode away, or further away](docs/results/figures/any_position.png)

The band learns from ordinary movement how it sits. No gesture is needed for this. It found 99.8% of 2,034 simulated turns exactly, all the way round the wrist, and 98.5% when it was also put on the wrong way round.

It also helps in real life. In 53 pairs of wears, from 21 people, the band really sat at least one electrode away from where it was the first time. There this step raises the accuracy from 49.9% to 68.5%. It is not perfect: in 4 of all 623 pairs it found a position far away, and most signs were lost.

Could a network simply learn every position? I added this question after the main test. The contrastive network was trained again with random turns all the way round, and twice as long. It then reaches 63% in every position, 11.5 points less than FlexOnce.

### Also worth knowing

- **Apple's benchmark.** Apple's [CPEP paper](https://arxiv.org/abs/2509.04699) asks how well muscle signals separate four kinds of recordings that were left out of the training, without any example from the wearer. The paper reports 53.6%. With the same protocol the contrastive network here reaches 66.2%, and 69.2% with the FlexOnce steps, which also use unlabeled movement of the wearer. FlexOnce alone reaches 55.3%. The published number is copied from the paper; its model was not run here.
- **Silent when unsure.** If it answers only when one sign is clearly ahead, it answers in 48% of the moments and is right in 90.3% of them.
- **Few people are enough.** Learned from 10 people it reaches 72.5%, from 142 people 74.6%.
- **Half the electrodes.** With 8 electrodes instead of 16 it still reaches 72.1%, with 4 it reaches 61.2%.
- **The other wrist.** Taught on one wrist and used on the other in the same session, it reaches 69.6%.
- **Small and fast.** The model has 92,160 numbers (184 kB). One decision takes 0.8 ms on one CPU core with ONNX Runtime.

### Not solved yet

- *Always listening.* At 5 false activations per hour of everyday activities it finds 24% of the signs after one example and 34% after five. That is more than each of the five comparisons, and far from enough for a product.
- *Some people.* 57 of the 160 people reach 80%. The lowest is at 42%.
- *Other days.* The two wears usually started about half an hour apart. Only two people came back on another day: 76% after 23 hours, 63% after 34 days. Two people are not a result.
- *Privacy.* The pattern of a wrist is personal. It picks the right person out of 177 in 91% of cases, so it should stay on the device.

All tables, figures and intervals: [docs/results/RESULTS.md](docs/results/RESULTS.md).

## Why this problem

Muscle signals at the wrist can control watches, glasses and computers without a camera and without a touch. Two things stand in the way of personal signs:

- **Putting the band on again.** It sits a little differently every time, and every electrode sees other muscles.
- **New signs.** A system that knows ten gestures does not know yours, and nobody wants to repeat a new one fifty times.

A fixed list of gestures also leaves people out. Someone who cannot make a pinch needs a sign of their own.

## How it works

1. **The band finds its own position.** Every wrist has a pattern around it, like a fingerprint: strong signals here, weak ones there. The band slides the pattern of today over the pattern of the first time, all the way round and once more mirrored. The best fit wins.
2. **It removes what is usual** for this wrist and this moment.
3. **It compares with experience.** From other people it has learned which differences between two muscle signals matter and which do not. This takes one matrix calculation, no training loop.
4. **One example is enough** to keep a new sign as 120 numbers.

Every decision about the method was made with 15 other people, who are in no number above. The questions, the main outcome and the statistics were [written down before the test](docs/ANALYSIS_PLAN.md). Details are in [docs/METHODS.md](docs/METHODS.md).

## The same problem in industry

This project is independent and not affiliated with any of these companies.

| Difficulty | Example from industry | Here |
|---|---|---|
| New signs without much data | Apple learns from muscle signals and hand poses together ([CPEP](https://arxiv.org/abs/2509.04699), [EMBridge](https://machinelearning.apple.com/research/embridge)) and has shown how people could add their own watch gestures with motion sensors ([CHI 2022](https://arxiv.org/abs/2203.15239)) | one example of two seconds, no training |
| The band sits differently every time | Meta trains with small random turns ([emg2pose](https://arxiv.org/abs/2412.02725)) and has a patent on a trained model that predicts the turn ([US 11,941,176](https://patents.google.com/patent/US11941176B1/en)) | the position follows from ordinary movement, also if the band is mirrored; nothing is trained for it |
| Small enough for the device | Meta distills its muscle-signal models ([2025](https://arxiv.org/abs/2507.22094)) | 184 kB; everything about the wearer is an input of the model file, never a weight |

## Try it

**The demo.** Download [docs/demo.html](docs/demo.html) and open it in a browser. It is one file and needs no server. The whole method runs in it live, in plain JavaScript. Choose other examples, turn the band, put it on the wrong way round, or switch the self-positioning off.

**In Python:**

```python
from flexonce.band import Band

band = Band.load()                     # what was learned from 178 other people
band.put_on(ordinary_movement)         # samples x 16 electrodes, 1 kHz, microvolts; 20 s or more
band.teach("peace", two_seconds)       # one example, no training
band.teach("shaka", two_other_seconds)

band.put_on(later_movement)            # put on again, turned or even the wrong way round
answer = band.recognize(two_later_seconds)
print(answer.sign, answer.similarity, answer.lead)
```

**The code, on made-up people** (about a minute, without the dataset):

```bash
git clone https://github.com/Tipusultan199/flexonce
cd flexonce
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[export,dev]"
flexonce try
pytest                                                 # all tests, a few minutes more
```

**For phones and watches.** [docs/results/flexonce.onnx](docs/results/flexonce.onnx) goes from raw signals to the 120 numbers. On a Mac, `pip install -e ".[apple]"` and `flexonce coreml` write the same model for Core ML. The automatic tests do this on a Mac and compare the numbers.

**The full study** (one GPU, about six hours), step by step in [docs/HPC.md](docs/HPC.md):

```bash
bash hpc/setup_env.sh
bash hpc/run_here.sh          # or: sbatch hpc/run.sbatch
```

## Where things are

| | |
|---|---|
| `src/flexonce/archive.py`, `prepare.py`, `dataset.py` | the needed parts of the 463 GB archive, read straight from the server |
| `signals.py`, `wear.py`, `study.py`, `metric.py` | the method: signal numbers, position, what is usual, comparison |
| `band.py`, `ondevice.py`, `export.py` | the method as an app would use it; ONNX and Core ML |
| `nets.py`, `experiment.py`, `benchmark.py` | the four networks, their training, Apple's benchmark |
| `followup.py` | three later questions: does time give the signs away, fewer electrodes, a network that learns every turn |
| `evaluate.py`, `checks.py`, `statistics.py`, `report.py` | tests per person, checks of the position, figures, `RESULTS.md` |
| `demo.py`, `demo.html` | the demo page |
| `tests/` | among others: nothing about a test person or a new sign reaches the learning |
| `docs/results/` | the results of the main run |

## Limits

People followed a video in a studio, and all hands were healthy. The signs always came in the same order, but a check found no useful trace of it: from the time alone the method gets 25.4% right, where guessing gives 25%. In 49% of the comparisons hand tracking confirmed only four of the five signs, and then only those four were used. The band is Meta's research device with 16 electrode pairs. In the recordings it sat in nearly the same way each time, so large turns are simulated. More in [docs/METHODS.md](docs/METHODS.md#limits).

## Data and licenses

The recordings are from [emg2pose](https://github.com/facebookresearch/emg2pose) by Meta. They are not part of this repository, except for a short excerpt of one person in the demo page.

| | License |
|---|---|
| Code | [MIT](LICENSE) |
| Everything learned or taken from the dataset: `src/flexonce/data/model.npz`, `docs/results/flexonce.onnx`, `docs/demo.html`, `docs/demo.gif` | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), like the dataset |
| Hand model in the demo page, from [UmeTrack](https://github.com/facebookresearch/UmeTrack) by Meta | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

To cite this project, see [CITATION.cff](CITATION.cff).

---

Author: Tipu Sultan ([website](https://tipusultan199.github.io))
