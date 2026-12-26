# Methods

This page says exactly what the code does and why. The questions, the main outcome and the statistics are in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

## Data

Public dataset: *emg2pose* by Meta ([paper](https://arxiv.org/abs/2412.02725), [data and code](https://github.com/facebookresearch/emg2pose), CC BY-NC-SA 4.0). 193 people wore a wristband with 16 electrode pairs on each arm while 26 cameras tracked their hands. The band was taken off and put on again three times. The dataset calls the time between two such moments a session; for one wrist, this project calls it a **wear**.

The archive has 463 GB. `prepare.py` reads only the parts it needs, straight from the server, and stores them in a compact form (16 electrodes at 1 kHz, 20 joint angles at 50 Hz). In some recordings the wireless band lost a few milliseconds. The pieces before and after are joined; muscle signals and hand pose stay together, because the dataset stores them row by row.

| Recordings | Used for |
|---|---|
| 15 exercises for fingers, hand and wrist | learning the comparison; learning what is usual |
| free movement | learning what is usual; training the pose, contrastive and matching networks |
| two recordings with new signs | **only for testing** |
| five everyday activities (making coffee, chess, doorknobs, ...) | only for counting false activations |
| two counting exercises, 35 official validation and test people | only for the CPEP benchmark |

**The five new signs** are shaka 🤙, vulcan 🖖, peace ✌️, horns 🤘 and OK 👌. They are prompted for about 20 seconds each. `signs.py` finds the borders between them from the finger angles, and a 2-second window counts only if the tracked hand really shows the sign for at least half of it. The muscle signals play no part in this. A sixth sign, "scissors", is left out because it is "peace" with moving fingers.

## The method, step by step

### 1. Signal numbers (`signals.py`)

A Fourier transform of 64 ms, 50 times per second. For each electrode:

- signal strength in 6 frequency bands between 23 and 460 Hz;
- for the next, second and third neighbour, in 3 frequency ranges: how similar are the two signals (in step), and which of them is ahead (a quarter period apart)?

A window of 2 seconds is described by the average and the spread of these 24 numbers: 16 × 48 numbers.

### 2. The band finds its own position (`wear.py`)

Every wrist has a pattern around it: strong signals here, weak ones there, neighbours that move together. The band collects this **fingerprint** from ordinary movement: usual level, high level and spread in each frequency band, and the usual comparison with the neighbours.

When the band is put on again, the new fingerprint is slid over the first one: all the way round in steps of half an electrode, and once more mirrored, for a band worn the wrong way round. The position with the highest correlation wins. The mirrored one must be better by 0.05, because it is rare.

- No gesture is needed, and no model has to be trained for this step.
- Both arms can share one position: the dataset's bands have the same electrode order relative to the anatomy on the left and on the right.
- Electrodes without contact (in about a fifth of all wears) are recognized by their weak signal and filled from their neighbours.
- Filling, mirroring and turning together are one small matrix per wear.

### 3. Removing what is usual (`study.py`)

For every number, the average of ordinary movement in this wear is subtracted. The result is divided by its spread, mixed with a typical spread of other people (70 : 30). When the band has just been put on, the level of the earlier wear helps: after *t* seconds the new one counts *t* / (*t* + 60).

Usual movement comes from the exercises before the first new sign of the wear, about 10 minutes. If a wear has less than 3 minutes of it, all its exercises are used, also later ones. No labels are used.

### 4. A comparison learned from other people (`metric.py`)

Which differences between two moments matter, and which come from sweat, skin, force or a slightly different position? Other people answer this. Hand tracking tells when their hand made the same movement twice, in the same wear or in two different ones.

- *S*: covariance of the differences between such matched moments. This is what must be ignored.
- *T*: covariance of all moments of a hand. This is everything that happens.

The 120 directions with the largest ratio of (*T* − *S*) to *S* follow from one eigenvalue problem, in closed form. There is no training loop and no graphics card. A direction with the ratio *b* gets the weight √(*b* / (1 + *b*)), so reliable directions count more. This is a relative of linear discriminant analysis and of the methods used to verify speakers. The matrix has 92,160 numbers.

### 5. Teaching and recognizing

A window becomes a vector of 120 numbers with length 1. Teaching a sign means keeping the vector of one example, or the average of several. Recognizing means taking the sign with the largest similarity.

**Always listening.** Here a similarity alone is not enough, because some signs are close to ordinary movements. The score is the similarity to the taught sign minus the average similarity of the wearer's own most similar usual movements (the top 2%). Everyday activities are cut into blocks of 2 seconds, and a block with at least one window above the threshold is one false activation.

## The networks for comparison (`nets.py`)

Four networks share one convolutional body. They have 0.5 to 2 million weights, depending on the setting; the chosen ones have 0.5 to 1.8 million. (The comment at the top of `nets.py` gives an older estimate. The code of the study stays exactly as it ran.) They learn from the same people:

| Network | Learns to | Idea from |
|---|---|---|
| exercise network | recognize the part of the exercise | the classic way |
| pose network | estimate the hand movement | Meta's emg2pose |
| contrastive network | link a muscle window with the hand movement of the same moment | Apple's CPEP |
| matching network | link two wears when the hand did the same | this project |

They are **not** re-implementations of the published systems, which use other bodies, other training data and other tests. They show what the same data gives with the usual ways of learning.

Each network is tested in two ways. *As usual*: random turns of the ring by up to 1.4 electrodes (32°) during training, and its own vectors are compared directly. In emg2pose these turns were one electrode. *With our steps*: the ring is turned back first, and its last layer goes through steps 3 and 4.

## Three questions that came later (`followup.py`)

They were added after the results were known. They use the same people, folds and random examples. The answers are in [RESULTS.md](results/RESULTS.md).

- **Does the order give the signs away?** The signs were always shown in the same order, about 20 seconds each. If the vectors held a trace of the time within a recording, part of the accuracy would be worth nothing. A recording of free movement, which has no order, is therefore cut into four blocks of 20 seconds, and these are treated like four signs.
- **What if a network simply learns every turn?** The networks above saw only small turns, so it is no surprise that they fail when the band is turned further. The network that was best as usual on the design people was therefore trained again with random turns all the way round, and twice as long.
- **What if there are fewer electrodes?** The whole method runs again with 8 or 4 electrodes, evenly spread. The places without an electrode are filled from the remaining ones. Nothing from the removed electrodes is used, and a test replaces them by noise to make sure. Only the decision which electrodes have no contact was made with all 16. Neighbours are compared up to a distance of three places in the original ring, so 8 electrodes compare only with the next one and 4 electrodes with none. A band that was built with fewer electrodes could do better.

## Checks of the position that need no signs (`checks.py`)

- **Known turns.** A later wear is turned or mirrored in software by a known amount. Is exactly this amount found?
- **Loops.** For three real wears A, B and C, the turn from A to C must equal A to B plus B to C. Nobody knows the true turns, but wrong ones would not add up.
- **Time.** How soon after putting the band on is the position the same as at the end?
- **Privacy.** The fingerprint is personal. How often does it tell which of many people is wearing the band? This is why it should stay on the device.

## The benchmark of Apple's CPEP paper (`benchmark.py`)

Four recording types that no model was trained on, windows of 2 seconds without overlap, a linear classifier fitted with the official validation people and tested on the 20 official test people ([arXiv 2509.04699](https://arxiv.org/abs/2509.04699)). There is no example from the wearer, so this is not what FlexOnce is made for. It is reported to show where a personal example is worth more than a general model, and where it is not. Our vectors also use unlabeled ordinary movement of the same wear, which the published numbers do not.

## Related work

Finding the position of the band is not a new idea, and Meta's patent already does it without a special gesture. What is different here: nothing is trained for it, a mirrored band is found as well, and it is checked on public data with tests that need no signs.

| Work | How it deals with the position of the band |
|---|---|
| Meta's patent [US 11,941,176](https://patents.google.com/patent/US11941176B1/en) | a trained model predicts the rotation from ordinary signals |
| [Xu et al., 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7070560/) | the shift is estimated from one preset gesture |
| [Mongardi et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11991082/) | shift and reversed wearing are estimated from two calibration gestures |
| [emg2qwerty](https://github.com/facebookresearch/emg2qwerty), [SplashNet](https://arxiv.org/abs/2506.12356) | network layers that depend less on small turns, and random turns during training |
| [emg2pose](https://arxiv.org/abs/2412.02725) | random turns by one electrode during training |

Learning a new gesture from one or a few examples on a watch was shown with motion sensors by [Xu et al., CHI 2022](https://arxiv.org/abs/2203.15239). Adapting a whole network to a new user without labels is the way of [EMG-UP](https://arxiv.org/abs/2509.21589).

## On the device (`ondevice.py`, `band.py`)

The whole calculation, from raw signals to the 120 numbers, is one small model file. Everything that belongs to the wearer is an input of this file and not a weight: how the band sits, what is usual, the taught signs. So teaching a sign or putting the band on again never needs training on the device, and the model file holds nothing about the wearer.

## Limits

- **Same day.** The two wears usually started about half an hour apart, with a few minutes between them. Only two people came back on another day, and two people are no result. Nothing reliable is known about days or weeks.
- **Small real turns.** In the recordings the band sat in nearly the same way each time. Large turns are simulated in software by moving the electrodes around the ring. A real turn also changes the contact and the pressure. And the real ring is not quite closed: it has a gap between the first and the last electrode, which depends on the size of the wrist and would turn along.
- **The same order.** The signs were always recorded in the same order, each for about 20 seconds. The [shortcut check](results/RESULTS.md#shortcut-check) looked for a trace of it and found practically none: 25.4% right from the time alone, where guessing gives 25%.
- **Prompted signs.** People stood or sat among cameras and followed a video. Real use is messier.
- **Research band.** The band is Meta's research device with 16 electrode pairs. No Apple product has one.
- **Not for everyone yet.** All people have healthy hands. Whether it works after a nerve injury or a stroke is an open question.
