# Analysis plan

Written on 2026-12-25, before the new hand signs of any test person were opened. Changes after that date are listed at the end.

## What had been seen before this plan

| People of emg2pose | What was opened | Role in the study |
|---|---|---|
| 15 official validation people | everything; every choice about the method was made on them | set typical values and thresholds; never tested |
| 60 of the 158 official training people | only exercise recordings, to learn the comparison from and to check the self-registration; **their new signs were never opened** | tested, and also reported apart |
| 118 others, among them all 20 official test people | nothing, only the dataset's list of recordings | tested |

The two groups are listed in `src/flexonce/data/design_phase.txt`.

What the 15 design people showed. The numbers are the main outcome defined below, learned from the 60 people. They are design numbers, not results.

| Observation | Consequence |
|---|---|
| More detailed signal numbers helped: from 9 to 24 per electrode, 67% to 70%. More frequency ranges, more neighbours or longer averages did not help further | 24 numbers per electrode |
| Each step helped: without turning the ring back 68%, without removing the usual 68%, without repairing dead electrodes 70%, all together 71% | all steps are in the method; each is switched off once in the study |
| It hardly mattered whether matched movements came from the same wear, from other wears, or only from the names of the exercises | all matched movements are used; two of these versions are repeated in the study |
| A network that was trained to match movements, with the same steps around it, was not better | networks are the comparison, not the method |
| No signal property of the taught example predicted whether it would work later | no "please show it again" warning |
| On the four classes of the CPEP benchmark the vectors reached 49%, less than the published 54% | reported in any case |

## Main outcome

**Accuracy for five new signs with one example of 2 seconds, after the band was taken off and put on again.**

For each wrist and each ordered pair of wears in which at least four of the five signs were really shown (checked with hand tracking): one random example per sign is taken from the first wear. Every 2-second window of the signs in the other wear is given to the most similar taught sign. This is averaged over the signs, 20 random draws, the pairs of wears, and the wrists of a person. **The unit of analysis is the person.** Guessing gives 20 to 25%.

Five folds over people: whoever is tested has never been learned from. The 20 official test people are all in the first fold.

## The five main questions

Is FlexOnce better than

1. the same signal numbers compared directly (dead electrodes repaired and the usual removed as well, but the ring is not turned back and nothing is learned from other people);
2. a network that learned to recognize the training exercises;
3. a network that learned to estimate the hand pose;
4. a network that learned to link muscle signals with the hand pose (contrastive);
5. a network that learned to link two wears of the same person when the hand does the same?

The networks learn from the same people, see random turns of the ring during training, and their vectors are compared directly. For each of them the best of six settings (two kinds of input, three sizes) is chosen with the design people. Every fold is trained with two random seeds, and the accuracies of the two are averaged. Networks are never combined.

Paired differences per person, 95% bootstrap interval over people (10,000 draws), p from 20,000 random sign flips, Holm correction for five tests. The answer is "yes" if the corrected p is below 0.05 and the difference is positive, "no, it was worse" if it is below 0.05 and negative, otherwise "no clear difference". All five answers are reported, whatever they are.

## Everything else is descriptive

Shown with intervals and without claims of significance:

- 2, 3 and 5 examples; testing in the same wear;
- each step of the method switched off;
- the band put on in any of 16 positions, and the wrong way round (simulated in software);
- the position and the usual level known only from the first 10 to 300 seconds of a wear;
- taught on one wrist, used on the other;
- learned from 10, 20, 40 or 80 people;
- staying silent when unsure: the lead that is needed is set on the design people;
- always listening during everyday activities, with 2 and 10 false activations per hour allowed: thresholds are set on the design people, the real rate on the test people is reported next to them;
- the four networks with our steps around them;
- self-registration without any sign: known turns, three-wear loops, time needed, and how well the fingerprint tells people apart (a privacy question);
- the four recording types of Apple's CPEP benchmark, with the paper's train, tuning and test people.

## What would change the conclusions

- If the 118 people whose signals were never opened do clearly worse than the 60, the lower number is the one to quote.
- If known turns are found in fewer than 90% of the cases, "any position" is not claimed.
- "Any position" is always marked as simulated: in the real recordings the band sat only slightly differently each time.

## Changes after this date

The study ran on 2026-12-25 as planned. The five main questions, the main outcome, the people and the statistics were not changed.

Added on the same day, **after the results had been seen**. All of it is descriptive. Calculated from the same raw results:

- the accuracy split by how far apart the band really sat in the two wears, and by electrodes without contact. The plan had only simulated turns and the average over all wears, in which the band mostly sat in the same place;
- what our steps add to each network, and the results of the two random starting points apart;
- the methods at the same rate of false activations;
- left and right wrists apart;
- the only two people who put the band on again on another day, as single cases;
- whether signs from the same recording are mixed up more often than signs from different recordings.

Calculated anew, with the same people, folds and random examples:

- a network that saw random turns all the way round during training, because those of the study saw only small ones. It is the network that was best as usual on the design people, trained twice as long;
- the whole method with only 8 or 4 of the 16 electrodes;
- a check whether the time within a recording gives the signs away, because they were always shown in the same order.
