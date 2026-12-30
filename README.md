# Indian Traffic Annotation Pilot

I wanted to understand what makes annotating Indian traffic difficult before
applying to work on it. So I labelled traffic-camera images myself, compared my
boxes with a published reference, wrote rules from my mistakes and tried those
rules on a new set of images.

**In short:** on the second set, precision against the reference went from
54.9% to 78.7%. This is a very small test, so I treat it as a hint, not proof.

## What I did
1. Took validation images from [UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26) (14 vehicle classes).
2. Labelled 8 images (batch A) in CVAT without seeing the reference.
3. Compared the two and looked at the images where we disagreed.
4. Wrote [labelling guidelines](guidelines.md).
5. Labelled 8 different images (batch B) using them.

A box counts as matched if it overlaps a reference box with IoU of at least 0.5.

## Results

| Metric | Batch A | Batch B |
|---|---|---|
| My boxes / reference boxes / matched | 173 / 119 / 95 | 94 / 89 / 74 |
| Precision (my boxes that matched) | 54.9% | 78.7% |
| Recall (reference boxes I found) | 79.8% | 83.1% |
| Class agreement on matched boxes | 83.2% | 86.5% |
| Minutes per 100 boxes (approx.) | 86.7 | 63.8 |

## What I learned

**Box conventions matter as much as careful drawing.** The reference draws one
box around a two-wheeler *and its rider*. I often boxed only the bike, so the
same vehicle counted as both a miss and an extra box.

![Riders and handcarts](examples/812562.png)

*Green: reference box I missed. Red: my box with no match. Grey: matched.*

**"What should be labelled?" needs a written answer.** I labelled handcarts and
very distant two-wheelers; the reference mostly did not, in the images I checked.
I skip handcarts now to stay consistent, but they do affect traffic. I would
raise this with the team, maybe as a separate class.

**Cars raised two different problems.** I labelled some cars that the reference
had not labelled. We also disagreed on the type of some cars both of us boxed:
in batch B, 6 of the 10 class mismatches were reference Hatchbacks that I called
SUV, MUV or Sedan. From a high camera angle these are easy to confuse, so picture
examples for each class would help more than text definitions.

I checked the 10 batch B mismatches by eye. At least one reference label looks
clearly wrong (a Kia Seltos, a compact SUV, marked MUV). In one I was wrong: a
goods van that I called a Tempo-traveller and the reference called LCV. Several
are too small or hidden to judge.

**The reference is not always right.** I found vehicles with no reference box,
and reference boxes that look misplaced. So these scores measure agreement, not
correctness.

![Vehicle behind leaves](examples/520637.png)
![Two-wheelers behind a railing](examples/reference_missing.png)
![A reference box that looks misplaced](examples/reference_misplaced.png)

## Limits
- One annotator, 16 images.
- The two batches are different images, and batch B had fewer vehicles per image.
- I also had more practice by batch B, so the change cannot be credited to the guidelines alone.
- Some rules simply follow the reference's conventions.

## What I would do next
- Label the same images twice, or with a second person, to measure consistency.
- Add picture examples for the confusing classes and occlusion cases.
- Test whether model pre-labels save time without letting errors through.

## Credits
- Images and reference labels: UVH-26 by AIM@IISc, CC BY 4.0. Boxes are drawn on the example images.
- I did the labelling. I used an AI assistant (Claude) to write the comparison
  script and to help with the analysis, guidelines and this write-up.
