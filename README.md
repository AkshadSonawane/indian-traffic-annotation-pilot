# Indian Traffic Annotation Pilot

A small self-run pilot on annotation quality for Indian traffic-camera images.
I labelled images without looking at the reference, compared my boxes with the
UVH-26 consensus (majority voting) labels, and turned the differences into
labelling guidelines.

## Method
- Data: validation images from UVH-26, 14 vehicle classes
- Tool: CVAT, 2-D rectangles
- Matching: one-to-one, IoU >= 0.5; class checked on matched boxes
- Batch A: labelled before writing guidelines
- Batch B: different images, labelled using [the guidelines](guidelines.md)

## Results

| Metric | Batch A | Batch B |
|---|---|---|
| Images | 8 | TODO |
| My boxes / reference boxes / matched | 173 / 119 / 95 | TODO |
| Precision | 54.9% | TODO |
| Recall | 79.8% | TODO |
| Class agreement on matched boxes | 83.2% | TODO |
| Minutes per 100 boxes (approx.) | 86.7 | TODO |

## What I found in batch A
- The reference includes the rider in two-wheeler boxes; I often boxed only the bike.
- I labelled handcarts; the reference left the ones I checked unlabelled. In a real
  project I would ask the team to decide this, perhaps with a separate class.
- Many of my extra boxes were tiny, distant two-wheelers.
- Some of my boxes were loose or badly placed.
- I used SUV where the reference did not (7 of 16 class mismatches).
- Some clearly visible vehicles appear to be missing from the reference.

Green: reference box I missed. Red: my box with no match. Grey: matched.

![Riders and handcarts](examples/812562.png)
![Vehicle behind leaves](examples/520637.png)

## Limits
- One annotator and very few images, so differences are only indicative.
- Batches use different images, and practice alone may improve batch B.
- Some guidelines follow the reference's conventions; agreement is not the same as correctness.

## Credits
- Images and reference labels: [UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26)
  by AIM@IISc, CC BY 4.0. Example images have boxes drawn on them.
- The scripts and the analysis were prepared with help from an AI assistant (Claude).
