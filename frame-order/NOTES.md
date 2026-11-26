# Notes

## Approach
Consecutive frames look alike, so the original order is close to the shortest path through
all frames, where "distance" means how different two frames look.

1. Decode each PNG and shrink it to two small signatures (32x32 RGB and 8x8 RGB).
2. Distance = RMS difference of the fine signatures + RMS difference of the coarse ones.
   The coarse part is steady under noise and small shifts, the fine part separates
   near-identical frames.
3. Solve an open travelling-salesman path: greedy edge matching on nearest neighbours,
   fragments chained together, then 2-opt and Or-opt (segments of 1 to 3, either
   direction) until nothing improves. The open path is solved as a closed tour with a
   dummy node at distance 0 from every frame.
4. Pick the direction (see below) and print the names.

Everything is numpy and Pillow, no network, no GPU. Frames are decoded in parallel.

## Tested on
Synthetic videos with a known answer (`tools/make_test.py`, `tools/score.py`), plus the
`digits` example, which comes out 1 to 5.

| video | result (neighbours correct, either direction) |
|---|---|
| bouncing balls, noise, 300 / 3,000 / 8,000 frames | 100% |
| Mandelbrot zoom | 100% |
| 3 different scenes back to back | about 89% |
| fade in and out, noise | about 82% |
| almost-still scene, small object, noise | about 69% |

8,000 frames take about 22 s and 1.5 GB.

## Where it still goes wrong
- **Direction.** A shortest path is the same forwards and backwards, so the video can come
  out reversed. I only use one weak cue: if one end of the path is much darker than the
  other, I assume the dark end is the start (a fade-in). Otherwise it is a coin flip. I
  tried a video codec sharpness cue, but it gave the wrong sign on my test encodes, so I
  dropped it. This is the biggest weakness.
- **Scene cuts.** The path joins scenes by whatever looks closest, so the scene order and
  the direction of each scene can be wrong.
- **Near-identical frames** (still shots, black frames in a fade): the only difference is
  noise, so the order within them is a guess. On my tests the path found was shorter than
  the true order under my distance, so that is the distance's limit, not the solver's.
- **Repeats.** If a video loops or shows the same view twice, the path can jump between them.
- Not tested on real footage or on frames much larger than 320x240; I could not run Docker
  where I wrote this, so the Dockerfile is untested.
