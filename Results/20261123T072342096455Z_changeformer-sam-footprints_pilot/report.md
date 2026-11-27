# Directional building-footprint refinement pilot

Locally prompted SAM masks are footprint candidates. The two-date check uses a matching mask on the opposite date and RGB change evidence relative to the surrounding area. These cues can be affected by view angle, shadows, and alignment.

Smoke used 3 real labeled validation pairs plus three labeled geometric fixtures. Held-out results use 8 fixed-seed S2Looking test pairs.

| Direction | Mask | IoU | Boundary F1 | False pixels added | True pixels added |
| --- | --- | ---: | ---: | ---: | ---: |
| construction | original | 35.77% | 19.76% | 0 | 0 |
| construction | refined | 35.77% | 19.76% | 0 | 0 |
| demolition | original | 39.53% | 21.70% | 0 | 0 |
| demolition | refined | 39.53% | 21.70% | 0 | 0 |

Boundary F1 matches boundary pixels within 2 native pixels. False area added is new predicted area outside the directional change annotation. S2Looking labels supply change masks, and the geometric fixtures supply known roof layouts.

The original mask remains the screening basis. Per-pair decisions record outside-polygon counts for the original, eligible refinements, and all review proposals. Pairs without a supplied polygon use a synthetic left-half example.

## Held-out overlays

- Construction had no area-changing refinements. [Example](test/4657/construction_overlay.jpg)
- Demolition had no area-changing refinements. [Example](test/4657/demolition_overlay.jpg)
## What the review flags caught

All 21 prompted blobs on the eight held-out pairs stayed review-only. Eighteen had a plausible counterpart on the opposite date and three had ambiguous overlap. Another 24 blobs fell outside the size or per-direction prompt budget.

For the examples below, the proposed footprint was unioned with the original mask for analysis. The decision rules kept both cases out of the refined masks.

- On pair 4657, the demolition proposal would add 662 annotated change pixels and 181 false pixels. Pair-level IoU would rise by 18.54 percentage points. [Potential improvement](test/4657/demolition_overlay.jpg)
- On pair 3415, the construction proposals would add 7,844 annotated change pixels and 26,773 false pixels. Pair-level IoU would fall by 7.54 percentage points. [Potential overfill](test/3415/construction_overlay.jpg)
