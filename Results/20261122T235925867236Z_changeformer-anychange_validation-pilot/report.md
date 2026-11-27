# Date-assisted AnyChange validation

Scored **25 validation pairs**. The baseline missed **108** annotated components.

Annotated buildings are approximated by 8-connected binary label components. Matching uses one-to-one IoU ≥ 0.50. Baseline matches stay fixed.
A lower-threshold component touching an original prediction counts as a boundary extension, including when it merges regions.
The comparison tolerance is 0.20 extra false alerts per image.

| Method | Recovered | Missed recovered | Extra false alerts / image | Boundary improvements | Precision | Recall | F1 | IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0 | 0.0% | 0.00 | 0 | 70.3% | 62.8% | 66.4% | 49.7% |
| lower_0.45 | 0 | 0.0% | 1.16 | 24 | 68.1% | 64.7% | 66.3% | 49.6% |
| lower_0.40 | 0 | 0.0% | 2.32 | 23 | 65.8% | 66.5% | 66.2% | 49.4% |
| lower_0.35 | 0 | 0.0% | 3.00 | 21 | 63.5% | 68.5% | 65.9% | 49.2% |
| lower_0.30 | 0 | 0.0% | 4.20 | 18 | 61.1% | 70.4% | 65.4% | 48.6% |
| lower_0.25 | 1 | 0.9% | 5.36 | 15 | 58.5% | 72.4% | 64.7% | 47.8% |
| lower_0.20 | 2 | 1.9% | 7.76 | 11 | 55.3% | 74.7% | 63.6% | 46.6% |
| lower_0.15 | 8 | 7.4% | 9.60 | 10 | 51.4% | 77.2% | 61.7% | 44.6% |
| lower_0.10 | 9 | 8.3% | 12.24 | 9 | 46.2% | 79.9% | 58.5% | 41.4% |
| hybrid | 0 | 0.0% | 2.60 | 4 | 32.8% | 66.4% | 43.9% | 28.1% |

SAM resolved 15 prompts with its standard filters and 4 with the point-only fallback. 0 prompts produced no usable query mask.

Nearest lower-threshold point is **lower_0.40**. Its extra false alerts per image minus the hybrid rate is **-0.28**.

Strongest lower-threshold point within the comparison tolerance is **unavailable**.

**Pilot decision — inconclusive.**

Examples

- [boundary](overlays/923.jpg)
- [false alert](overlays/923.jpg)
