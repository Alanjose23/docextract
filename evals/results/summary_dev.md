# Results: dev

| run | docs | failed | total | subtotal | tax | date | merchant | merchant ANLS | address | address ANLS | line-item F1 | all fields right | $ / 1k pages | p50 s | p95 s | sent to review | accuracy on accepted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A__glm-ocr_q8_0+qwen3_4b-instruct | 10 | 0 | 90.0% | 66.7% | 0.0% | – | – | – | – | – | 63.9% | 30.0% | $8.32 | 91.3 | 132.3 | 70.0% | 66.7% |
| B__qwen3-vl_2b-instruct | 10 | 1 | 70.0% | 0.0% | 0.0% | – | – | – | – | – | 40.7% | 30.0% | $5.29 | 60.5 | 81.7 | 70.0% | 33.3% |
| C__qwen3_4b-instruct | 10 | 0 | 30.0% | 16.7% | 0.0% | – | – | – | – | – | 20.0% | 10.0% | $1.71 | 15.5 | 37.9 | 70.0% | 33.3% |

Routing: a document goes to review when a kept rule fails or at least 50% of the other runs read a different total. Failed extractions always go to review.

## Rule calibration on gold labels

A rule is kept if it fails on at most 5% of dev gold receipts.

| rule | dev gold failure rate | kept |
|---|---|---|
| missing total | 2.0% | yes |
| items != subtotal | 7.0% | no |
| subtotal + tax != total | 17.0% | no |
| unreadable date | 0.0% | yes |

![review curve](review_curve_dev.png)

Disagreements: [gallery_dev.md](gallery_dev.md)
