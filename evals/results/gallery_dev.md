# Receipts where the pipelines disagree (dev)

## cord-dev-008

<img src="../datasets/images/cord-dev-008.jpg" width="320" alt="receipt cord-dev-008">

Gold: total `11,700`, subtotal `11,700`, tax `None`, date `None`, merchant `None`

| run | total | subtotal | tax | date | merchant | items | error |
|---|---|---|---|---|---|---|---|
| A__glm-ocr_q8_0+qwen3_4b-instruct | 11,700 | 11,700 | None | None | None | 7 |  |
| B__qwen3-vl_2b-instruct | None | None | None | None | Dinamik | 0 |  |
| C__qwen3_4b-instruct | None | None | None | None | None | 9 |  |

## cord-dev-002

<img src="../datasets/images/cord-dev-002.jpg" width="320" alt="receipt cord-dev-002">

Gold: total `20,000`, subtotal `18,181`, tax `1,818`, date `None`, merchant `None`

| run | total | subtotal | tax | date | merchant | items | error |
|---|---|---|---|---|---|---|---|
| A__glm-ocr_q8_0+qwen3_4b-instruct | 20,000 | 18,181 | None | None | None | 2 |  |
| B__qwen3-vl_2b-instruct | 20,000 | None | 10% | None | None | 1 |  |
| C__qwen3_4b-instruct | None | None | None | None | None | 8 |  |

## cord-dev-007

<img src="../datasets/images/cord-dev-007.jpg" width="320" alt="receipt cord-dev-007">

Gold: total `59,500`, subtotal `63,636`, tax `5,409`, date `None`, merchant `None`

| run | total | subtotal | tax | date | merchant | items | error |
|---|---|---|---|---|---|---|---|
| A__glm-ocr_q8_0+qwen3_4b-instruct | 59,500 | 63,636 | None | None | None | 3 |  |
| B__qwen3-vl_2b-instruct | None | None | None | None | None | 2 |  |
| C__qwen3_4b-instruct | None | None | None | None | None | 1 |  |

## cord-dev-006

<img src="../datasets/images/cord-dev-006.jpg" width="320" alt="receipt cord-dev-006">

Gold: total `123,000`, subtotal `None`, tax `None`, date `None`, merchant `None`

| run | total | subtotal | tax | date | merchant | items | error |
|---|---|---|---|---|---|---|---|
| A__glm-ocr_q8_0+qwen3_4b-instruct | None | None | None | None | None | 3 |  |
| B__qwen3-vl_2b-instruct | 123,000 | None | None | None | None | 3 |  |
| C__qwen3_4b-instruct | None | None | None | None | None | 3 |  |

## cord-dev-005

<img src="../datasets/images/cord-dev-005.jpg" width="320" alt="receipt cord-dev-005">

Gold: total `8,000`, subtotal `7,273`, tax `727`, date `None`, merchant `None`

| run | total | subtotal | tax | date | merchant | items | error |
|---|---|---|---|---|---|---|---|
| A__glm-ocr_q8_0+qwen3_4b-instruct | 8,000 | None | None | None | None | 1 |  |
| B__qwen3-vl_2b-instruct | 8,000 | None | None | None | None | 4 |  |
| C__qwen3_4b-instruct | None | None | None | None | None | 0 |  |
