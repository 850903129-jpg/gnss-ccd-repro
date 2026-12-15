# T1 main-window reproduction

Delays are window-centre readings relative to each frozen onset. `—` means no qualifying alarm. The level row is a counterexample: its values are alarm delays, not validated detections.

| Window | Method | Reported | Worst delay (s) | Online available (s) | Pooled in-sample FAR |
|---|---|---:|---:|---:|---:|
| 5 s 窗 / 1 s 步 | 能量(C/N0) | 6/6 | 52.519 | 56.019 | 5.14% |
| 5 s 窗 / 1 s 步 | 电平(log|P|) | 4/6 | 2.319 | — | 5.14% |
| 5 s 窗 / 1 s 步 | 形状(E/L) | 6/6 | 67.519 | 71.019 | 5.14% |
| 5 s 窗 / 1 s 步 | CCD(z) | 5/6 | 104.019 | 107.519 | 5.14% |
| 5 s 窗 / 1 s 步 | LR | 6/6 | 94.119 | 97.619 | 5.14% |
| 5 s 窗 / 1 s 步 | OR3(能量+形状+CCD) | 6/6 | 16.519 | 20.019 | 5.14% |
| 5 s 窗 / 1 s 步 | OR_CCD+LR | 6/6 | 94.119 | 97.619 | 5.14% |
| 1 s 窗 / 0.5 s 步 | 能量(C/N0) | 6/6 | 51.519 | 52.519 | 5.00% |
| 1 s 窗 / 0.5 s 步 | 电平(log|P|) | 4/6 | 1.019 | — | 5.00% |
| 1 s 窗 / 0.5 s 步 | 形状(E/L) | 6/6 | 56.519 | 57.519 | 5.00% |
| 1 s 窗 / 0.5 s 步 | CCD(z) | 6/6 | 105.019 | 106.019 | 5.00% |
| 1 s 窗 / 0.5 s 步 | LR | 6/6 | 94.619 | 95.619 | 5.00% |
| 1 s 窗 / 0.5 s 步 | OR3(能量+形状+CCD) | 6/6 | 51.519 | 52.519 | 5.00% |
| 1 s 窗 / 0.5 s 步 | OR_CCD+LR | 6/6 | 94.619 | 95.619 | 5.00% |

The 5 s online-available value adds W/2 + stride = 3.5 s. The pooled FAR is an in-sample construction at the deployment threshold, not a held-out 5% guarantee.
