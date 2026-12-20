# CIFAKE (32x32, Stable Diffusion) - supplementary results (copied from run logs)

Released ProGAN weights evaluated on CIFAKE test (1000 real + 1000 fake, max_sample=1000):

| Preprocessing | AP | Real acc | Fake acc | Total acc |
|---|---|---|---|---|
| E1a: CenterCrop(224) only (zero-padding of 32x32 image) | 41.47 | 42.0 | 38.2 | 40.1 |
| E1b: Resize(224, bicubic) + CenterCrop | 37.65 | 25.2 | 46.2 | 35.7 |

Linear probe trained on CIFAKE (10,000 train images, 5 epochs, frozen backbone):
validation (2,000 held-out train images) acc 0.821, AP 0.9157 (epoch 4).
The trained weights and test-set numbers were lost (session reset), so no test-set result exists for this probe.

Note: an earlier run showed 99.75% for E1a under the same settings; it could not be reproduced
(two later runs gave 40.1%), so it is NOT used.
