# Why 55% accuracy obscures most of the mistakes

This is a pilot with the original Ojha et al. head and a fixed 0.5 threshold. The CIFAKE-trained E2 head was unavailable. This run does not measure its generalization.

| Condition | Correct photos | Detected fakes | Accuracy | AP |
|---|---:|---:|---:|---:|
| Main 224 px view | 50/50 | 5/50 | 55% | 0.686 |
| Same crop reduced to 32 px and enlarged | 30/50 | 19/50 | 49% | 0.488 |

Always predicting Real would score 50% on these 100 examples. The main detector called 95 images Real. It correctly identified five Stable Diffusion 2 samples and missed the other five, plus all 40 fakes from the other four generators. AP of 0.686 suggests some useful ranking despite very few scores exceeding the threshold. Threshold selection would require separate validation data.

## Reading the figures

[The main examples](E6.png) include two dense city scenes correctly flagged as synthetic and two generated street or building scenes classified as real. For example, the DALL-E 3 castle (r022af74ct) received a Real score above 99.9%. Subject matter alone does not separate these examples. A high model score did not ensure a correct label. There were no false positives in this condition.

[The resampling examples](E6_resolution.png) deliberately show large changes. The real museum photo r127d47e0t changed from a Real score of 99.7% to a Fake score of 99.9% after downsampling and enlargement. A generated Firefly tree changed from a Real score of 99.5% to a Fake score of 98.6%. The content stayed fixed while fine detail and interpolation changed.

Across all images, 36 decisions flipped. Resampling introduced 20 false alarms on photos, recovered 15 missed fakes and lost one previously detected fake. The net six-point reduction hides substantial movement in both directions. A plausible explanation is that the model relies on patterns affected by resampling. This experiment cannot distinguish texture loss from interpolation artifacts. A follow-up would compare interpolation kernels at fixed resolution.

Each generator contributed just ten samples. The dataset uses processed images and a small set of matched scene descriptions. Claims about individual generators or unseen data should be limited to this sample.
