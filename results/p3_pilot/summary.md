# Pilot only · original Ojha head

Accuracy was 55.0% on 50 real and 50 generated images (stratified pair-bootstrap interval 52.0% to 58.0%). Average precision for the fake class was 0.686.

The detector flagged 0 of 50 photos as fake and missed 45 of 50 generated images. The 32-pixel control changed accuracy by -6.0 percentage points. This resampling test changes detail and interpolation together.

The decision changed on 36 of 100 images. Check the paired predictions before attributing an error to detail loss.

This preliminary run uses the published head. It cannot answer the E2 generalization question.

Each generator has ten examples. One error changes that group’s recall by ten percentage points. The examples are sampled by outcome and their scores are uncalibrated.
