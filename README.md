# Eye yellowness meter (experimental)

A learning experiment, not a medical test. Everything runs in the browser and photos are not uploaded.

1. MediaPipe Face Mesh (Apache-2.0, in `mediapipe/`) finds the eye.
2. `eyemodel.js` takes the colour of the eye white, and white paper in the photo can correct for the light.
3. A small logistic model compares that colour with labelled photos.

Test: leave-one-out on 39 web images (20 yellow, 19 ordinary) got 34 right and missed 4 yellow eyes. The set is far too small for medical use.

Retrain: `npm i jpeg-js && node training/train_eye.js <folder with Normal/ and Juandice/>`. The photos are not in this repository.
