# CinnaGrade AI — single-model edge deployment and research evaluation

## Current deployment direction

The Flutter application is designed to run **one four-class ONNX classifier** for both Single Tree Scan and Batch Analysis. The research notebook separately trains and evaluates the multi-model teacher pipeline (YOLOv8s plus three High/Medium experts using a 2-out-of-3 vote) and distils its decisions into a single YOLOv8s student model for deployment.

The single-model deployment filename is:

`frozen_yolov8s_fp32_384.onnx`

The ONNX file and the matching `deployment_manifest.json` must always be copied together. The manifest binds the model SHA-256 to its tensor names, tensor shapes, probability/logit type, class order, preprocessing, and the student confidence-gate threshold. The loader verifies these settings rather than guessing them.

**Important:** until the final distilled Student ONNX is exported from Colab and copied into this repository, the current bundled ONNX file remains in place as a compatibility fallback. It is not silently relabelled as the distilled model.

## Research teacher and 100% rejection coverage

The multi-model research pipeline sends YOLO predictions to the recovery experts only when:

- the YOLO top-1 class is High Quality or Medium Quality; and
- the YOLO maximum class probability is below the confidence threshold frozen from Validation data.

Every image that enters that rejected High/Medium subset is passed to all three experts and receives a 2-out-of-3 High/Medium decision. Therefore **automatic vote coverage is 100% conditional on being in that routed rejected subset** (unless a runtime/inference error is recorded). This does **not** mean 100% coverage of the full dataset, and it does not mean 100% accuracy. The decision can still be wrong.

The single-model Flutter deployment does not execute the three experts or claim their 100% conditional routing coverage. It applies the Student model's own Validation-selected confidence gate and flags lower-confidence predictions for human review.

## Flutter application behavior

- One ONNX Runtime session is loaded and shared by Single Tree Scan and Batch Analysis.
- The output class order is `extra_special, high_quality, low_quality, medium_quality`.
- The app reads input/output tensor names, input/output shapes, output type, preprocessing and confidence threshold from `assets/models/deployment_manifest.json`.
- No Extra Special log-bias is applied. The previous 0.6 bias and its UI switch are removed.
- The Student export declares four normalized class probabilities. The app also supports a logits output when a manifest explicitly declares `output_type: logits`.
- The confidence gate is not treated as accuracy. Accuracy is calculated only from images for which a human expert grade has been entered.

### Report and share options

The Research Evaluation panel keeps one latest record per unique image SHA-256 fingerprint when an expert grade has been entered. It can display and export:

- overall accuracy and Wilson 95% confidence interval;
- balanced accuracy, macro precision, macro recall, macro F1, and weighted F1;
- multiclass Matthews correlation coefficient and Cohen's kappa;
- confidence-gate coverage, accepted-subset accuracy, and flagged-subset accuracy;
- per-class support, precision, recall, F1, specificity, TP, FP, FN, and TN;
- a four-class confusion matrix (rows are expert/actual labels; columns are model predictions);
- model version, model SHA-256, confidence threshold, image fingerprints, and inference timing.

**Export Thesis Pack** shares three files: a detailed field-evaluation TXT report, a JSON report with the full text and individual expert-labelled records, and the prediction CSV. These are descriptive app/field observations; they do not replace the controlled, untouched Test-set results created by the Colab notebook.

## Install the distilled Student model after Colab export

When the app-ready Colab notebook finishes successfully, it writes:

- `edge/distilled_single_model/frozen_yolov8s_fp32_384.onnx`
- `edge/distilled_single_model/deployment_manifest.json`

Copy both files into this Flutter repository's `assets/models/` directory, replacing the existing model and manifest as a pair. Do not copy the ONNX file without the generated manifest, and do not retain an old SHA-256 or old calibration value.

The manifest's confidence threshold is selected using Student predictions and Validation labels **after** distillation. If the predeclared Validation target cannot be achieved, the notebook writes its explicitly marked fallback threshold and records that the target was not met. The Test split is not used for this threshold selection.

## Build and verify on the target phone

From PowerShell in the project checkout:

```powershell
flutter clean
flutter pub get
flutter analyze
dart --disable-dart-dev test/research_prediction_test.dart
flutter build apk --release
```

The APK is expected at `build\app\outputs\flutter-apk\app-release.apk`.

Install and test the APK on the Huawei Y7a. Confirm model load, camera/gallery scan, four displayed class probabilities, batch scan, CSV export, TXT/JSON report sharing, airplane-mode inference, device memory use, and real inference latency. Do not use Colab CPU timings as phone latency.

## Validation limitation

The app's Lanczos-3 resize follows the notebook's RGB letterbox geometry and PIL-style Lanczos filter. Cross-language pixel/probability parity must still be measured using shared reference-image fixtures and the exported ONNX model. The app-side static changes and manifest contract alone do not prove Android APK compatibility, model accuracy, or phone latency. A real Flutter build and Huawei Y7a test are still required.
