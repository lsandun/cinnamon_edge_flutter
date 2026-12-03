// Run with: dart --disable-dart-dev test/research_prediction_test.dart
// Dependency-free checks for the single-model deployment and field-report metrics.

import '../lib/research_prediction.dart';

void check(bool condition, String message) {
  if (!condition) throw StateError(message);
}

void rejects(void Function() action) {
  var rejected = false;
  try {
    action();
  } catch (_) {
    rejected = true;
  }
  check(rejected, 'Invalid values must be rejected.');
}

Result sample({
  required String fingerprint,
  required String actualPrediction,
  double gate = 0.52,
}) {
  final values = switch (actualPrediction) {
    'extra_special' => <double>[0.80, 0.10, 0.05, 0.05],
    'high_quality' => <double>[0.05, 0.80, 0.05, 0.10],
    'low_quality' => <double>[0.05, 0.05, 0.80, 0.10],
    'medium_quality' => <double>[0.05, 0.10, 0.05, 0.80],
    _ => throw ArgumentError('Unknown sample class.'),
  };
  return Result(
    probs: values,
    gateThreshold: gate,
    modelVersion: 'distilled-student-test',
    modelSha256: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
    runtimePlatform: 'test',
    inferenceProvider: 'CPU',
    preprocessMs: 3,
    inferenceMs: 7,
    postprocessingMs: 1,
    totalMs: 11,
    imageFingerprint: fingerprint,
    timestamp: DateTime.utc(2026, 12, 3),
  );
}

void main() {
  check(
    kClasses.join(',') ==
        'extra_special,high_quality,low_quality,medium_quality',
    'Class order must match the ONNX export contract.',
  );

  final logits = modelProbabilities(
    [10000, 9999, 9998, 9997],
    outputsProbabilities: false,
  );
  check((logits.reduce((a, b) => a + b) - 1.0).abs() < 1e-10,
      'Softmax probabilities must sum to one.');
  check(logits.every((value) => value >= 0 && value <= 1),
      'Softmax probabilities must be in [0, 1].');

  final probabilities = [0.1, 0.2, 0.3, 0.4];
  final unchanged = modelProbabilities(
    probabilities,
    outputsProbabilities: true,
  );
  check(unchanged.toString() == probabilities.toString(),
      'Probability output must not be softmaxed a second time.');

  rejects(() => modelProbabilities(
        [double.infinity, 1, 2, 3],
        outputsProbabilities: false,
      ));
  rejects(() => modelProbabilities(
        [0.4, 0.4, 0.4, 0.4],
        outputsProbabilities: true,
      ));
  rejects(() => Result(
        probs: [0.4, 0.4, 0.4, 0.4],
        gateThreshold: 1.5,
        modelVersion: 'bad',
        modelSha256: 'bad',
        runtimePlatform: 'test',
        inferenceProvider: 'CPU',
        preprocessMs: 0,
        inferenceMs: 0,
        postprocessingMs: 0,
        totalMs: 0,
        imageFingerprint: 'bad',
      ));

  final correct = sample(
    fingerprint: 'same-image',
    actualPrediction: 'high_quality',
  );
  final wrong = Result(
    probs: [0.05, 0.10, 0.05, 0.80],
    gateThreshold: 0.52,
    modelVersion: 'distilled-student-test',
    modelSha256: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
    runtimePlatform: 'test',
    inferenceProvider: 'CPU',
    preprocessMs: 3,
    inferenceMs: 7,
    postprocessingMs: 1,
    totalMs: 11,
    imageFingerprint: 'other-image',
  );

  check(correct.label == 'high_quality', 'Top-class mapping is incorrect.');
  check(correct.accepted, 'High-confidence example should pass the gate.');
  check(wrong.accepted, 'The second sample should be accepted at this confidence.');

  final csv = correct.csvRow('tree.jpg', expertGrade: 'high_quality');
  final escapedCsv = correct.csvRow('tree,"one.jpg', expertGrade: 'high_quality');
  check(escapedCsv.contains('"tree,""one.jpg"'), 'CSV field escaping failed.');
  check(
    csv.split(',').length == Result.csvHeader.split(',').length,
    'CSV header and row column counts differ.',
  );
  check(Result.csvHeader.contains('confidence_gate_threshold'),
      'CSV must record the active confidence threshold.');

  final evaluation = ResearchEvaluation();
  evaluation.record(correct, 'high_quality');
  evaluation.record(correct, 'high_quality');
  evaluation.record(wrong, 'medium_quality');

  check(evaluation.imageCount == 2,
      'Duplicate fingerprints must be counted only once.');
  final report = evaluation.report(
    modelVersion: 'distilled-student-test',
    modelSha256: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
  );
  check(report.contains('Unique expert-labelled images: 2'),
      'Report must disclose evaluation sample size.');
  check(report.contains('Accuracy: 100.00%'),
      'Accuracy should be calculated from expert labels.');
  check(report.contains('Wilson confidence interval'),
      'Report must include an accuracy confidence interval.');
  check(report.contains('CONFUSION MATRIX'),
      'Report must contain a confusion matrix.');
  check(report.contains('specificity='),
      'Per-class report must include specificity.');
  check(report.contains('Do not claim 100% majority-vote coverage'),
      'Report must distinguish app coverage from teacher vote routing coverage.');

  final json = evaluation.jsonData(
    modelVersion: 'distilled-student-test',
    modelSha256: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
  );
  check(json['record_count'] == 2,
      'JSON report must contain unique expert-labelled records.');
  check((json['records'] as List).length == 2,
      'JSON report must export individual evaluation records.');
  check((json['full_text_report'] as String).contains('OVERALL PERFORMANCE'),
      'JSON export must embed the full text report.');

  print(
    'PASS: class order, logits/probability handling, gate validation, '
    'CSV consistency/escaping, unique-image deduplication, field metrics, '
    'Wilson interval, confusion matrix, and JSON thesis report.',
  );
}
