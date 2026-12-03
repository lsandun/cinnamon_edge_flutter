import 'dart:convert' show utf8, jsonDecode, JsonEncoder;
import 'dart:io' show File, Directory;
import 'dart:math' as math;
import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';
import 'research_prediction.dart';
export 'research_prediction.dart';
import 'widgets/scan_animation.dart';
import 'widgets/bulk_analysis_view.dart';

const Map<String, String> kClassDisplayNames = {
  'extra_special': 'Extra Special (Alba / C5)',
  'high_quality': 'High Quality (C5 / M5)',
  'medium_quality': 'Medium Quality (M4 / H1)',
  'low_quality': 'Low Quality (H2 / Quillings)',
};

const String kInputName = 'images';
const String kModelAssetPath = 'assets/models/frozen_yolov8s_fp32_384.onnx';

class EdgeEngine {
  String modelVersion = 'unidentified';
  String modelSha256 = '';
  String inputName = 'images';
  String outputName = 'probabilities';
  int modelInputWidth = 384;
  int modelInputHeight = 384;
  int paddingValue = 128;
  double inputDivisor = 255.0;
  String resizeInterpolation = 'cubic';
  bool outputsProbabilities = true;
  double confidenceGateThreshold = 0.52;

  OnnxRuntime? _runtimeInstance;
  OnnxRuntime get _runtime => _runtimeInstance ??= OnnxRuntime();
  OrtSession? _session;
  bool _modelAssetChecked = false;
  bool _modelAssetExists = false;

  bool get isLoaded => _session != null;

  Future<bool> checkModelExists() async {
    if (_modelAssetChecked) return _modelAssetExists;
    try {
      final manifest = await AssetManifest.loadFromAssetBundle(rootBundle);
      _modelAssetExists = manifest.listAssets().contains(kModelAssetPath);
    } catch (_) {
      try {
        await rootBundle.load(kModelAssetPath);
        _modelAssetExists = true;
      } catch (_) {
        _modelAssetExists = false;
      }
    }
    _modelAssetChecked = true;
    return _modelAssetExists;
  }

  Future<void> load() async {
    if (_session != null) return;
    final exists = await checkModelExists();
    if (!exists) {
      throw Exception(
        'ONNX Model not found in assets ($kModelAssetPath). '
        'Please ensure "frozen_yolov8s_fp32_384.onnx" is present in "assets/models/".',
      );
    }
    final bytes = await rootBundle.load(kModelAssetPath);
    modelSha256 = sha256
        .convert(bytes.buffer.asUint8List(bytes.offsetInBytes, bytes.lengthInBytes))
        .toString();

    // The deployment manifest is the contract between the trained ONNX model
    // and Flutter. Never guess class order, tensor names, or preprocessing.
    final manifest = jsonDecode(
      await rootBundle.loadString('assets/models/deployment_manifest.json'),
    ) as Map<String, dynamic>;

    if (manifest['model_sha256'] != modelSha256) {
      throw StateError(
        'Deployment manifest SHA-256 does not match the bundled ONNX model.',
      );
    }

    final manifestClasses = (manifest['class_order'] as List<dynamic>)
        .map((value) => value.toString())
        .toList();
    if (manifestClasses.length != kClasses.length ||
        manifestClasses.asMap().entries.any(
          (entry) => entry.value != kClasses[entry.key],
        )) {
      throw StateError(
        'ONNX class order differs from Flutter kClasses. '
        'Expected: ${kClasses.join(", ")}; received: ${manifestClasses.join(", ")}',
      );
    }

    inputName = manifest['input_name']?.toString() ?? '';
    outputName = manifest['output_name']?.toString() ?? '';
    if (inputName.isEmpty || outputName.isEmpty) {
      throw StateError('Manifest must declare input_name and output_name.');
    }

    final inputShape = (manifest['input_shape'] as List<dynamic>)
        .map((value) => value is num ? value.toInt() : -1)
        .toList();
    if (inputShape.length != 4 ||
        inputShape[0] != 1 ||
        inputShape[1] != 3 ||
        inputShape[2] <= 0 ||
        inputShape[3] <= 0) {
      throw StateError(
        'Expected a fixed [1, 3, height, width] model input shape.',
      );
    }
    modelInputHeight = inputShape[2];
    modelInputWidth = inputShape[3];

    final outputShape = (manifest['output_shape'] as List<dynamic>)
        .map((value) => value is num ? value.toInt() : -1)
        .toList();
    if (outputShape.length != 2 ||
        outputShape[0] != 1 ||
        outputShape[1] != kClasses.length) {
      throw StateError('Expected ONNX output shape [1, 4].');
    }

    modelVersion = manifest['model_version']?.toString() ?? 'unidentified';
    final gateValue = manifest['confidence_gate_threshold'];
    if (gateValue is num &&
        gateValue.isFinite &&
        gateValue >= 0.0 &&
        gateValue <= 1.0) {
      confidenceGateThreshold = gateValue.toDouble();
    } else {
      confidenceGateThreshold = 0.52;
    }
    final outputType = manifest['output_type']?.toString();
    outputsProbabilities = outputType == 'probabilities';
    if (!outputsProbabilities && outputType != 'logits') {
      throw StateError('Manifest output_type must be probabilities or logits.');
    }

    // Older bundled models did not declare preprocessing explicitly.
    // Their previous cubic path remains supported until the new student model
    // and its matching manifest are installed together.
    final preprocessing = manifest['preprocessing'];
    if (preprocessing is Map) {
      if (preprocessing['color_space'] != 'RGB' ||
          preprocessing['layout'] != 'NCHW' ||
          preprocessing['normalization'] != 'divide_by_255' ||
          preprocessing['resize'] != 'letterbox') {
        throw StateError('Unsupported preprocessing contract in deployment manifest.');
      }
      final interpolation = preprocessing['interpolation']?.toString();
      if (interpolation != 'lanczos3' && interpolation != 'cubic') {
        throw StateError('Unsupported resize interpolation: $interpolation');
      }
      resizeInterpolation = interpolation!;
      final pad = preprocessing['padding_value'];
      if (pad is! num || pad < 0 || pad > 255) {
        throw StateError('Invalid letterbox padding value.');
      }
      paddingValue = pad.toInt();
      inputDivisor = 255.0;
    } else {
      resizeInterpolation = 'cubic';
      paddingValue = 128;
      inputDivisor = 255.0;
    }

    final options = OrtSessionOptions(
      providers: [kIsWeb ? OrtProvider.WEB_ASSEMBLY : OrtProvider.CPU],
    );
    // Flutter Web serves declared assets under an additional assets/ prefix.
    final session = kIsWeb
        ? await _runtime.createSession('assets/$kModelAssetPath', options: options)
        : await _runtime.createSessionFromAsset(kModelAssetPath, options: options);

    if (session.inputNames.length != 1 ||
        session.inputNames.single != inputName ||
        session.outputNames.length != 1 ||
        session.outputNames.single != outputName) {
      await session.close();
      throw StateError(
        'ONNX tensor names do not match deployment_manifest.json. '
        'Expected input=$inputName, output=$outputName; '
        'received inputs=${session.inputNames}, outputs=${session.outputNames}.',
      );
    }
    _session = session;
  }

  double _sinc(double value) {
    if (value.abs() < 1e-8) return 1.0;
    final x = math.pi * value;
    return math.sin(x) / x;
  }

  List<List<(int, double)>> _resampleContributions(
    int sourceLength,
    int destinationLength,
  ) {
    final scale = sourceLength / destinationLength;
    final filterScale = math.max(1.0, scale);
    final support = 3.0 * filterScale;
    final contributions = <List<(int, double)>>[];

    for (var destination = 0; destination < destinationLength; destination++) {
      final center = (destination + 0.5) * scale;
      final int left = math.max(0, (center - support).floor()).toInt();
      final int right = math.min(sourceLength, (center + support).ceil()).toInt();
      final items = <(int, double)>[];
      var weightSum = 0.0;

      for (var source = left; source < right; source++) {
        final distance = (source + 0.5 - center) / filterScale;
        final weight = _sinc(distance) * _sinc(distance / 3.0);
        if (weight != 0.0) {
          items.add((source, weight));
          weightSum += weight;
        }
      }

      if (weightSum.abs() < 1e-12) {
        items
          ..clear()
          ..add((center.floor().clamp(0, sourceLength - 1).toInt(), 1.0));
      } else {
        for (var index = 0; index < items.length; index++) {
          final item = items[index];
          items[index] = (item.$1, item.$2 / weightSum);
        }
      }
      contributions.add(items);
    }
    return contributions;
  }

  /// Separable Lanczos-3 resize used by the Colab/PIL student-model pipeline.
  img.Image _resizeLanczos3(img.Image source, int width, int height) {
    if (source.width == width && source.height == height) return source;

    final horizontalWeights = _resampleContributions(source.width, width);
    final verticalWeights = _resampleContributions(source.height, height);
    final horizontal = Float32List(width * source.height * 3);

    for (var y = 0; y < source.height; y++) {
      for (var x = 0; x < width; x++) {
        var red = 0.0;
        var green = 0.0;
        var blue = 0.0;
        for (final contribution in horizontalWeights[x]) {
          final pixel = source.getPixel(contribution.$1, y);
          red += pixel.r.toDouble() * contribution.$2;
          green += pixel.g.toDouble() * contribution.$2;
          blue += pixel.b.toDouble() * contribution.$2;
        }
        final offset = (y * width + x) * 3;
        horizontal[offset] = red;
        horizontal[offset + 1] = green;
        horizontal[offset + 2] = blue;
      }
    }

    final resized = img.Image(width: width, height: height);
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        var red = 0.0;
        var green = 0.0;
        var blue = 0.0;
        for (final contribution in verticalWeights[y]) {
          final offset = (contribution.$1 * width + x) * 3;
          red += horizontal[offset] * contribution.$2;
          green += horizontal[offset + 1] * contribution.$2;
          blue += horizontal[offset + 2] * contribution.$2;
        }
        resized.setPixel(
          x,
          y,
          img.ColorRgb8(
            red.round().clamp(0, 255).toInt(),
            green.round().clamp(0, 255).toInt(),
            blue.round().clamp(0, 255).toInt(),
          ),
        );
      }
    }
    return resized;
  }

  Float32List _tensor(img.Image source) {
    // Preserve EXIF orientation and use the exact model-declared geometry.
    final oriented = img.bakeOrientation(source);
    final ratio = math.min(
      modelInputWidth / oriented.width,
      modelInputHeight / oriented.height,
    );
    final int resizedWidth = math.max(1, (oriented.width * ratio).round()).toInt();
    final int resizedHeight = math.max(1, (oriented.height * ratio).round()).toInt();

    final resized = resizeInterpolation == 'lanczos3'
        ? _resizeLanczos3(oriented, resizedWidth, resizedHeight)
        : img.copyResize(
            oriented,
            width: resizedWidth,
            height: resizedHeight,
            interpolation: img.Interpolation.cubic,
          );

    final canvas = img.Image(width: modelInputWidth, height: modelInputHeight);
    img.fill(
      canvas,
      color: img.ColorRgb8(paddingValue, paddingValue, paddingValue),
    );
    img.compositeImage(
      canvas,
      resized,
      dstX: (modelInputWidth - resizedWidth) ~/ 2,
      dstY: (modelInputHeight - resizedHeight) ~/ 2,
    );

    final planeSize = modelInputWidth * modelInputHeight;
    final output = Float32List(3 * planeSize);
    for (var y = 0; y < modelInputHeight; y++) {
      for (var x = 0; x < modelInputWidth; x++) {
        final pixel = canvas.getPixel(x, y);
        final index = y * modelInputWidth + x;
        output[index] = pixel.r / inputDivisor;
        output[planeSize + index] = pixel.g / inputDivisor;
        output[2 * planeSize + index] = pixel.b / inputDivisor;
      }
    }
    return output;
  }

  Future<Result> predict(
    String path, {
    Uint8List? imageBytes,
  }) async {
    if (_session == null) {
      await load();
    }
    if (_session == null) {
      throw StateError(
        'ONNX Session is not initialized. Model must be loaded before running inference.',
      );
    }

    final totalTimer = Stopwatch()..start();
    final prepTimer = Stopwatch()..start();

    final Uint8List bytes;
    if (imageBytes != null && imageBytes.isNotEmpty) {
      bytes = imageBytes;
    } else if (!kIsWeb) {
      bytes = await File(path).readAsBytes();
    } else {
      throw StateError('Image bytes required for Web inference.');
    }

    // Keep the full SHA-256 image identity for deduplicated research evaluation
    final fingerprint = sha256.convert(bytes).toString();

    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw StateError('Image could not be decoded. Ensure it is a valid JPEG/PNG.');
    }

    final nchw = _tensor(decoded);
    final prepMs = prepTimer.elapsedMilliseconds;

    final ortInput = await OrtValue.fromList(
      nchw.toList(),
      [1, 3, modelInputHeight, modelInputWidth],
    );
    final inferTimer = Stopwatch()..start();

    Map<String, OrtValue>? output;
    try {
      output = await _session!.run({kInputName: ortInput});
      if (output.values.isEmpty) {
        throw StateError('ONNX model returned empty output tensor.');
      }
      final tensor = output[outputName];
      if (tensor == null ||
          tensor.shape.length != 2 ||
          tensor.shape[0] != 1 ||
          tensor.shape[1] != kClasses.length) {
        throw StateError(
          'Expected model output $outputName with shape [1, 4].',
        );
      }
      final raw = await tensor.asList();
      inferTimer.stop();
      final postTimer = Stopwatch()..start();
      final values = _flatten(raw);
      if (values.length != 4) {
        throw StateError(
          'Unexpected ONNX output shape: received ${values.length} values (expected 4).',
        );
      }

      // The checked deployment graph ends in Softmax. Preserve its original
      // probabilities; the old experiment's temperature must not be reused.
      final probabilities = modelProbabilities(
        values,
        outputsProbabilities: outputsProbabilities,
      );
      postTimer.stop();
      totalTimer.stop();
      return Result(
        probs: probabilities,
        gateThreshold: confidenceGateThreshold,
        modelVersion: modelVersion,
        modelSha256: modelSha256,
        runtimePlatform: kIsWeb ? 'web' : defaultTargetPlatform.name,
        inferenceProvider: kIsWeb ? 'WASM' : 'CPU',
        preprocessMs: prepMs,
        inferenceMs: inferTimer.elapsedMilliseconds,
        postprocessingMs: postTimer.elapsedMilliseconds,
        totalMs: totalTimer.elapsedMilliseconds,
        imageFingerprint: fingerprint,
      );
    } finally {
      for (final tensor in output?.values ?? <OrtValue>[]) {
        await tensor.dispose();
      }
      await ortInput.dispose();
    }
  }

  List<double> _flatten(dynamic x) {
    if (x is num) return [x.toDouble()];
    if (x is Iterable) return x.expand((v) => _flatten(v)).toList();
    throw StateError('Unknown tensor result type: ${x.runtimeType}');
  }
}

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const CinnamonApp());
}

class CinnamonApp extends StatelessWidget {
  const CinnamonApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'CinnaGrade AI',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF1B4D3E),
          primary: const Color(0xFF1B4D3E),
          secondary: const Color(0xFFB3541E),
          surface: const Color(0xFFF9FAF8),
        ),
        cardTheme: const CardThemeData(
          elevation: 1,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.all(Radius.circular(16)),
          ),
        ),
      ),
      home: const CinnamonHome(),
    );
  }
}

class CinnamonHome extends StatefulWidget {
  const CinnamonHome({super.key});

  @override
  State<CinnamonHome> createState() => _CinnamonHomeState();
}

class _CinnamonHomeState extends State<CinnamonHome> {
  final ImagePicker _picker = ImagePicker();
  final EdgeEngine _engine = EdgeEngine();

  String? _imagePath;
  Uint8List? _imageBytes;
  String? _imageName;
  String? _errorMessage;
  Result? _result;
  bool _isProcessing = false;
  String _scanStatusText = 'Reading cinnamon bark sample...';
  double _scanProgress = 0.2;

  bool _isModelLoading = true;
  bool _isModelLoaded = false;
  String? _modelLoadError;

  String _expertGrade = '';
  final ResearchEvaluation _evaluation = ResearchEvaluation();
  final Set<String> _savedPredictions = {};
  final List<Map<String, dynamic>> _researchRecords = [];
  int _savedRowCount = 0;
  String? _csvFilePath;

  final List<String> _csvRows = [Result.csvHeader];

  @override
  void initState() {
    super.initState();
    // Load the model first so restored research history is isolated by model SHA.
    _loadModel();
  }


  Map<String, dynamic> _researchRecordFromResult(
    Result result,
    String filename,
    String expertGrade,
  ) {
    return <String, dynamic>{
      'timestamp_utc': result.timestamp.toUtc().toIso8601String(),
      'image_filename': filename,
      'image_fingerprint_sha256': result.imageFingerprint,
      'model_version': result.modelVersion,
      'model_sha256': result.modelSha256,
      'predicted_grade': result.label,
      'confidence': result.confidence,
      'confidence_gate_threshold': result.gateThreshold,
      'probabilities': result.probs,
      'expert_grade': expertGrade,
      'is_correct': expertGrade.isEmpty ? null : expertGrade == result.label,
      'preprocessing_ms': result.preprocessMs,
      'inference_ms': result.inferenceMs,
      'postprocessing_ms': result.postprocessingMs,
      'total_latency_ms': result.totalMs,
      'runtime_platform': result.runtimePlatform,
      'inference_provider': result.inferenceProvider,
    };
  }

  Result _resultFromResearchRecord(Map<String, dynamic> record) {
    final probabilityValues = (record['probabilities'] as List<dynamic>)
        .map((value) => (value as num).toDouble())
        .toList();
    return Result(
      probs: probabilityValues,
      gateThreshold: (record['confidence_gate_threshold'] as num).toDouble(),
      modelVersion: record['model_version']?.toString() ?? 'unknown',
      modelSha256: record['model_sha256']?.toString() ?? '',
      runtimePlatform: record['runtime_platform']?.toString() ?? 'unknown',
      inferenceProvider: record['inference_provider']?.toString() ?? 'unknown',
      preprocessMs: (record['preprocessing_ms'] as num).toInt(),
      inferenceMs: (record['inference_ms'] as num).toInt(),
      postprocessingMs: (record['postprocessing_ms'] as num).toInt(),
      totalMs: (record['total_latency_ms'] as num).toInt(),
      imageFingerprint: record['image_fingerprint_sha256']?.toString() ?? '',
      timestamp: DateTime.parse(record['timestamp_utc'].toString()),
    );
  }

  Future<void> _restoreResearchHistory() async {
    if (kIsWeb) return;
    try {
      final directory = await getApplicationDocumentsDirectory();
      final historyFile = File(
        '${directory.path}/cinnagrade_research_records_${_engine.modelSha256}.json',
      );
      if (!await historyFile.exists()) return;

      final decoded = jsonDecode(await historyFile.readAsString());
      if (decoded is! List<dynamic>) {
        throw const FormatException('Research history must contain a JSON list.');
      }

      for (final value in decoded) {
        try {
          final record = Map<String, dynamic>.from(value as Map);
          final result = _resultFromResearchRecord(record);
          final filename = record['image_filename']?.toString() ?? 'image.png';
          final expertGrade = record['expert_grade']?.toString() ?? '';
          _researchRecords.add(record);
          _csvRows.add(result.csvRow(filename, expertGrade: expertGrade));
          _savedPredictions.add(
            '${result.timestamp.toIso8601String()}:${result.imageFingerprint}:$expertGrade',
          );
          if (kClasses.contains(expertGrade)) {
            _evaluation.record(result, expertGrade);
          }
        } catch (recordError) {
          // Preserve valid records if one damaged JSON row is encountered.
          debugPrint('Skipped invalid saved research record: $recordError');
        }
      }

      _savedRowCount = _researchRecords.length;
      if (_researchRecords.isNotEmpty) {
        final csvFile = File('${directory.path}/cinnamon_edge_predictions.csv');
        await csvFile.writeAsString('${_csvRows.join('\n')}\n', flush: true);
        _csvFilePath = csvFile.path;
      }
    } catch (error) {
      debugPrint('Could not restore CinnaGrade research history: $error');
    }
  }

  Future<void> _persistResearchHistory() async {
    if (kIsWeb) return;
    final directory = await getApplicationDocumentsDirectory();
    final historyFile = File(
      '${directory.path}/cinnagrade_research_records_${_engine.modelSha256}.json',
    );
    final csvFile = File('${directory.path}/cinnamon_edge_predictions.csv');
    await historyFile.writeAsString(
      const JsonEncoder.withIndent('  ').convert(_researchRecords),
      flush: true,
    );
    await csvFile.writeAsString('${_csvRows.join('\n')}\n', flush: true);
    _csvFilePath = csvFile.path;
  }

  Future<void> _loadModel() async {
    setState(() {
      _isModelLoading = true;
      _modelLoadError = null;
    });

    try {
      final exists = await _engine.checkModelExists();
      if (!exists) {
        throw Exception(
          'ONNX model file not found in assets/models/. Please ensure "frozen_yolov8s_fp32_384.onnx" is bundled.',
        );
      }
      await _engine.load();
      await _restoreResearchHistory();
      if (mounted) {
        setState(() {
          _isModelLoaded = true;
          _isModelLoading = false;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _isModelLoaded = false;
          _isModelLoading = false;
          _modelLoadError = e.toString();
        });
      }
    }
  }

  Future<void> _pickImage(ImageSource source) async {
    if (!_isModelLoaded) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('ONNX Model is not loaded. Cannot run inference.'),
          backgroundColor: Colors.red,
        ),
      );
      return;
    }

    try {
      final XFile? file = await _picker.pickImage(
        source: source,
        maxWidth: 1024,
        maxHeight: 1024,
        imageQuality: 95,
      );
      if (file == null) return;

      final bytes = await file.readAsBytes();
      final name = file.name.isNotEmpty
          ? file.name
          : file.path.split(RegExp(r'[/\\]')).last;

      setState(() {
        _isProcessing = true;
        _errorMessage = null;
        _result = null;
        _imagePath = file.path;
        _imageBytes = bytes;
        _imageName = name;
        _expertGrade = '';
        _scanStatusText = 'Letterboxing 384×384 (NCHW) & normalizing...';
        _scanProgress = 0.35;
      });

      Future.delayed(const Duration(milliseconds: 300), () {
        if (mounted && _isProcessing) {
          setState(() {
            _scanStatusText = 'Executing YOLOv8s Neural Tensor Inference...';
            _scanProgress = 0.70;
          });
        }
      });

      Future.delayed(const Duration(milliseconds: 650), () {
        if (mounted && _isProcessing) {
          setState(() {
            _scanStatusText = 'Validating the four-class probability output...';
            _scanProgress = 0.95;
          });
        }
      });

      // Run REAL ONNX inference with minimum display duration (~800ms) for smooth UX
      final results = await Future.wait([
        _engine.predict(
          file.path,
          imageBytes: bytes,
        ),
        Future.delayed(const Duration(milliseconds: 800)),
      ]);

      final res = results[0] as Result;

      if (mounted) {
        setState(() {
          _scanProgress = 1.0;
          _result = res;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _errorMessage = e.toString();
          _result = null;
        });
      }
    } finally {
      if (mounted) {
        setState(() {
          _isProcessing = false;
        });
      }
    }
  }

  Future<void> _savePrediction() async {
    if (_result == null || (_imagePath == null && _imageBytes == null)) return;
    final r = _result!;
    // Repeated taps must not masquerade as independent research samples.
    final saveKey = '${r.timestamp.toIso8601String()}:${r.imageFingerprint}:$_expertGrade';
    if (!_savedPredictions.add(saveKey)) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('This prediction and expert label are already saved.')));
      return;
    }
    _evaluation.record(r, _expertGrade);
    final filename = _imageName ?? 'image.png';
    _csvRows.add(r.csvRow(filename, expertGrade: _expertGrade));
    _researchRecords.add(_researchRecordFromResult(r, filename, _expertGrade));
    _savedRowCount++;

    if (kIsWeb) {
      _csvFilePath = 'cinnamon_edge_predictions.csv';
      if (mounted) {
        setState(() {});
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text('Saved: $filename [${r.imageFingerprint}] ($_savedRowCount total logs)'),
            backgroundColor: const Color(0xFF1B4D3E),
            duration: const Duration(seconds: 2),
          ),
        );
      }
      return;
    }

    await _persistResearchHistory();

    if (mounted) {
      setState(() {});
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('Saved: $filename [${r.imageFingerprint}] ($_savedRowCount total logs)'),
          backgroundColor: const Color(0xFF1B4D3E),
          duration: const Duration(seconds: 2),
        ),
      );
    }
  }

  Future<void> _downloadOrSaveCsv() async {
    if (_csvRows.length <= 1) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('No predictions saved to download yet.'),
          backgroundColor: Colors.orange,
        ),
      );
      return;
    }

    final csvContent = '${_csvRows.join('\n')}\n';
    final timestamp = DateTime.now().toIso8601String().replaceAll(':', '-').split('.').first;
    final fileName = 'cinnamon_edge_predictions_$timestamp.csv';

    try {
      if (kIsWeb) {
        final bytes = utf8.encode(csvContent);
        final xFile = XFile.fromData(
          Uint8List.fromList(bytes),
          mimeType: 'text/csv',
          name: fileName,
        );
        await Share.shareXFiles(
          [xFile],
          text: 'CinnaGrade AI Research Predictions (Field Trial)',
          fileNameOverrides: [fileName],
        );

        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              content: Row(
                children: [
                  const Icon(Icons.check_circle_outline, color: Colors.white),
                  const SizedBox(width: 8),
                  Expanded(child: Text('Downloaded "$fileName"')),
                ],
              ),
              backgroundColor: const Color(0xFF1B4D3E),
              duration: const Duration(seconds: 3),
            ),
          );
        }
        return;
      }

      // On Mobile / Desktop: Save to Downloads folder or App Documents
      Directory? targetDir;
      try {
        targetDir = await getDownloadsDirectory();
      } catch (_) {}
      targetDir ??= await getApplicationDocumentsDirectory();

      final file = File('${targetDir.path}/$fileName');
      await file.writeAsString(csvContent);
      _csvFilePath = file.path;

      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Row(
              children: [
                const Icon(Icons.check_circle_outline, color: Colors.white),
                const SizedBox(width: 8),
                Expanded(child: Text('Saved to: ${file.path}')),
              ],
            ),
            backgroundColor: const Color(0xFF1B4D3E),
            duration: const Duration(seconds: 4),
            action: SnackBarAction(
              label: 'SHARE',
              textColor: Colors.white,
              onPressed: _shareCsv,
            ),
          ),
        );
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text('Error saving CSV: $e'),
            backgroundColor: Colors.red,
          ),
        );
      }
    }
  }


  String _buildFullResearchReport() => _evaluation.report(
        modelVersion: _engine.modelVersion,
        modelSha256: _engine.modelSha256,
      );

  Future<void> _exportResearchPack() async {
    if (!_evaluation.hasData) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Add expert-confirmed grades before exporting a field report.'),
        ),
      );
      return;
    }

    final timestamp = DateTime.now()
        .toUtc()
        .toIso8601String()
        .replaceAll(':', '-')
        .split('.')
        .first;
    final csvName = 'cinnagrade_field_predictions_$timestamp.csv';
    final txtName = 'cinnagrade_thesis_field_report_$timestamp.txt';
    final jsonName = 'cinnagrade_field_report_$timestamp.json';

    final csvContent = '${_csvRows.join('\n')}\n';
    final reportText = _buildFullResearchReport();
    final reportJson = const JsonEncoder.withIndent('  ').convert(
      _evaluation.jsonData(
        modelVersion: _engine.modelVersion,
        modelSha256: _engine.modelSha256,
      ),
    );

    try {
      if (kIsWeb) {
        final files = <XFile>[
          XFile.fromData(
            Uint8List.fromList(utf8.encode(csvContent)),
            mimeType: 'text/csv',
            name: csvName,
          ),
          XFile.fromData(
            Uint8List.fromList(utf8.encode(reportText)),
            mimeType: 'text/plain',
            name: txtName,
          ),
          XFile.fromData(
            Uint8List.fromList(utf8.encode(reportJson)),
            mimeType: 'application/json',
            name: jsonName,
          ),
        ];
        await Share.shareXFiles(
          files,
          text: 'CinnaGrade AI research field-evaluation report pack',
          fileNameOverrides: [csvName, txtName, jsonName],
        );
      } else {
        final appDirectory = await getApplicationDocumentsDirectory();
        final reportDirectory =
            Directory('${appDirectory.path}/cinnagrade_research_reports');
        await reportDirectory.create(recursive: true);

        final csvFile = File('${reportDirectory.path}/$csvName');
        final txtFile = File('${reportDirectory.path}/$txtName');
        final jsonFile = File('${reportDirectory.path}/$jsonName');
        await Future.wait([
          csvFile.writeAsString(csvContent, flush: true),
          txtFile.writeAsString(reportText, flush: true),
          jsonFile.writeAsString(reportJson, flush: true),
        ]);

        // The Android share sheet lets the user save or send all three files.
        await Share.shareXFiles(
          [XFile(csvFile.path), XFile(txtFile.path), XFile(jsonFile.path)],
          text: 'CinnaGrade AI research field-evaluation report pack',
        );

        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              content: Text('Research reports saved in: ${reportDirectory.path}'),
              duration: const Duration(seconds: 5),
            ),
          );
        }
      }
    } catch (error) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text('Could not export the research report pack: $error'),
            backgroundColor: Colors.red,
          ),
        );
      }
    }
  }

  void _showFullResearchReport() {
    final reportText = _buildFullResearchReport();
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.white,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
      ),
      builder: (sheetContext) => DraggableScrollableSheet(
        expand: false,
        initialChildSize: 0.82,
        minChildSize: 0.45,
        maxChildSize: 0.96,
        builder: (context, controller) => Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  const Expanded(
                    child: Text(
                      'Full Research Field Report',
                      style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                    ),
                  ),
                  IconButton(
                    onPressed: () => Navigator.pop(sheetContext),
                    icon: const Icon(Icons.close),
                  ),
                ],
              ),
              Expanded(
                child: SingleChildScrollView(
                  controller: controller,
                  child: SelectableText(
                    reportText,
                    style: const TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 11,
                      height: 1.45,
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 10),
              SizedBox(
                width: double.infinity,
                child: FilledButton.icon(
                  onPressed: () {
                    Navigator.pop(sheetContext);
                    _exportResearchPack();
                  },
                  icon: const Icon(Icons.file_download),
                  label: const Text('Export CSV + TXT + JSON'),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Future<void> _shareCsv() async {
    if (_csvRows.length <= 1) return;
    final csvContent = '${_csvRows.join('\n')}\n';
    final timestamp = DateTime.now().toIso8601String().replaceAll(':', '-').split('.').first;
    final fileName = 'cinnamon_edge_predictions_$timestamp.csv';

    try {
      if (kIsWeb) {
        final bytes = utf8.encode(csvContent);
        final xFile = XFile.fromData(
          Uint8List.fromList(bytes),
          mimeType: 'text/csv',
          name: fileName,
        );
        await Share.shareXFiles(
          [xFile],
          text: 'CinnaGrade AI Research Predictions (Field Trial)',
          fileNameOverrides: [fileName],
        );
        return;
      }

      if (_csvFilePath == null || !File(_csvFilePath!).existsSync()) {
        final dir = await getApplicationDocumentsDirectory();
        final file = File('${dir.path}/$fileName');
        await file.writeAsString(csvContent);
        _csvFilePath = file.path;
      }

      await Share.shareXFiles(
        [XFile(_csvFilePath!)],
        text: 'CinnaGrade AI Research Predictions (Field Trial)',
      );
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Share error: $e'), backgroundColor: Colors.red),
        );
      }
    }
  }

  void _showCsvPreviewDialog() {
    final csvContent = '${_csvRows.join('\n')}\n';
    showModalBottomSheet(
      context: context,
      isScrollControlled: true,
      backgroundColor: Colors.white,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
      ),
      builder: (context) {
        return DraggableScrollableSheet(
          expand: false,
          initialChildSize: 0.72,
          maxChildSize: 0.94,
          minChildSize: 0.4,
          builder: (context, scrollController) {
            return Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Center(
                    child: Container(
                      width: 40,
                      height: 4,
                      margin: const EdgeInsets.only(bottom: 12),
                      decoration: BoxDecoration(
                        color: Colors.grey.shade300,
                        borderRadius: BorderRadius.circular(2),
                      ),
                    ),
                  ),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      const Text(
                        'CSV Research Report Data',
                        style: TextStyle(
                          fontSize: 16,
                          fontWeight: FontWeight.bold,
                          color: Color(0xFF1B4D3E),
                        ),
                      ),
                      IconButton(
                        icon: const Icon(Icons.close),
                        onPressed: () => Navigator.pop(context),
                      ),
                    ],
                  ),
                  Text(
                    '$_savedRowCount records logged. You can copy raw CSV text or save as a file.',
                    style: TextStyle(fontSize: 12, color: Colors.grey.shade600),
                  ),
                  const SizedBox(height: 12),
                  Expanded(
                    child: Container(
                      padding: const EdgeInsets.all(12),
                      decoration: BoxDecoration(
                        color: const Color(0xFFF8F9FA),
                        borderRadius: BorderRadius.circular(10),
                        border: Border.all(color: Colors.grey.shade300),
                      ),
                      child: SingleChildScrollView(
                        controller: scrollController,
                        scrollDirection: Axis.vertical,
                        child: SingleChildScrollView(
                          scrollDirection: Axis.horizontal,
                          child: SelectableText(
                            csvContent,
                            style: const TextStyle(
                              fontFamily: 'monospace',
                              fontSize: 11,
                              color: Color(0xFF222222),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(height: 12),
                  Row(
                    children: [
                      Expanded(
                        child: OutlinedButton.icon(
                          onPressed: () {
                            Clipboard.setData(ClipboardData(text: csvContent));
                            ScaffoldMessenger.of(context).showSnackBar(
                              const SnackBar(
                                content: Text('CSV copied to clipboard! Paste directly into Excel or Sheets.'),
                                backgroundColor: Color(0xFF1B4D3E),
                                duration: Duration(seconds: 2),
                              ),
                            );
                            Navigator.pop(context);
                          },
                          icon: const Icon(Icons.copy, size: 18),
                          label: const Text('Copy Data'),
                          style: OutlinedButton.styleFrom(
                            foregroundColor: const Color(0xFF1B4D3E),
                            side: const BorderSide(color: Color(0xFF1B4D3E)),
                            padding: const EdgeInsets.symmetric(vertical: 12),
                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(10),
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: FilledButton.icon(
                          onPressed: () {
                            Navigator.pop(context);
                            _downloadOrSaveCsv();
                          },
                          icon: const Icon(Icons.download, size: 18),
                          label: const Text('Save File'),
                          style: FilledButton.styleFrom(
                            backgroundColor: const Color(0xFF1B4D3E),
                            padding: const EdgeInsets.symmetric(vertical: 12),
                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(10),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            );
          },
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    return DefaultTabController(
      length: 2,
      child: Scaffold(
      backgroundColor: const Color(0xFFF7F9F6),
      appBar: AppBar(
        elevation: 0,
        backgroundColor: Colors.white,
        title: Row(
          children: [
            Container(
              padding: const EdgeInsets.all(6),
              decoration: BoxDecoration(
                color: const Color(0xFF1B4D3E).withValues(alpha: 0.12),
                borderRadius: BorderRadius.circular(8),
              ),
              child: const Icon(Icons.eco, color: Color(0xFF1B4D3E), size: 22),
            ),
            const SizedBox(width: 10),
            Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'CinnaGrade AI',
                  style: TextStyle(
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                    color: Color(0xFF112211),
                  ),
                ),
                Text(
                  'Offline Research Prototype',
                  style: TextStyle(
                    fontSize: 11,
                    color: Colors.grey.shade600,
                  ),
                ),
              ],
            ),
          ],
        ),
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 14),
            child: Center(
              child: _isModelLoading
                  ? Container(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                      decoration: BoxDecoration(
                        color: const Color(0xFFFFF3E0),
                        borderRadius: BorderRadius.circular(16),
                        border: Border.all(color: const Color(0xFFFF9800)),
                      ),
                      child: const Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          SizedBox(
                            width: 10,
                            height: 10,
                            child: CircularProgressIndicator(
                              strokeWidth: 2,
                              valueColor: AlwaysStoppedAnimation<Color>(Color(0xFFE65100)),
                            ),
                          ),
                          SizedBox(width: 6),
                          Text(
                            'LOADING ONNX...',
                            style: TextStyle(
                              fontSize: 11,
                              fontWeight: FontWeight.bold,
                              color: Color(0xFFE65100),
                            ),
                          ),
                        ],
                      ),
                    )
                  : _isModelLoaded
                      ? Container(
                          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                          decoration: BoxDecoration(
                            color: const Color(0xFFE8F5E9),
                            borderRadius: BorderRadius.circular(16),
                            border: Border.all(color: const Color(0xFF4CAF50)),
                          ),
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Container(
                                width: 8,
                                height: 8,
                                decoration: const BoxDecoration(
                                  color: Color(0xFF2E7D32),
                                  shape: BoxShape.circle,
                                ),
                              ),
                              const SizedBox(width: 6),
                              const Text(
                                kIsWeb ? 'WEB ONNX READY' : 'OFFLINE READY (REAL ONNX)',
                                style: TextStyle(
                                  fontSize: 11,
                                  fontWeight: FontWeight.bold,
                                  color: Color(0xFF2E7D32),
                                ),
                              ),
                            ],
                          ),
                        )
                      : InkWell(
                          onTap: _loadModel,
                          borderRadius: BorderRadius.circular(16),
                          child: Container(
                            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                            decoration: BoxDecoration(
                              color: const Color(0xFFFFEBEE),
                              borderRadius: BorderRadius.circular(16),
                              border: Border.all(color: const Color(0xFFEF5350)),
                            ),
                            child: const Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Icon(Icons.refresh, size: 12, color: Color(0xFFC62828)),
                                SizedBox(width: 4),
                                Text(
                                  'MODEL ERROR (RETRY)',
                                  style: TextStyle(
                                    fontSize: 11,
                                    fontWeight: FontWeight.bold,
                                    color: Color(0xFFC62828),
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
            ),
          ),
        ],
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(48),
          child: Container(
            margin: const EdgeInsets.symmetric(horizontal: 16, vertical: 6),
            decoration: BoxDecoration(
              color: const Color(0xFFF0F3EF),
              borderRadius: BorderRadius.circular(12),
            ),
            child: TabBar(
              indicatorSize: TabBarIndicatorSize.tab,
              indicator: BoxDecoration(
                color: const Color(0xFF1B4D3E),
                borderRadius: BorderRadius.circular(10),
                boxShadow: [
                  BoxShadow(
                    color: const Color(0xFF1B4D3E).withValues(alpha: 0.2),
                    blurRadius: 4,
                    offset: const Offset(0, 2),
                  ),
                ],
              ),
              labelColor: Colors.white,
              unselectedLabelColor: const Color(0xFF4A554D),
              labelStyle: const TextStyle(fontWeight: FontWeight.bold, fontSize: 13),
              unselectedLabelStyle: const TextStyle(fontWeight: FontWeight.w600, fontSize: 13),
              dividerColor: Colors.transparent,
              tabs: const [
                Tab(
                  iconMargin: EdgeInsets.zero,
                  child: Row(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      Icon(Icons.camera_alt, size: 16),
                      SizedBox(width: 8),
                      Text('Single Tree Scan'),
                    ],
                  ),
                ),
                Tab(
                  iconMargin: EdgeInsets.zero,
                  child: Row(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      Icon(Icons.auto_awesome_motion, size: 16),
                      SizedBox(width: 8),
                      Text('Batch Analysis (Bulk)'),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
      body: TabBarView(
        children: [
          ListView(
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
        children: [
          // Model loading / error banner
          if (_isModelLoading) ...[
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: const Color(0xFFE8F5E9),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: const Color(0xFFA5D6A7)),
              ),
              child: const Row(
                children: [
                  SizedBox(
                    width: 18,
                    height: 18,
                    child: CircularProgressIndicator(
                      strokeWidth: 2,
                      valueColor: AlwaysStoppedAnimation<Color>(Color(0xFF1B4D3E)),
                    ),
                  ),
                  SizedBox(width: 12),
                  Expanded(
                    child: Text(
                      'Loading ONNX Neural Model (assets/models/frozen_yolov8s_fp32_384.onnx)...',
                      style: TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.w600,
                        color: Color(0xFF1B4D3E),
                      ),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
          ] else if (_modelLoadError != null) ...[
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: const Color(0xFFFFEBEE),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: const Color(0xFFFFCDD2)),
              ),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Icon(Icons.error_outline, color: Colors.red, size: 22),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Text(
                          'ONNX Model Initialization Failed',
                          style: TextStyle(
                            fontWeight: FontWeight.bold,
                            fontSize: 13,
                            color: Color(0xFFC62828),
                          ),
                        ),
                        const SizedBox(height: 3),
                        Text(
                          _modelLoadError!,
                          style: const TextStyle(fontSize: 11.5, color: Color(0xFFB71C1C)),
                        ),
                        const SizedBox(height: 8),
                        ElevatedButton.icon(
                          onPressed: _loadModel,
                          icon: const Icon(Icons.refresh, size: 16),
                          label: const Text('Retry Loading Model'),
                          style: ElevatedButton.styleFrom(
                            backgroundColor: const Color(0xFFC62828),
                            foregroundColor: Colors.white,
                            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
          ],

          // Action Buttons: Camera & Gallery (Active ONLY when ONNX model is loaded)
          Row(
            children: [
              Expanded(
                child: ElevatedButton.icon(
                  onPressed: (!_isModelLoaded || _isProcessing) ? null : () => _pickImage(ImageSource.camera),
                  icon: const Icon(Icons.camera_alt, color: Colors.white),
                  label: Text(
                    _isModelLoading ? 'Loading Model...' : 'Take Photo',
                    style: const TextStyle(
                      fontWeight: FontWeight.bold,
                      fontSize: 15,
                      color: Colors.white,
                    ),
                  ),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: const Color(0xFF1B4D3E),
                    disabledBackgroundColor: Colors.grey.shade400,
                    padding: const EdgeInsets.symmetric(vertical: 14),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12),
                    ),
                    elevation: 2,
                  ),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: (!_isModelLoaded || _isProcessing) ? null : () => _pickImage(ImageSource.gallery),
                  icon: Icon(
                    Icons.photo_library,
                    color: (!_isModelLoaded || _isProcessing) ? Colors.grey : const Color(0xFF1B4D3E),
                  ),
                  label: Text(
                    'Gallery',
                    style: TextStyle(
                      fontWeight: FontWeight.bold,
                      fontSize: 15,
                      color: (!_isModelLoaded || _isProcessing) ? Colors.grey : const Color(0xFF1B4D3E),
                    ),
                  ),
                  style: OutlinedButton.styleFrom(
                    padding: const EdgeInsets.symmetric(vertical: 14),
                    side: BorderSide(
                      color: (!_isModelLoaded || _isProcessing) ? Colors.grey.shade300 : const Color(0xFF1B4D3E),
                      width: 1.5,
                    ),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12),
                    ),
                  ),
                ),
              ),
            ],
          ),

          const SizedBox(height: 14),

          // Error display
          if (_errorMessage != null) ...[
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: const Color(0xFFFFEBEE),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: const Color(0xFFFFCDD2)),
              ),
              child: Row(
                children: [
                  const Icon(Icons.error_outline, color: Colors.red),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      _errorMessage!,
                      style: const TextStyle(fontSize: 12, color: Colors.red),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 14),
          ],

          // Image Preview Container with AI Laser Scanner Overlay
          if (_imageBytes != null) ...[
            Container(
              decoration: BoxDecoration(
                borderRadius: BorderRadius.circular(16),
                color: Colors.black,
                boxShadow: [
                  BoxShadow(
                    color: _isProcessing
                        ? const Color(0xFF00E676).withValues(alpha: 0.18)
                        : Colors.black.withValues(alpha: 0.08),
                    blurRadius: _isProcessing ? 16 : 10,
                    offset: const Offset(0, 4),
                  ),
                ],
              ),
              child: ClipRRect(
                borderRadius: BorderRadius.circular(16),
                child: Stack(
                  alignment: Alignment.bottomLeft,
                  children: [
                    Image.memory(
                      _imageBytes!,
                      height: 270,
                      width: double.infinity,
                      fit: BoxFit.contain,
                    ),

                    // High-tech laser scanner overlay while processing
                    if (_isProcessing)
                      Positioned.fill(
                        child: AiLaserScanner(
                          statusText: _scanStatusText,
                          progressPercent: _scanProgress,
                        ),
                      )
                    else
                      Container(
                        width: double.infinity,
                        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                        decoration: BoxDecoration(
                          gradient: LinearGradient(
                            begin: Alignment.bottomCenter,
                            end: Alignment.topCenter,
                            colors: [
                              Colors.black.withValues(alpha: 0.85),
                              Colors.transparent,
                            ],
                          ),
                        ),
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            Expanded(
                              child: Text(
                                _imageName ?? 'image.png',
                                style: const TextStyle(
                                  color: Colors.white,
                                  fontSize: 11.5,
                                  fontWeight: FontWeight.w500,
                                ),
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                              ),
                            ),
                            if (_result != null)
                              Container(
                                padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                                decoration: BoxDecoration(
                                  color: Colors.white.withValues(alpha: 0.2),
                                  borderRadius: BorderRadius.circular(6),
                                ),
                                child: Text(
                                  'FP: ${_result!.imageFingerprint}',
                                  style: const TextStyle(
                                    color: Color(0xFF00E676),
                                    fontSize: 10,
                                    fontFamily: 'monospace',
                                    fontWeight: FontWeight.bold,
                                  ),
                                ),
                              ),
                          ],
                        ),
                      ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 14),
          ] else ...[
            // Empty State
            Container(
              padding: const EdgeInsets.symmetric(vertical: 36, horizontal: 20),
              decoration: BoxDecoration(
                color: Colors.white,
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: Colors.grey.shade200),
              ),
              child: Column(
                children: [
                  Icon(Icons.camera_enhance_outlined, size: 48, color: Colors.grey.shade400),
                  const SizedBox(height: 10),
                  const Text(
                    'No Image Selected',
                    style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    'Capture a clear, well-lit photo of cinnamon bark or choose from gallery.',
                    textAlign: TextAlign.center,
                    style: TextStyle(color: Colors.grey.shade600, fontSize: 12.5),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 14),
          ],

          // Shimmer Skeleton Card during processing (engaging UX feedback)
          if (_isProcessing) ...[
            const ShimmerResultCard(),
            const SizedBox(height: 14),
          ] else if (_result != null) ...[
            // Prediction Results Card
            Card(
              color: Colors.white,
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Container(
                      margin: const EdgeInsets.only(bottom: 10),
                      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                      decoration: BoxDecoration(
                        color: const Color(0xFFE8F5E9),
                        borderRadius: BorderRadius.circular(6),
                        border: Border.all(color: const Color(0xFFA5D6A7)),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          const Icon(Icons.verified, size: 13, color: Color(0xFF2E7D32)),
                          const SizedBox(width: 5),
                          Text(
                            'REAL_ONNX_RUNTIME (Fingerprint: ${_result!.imageFingerprint.substring(0, 16)})',
                            style: const TextStyle(
                              fontSize: 10.5,
                              fontWeight: FontWeight.bold,
                              color: Color(0xFF2E7D32),
                              fontFamily: 'monospace',
                            ),
                          ),
                        ],
                      ),
                    ),

                    Text('Model: ${_engine.modelVersion}'),
                    Text('Predicted grade: ${kClassDisplayNames[_result!.label]}'),
                    Text('Top-class confidence: ${(_result!.confidence * 100).toStringAsFixed(1)}% — confidence is not accuracy.'),
                    const SizedBox(height: 8),
                    // Predicted Grade & Confidence Badge
                    Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                'PREDICTED GRADE',
                                style: TextStyle(
                                  fontSize: 11,
                                  fontWeight: FontWeight.w600,
                                  letterSpacing: 0.8,
                                  color: Colors.grey.shade600,
                                ),
                              ),
                              const SizedBox(height: 2),
                              Text(
                                kClassDisplayNames[_result!.label] ?? _result!.label,
                                style: const TextStyle(
                                  fontSize: 20,
                                  fontWeight: FontWeight.bold,
                                  color: Color(0xFF1B4D3E),
                                ),
                              ),
                            ],
                          ),
                        ),
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                          decoration: BoxDecoration(
                            color: _result!.accepted
                                ? const Color(0xFFE8F5E9)
                                : const Color(0xFFFFEBEE),
                            borderRadius: BorderRadius.circular(12),
                            border: Border.all(
                              color: _result!.accepted
                                  ? const Color(0xFF81C784)
                                  : const Color(0xFFE57373),
                            ),
                          ),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.end,
                            children: [
                              Text(
                                '${(_result!.confidence * 100).toStringAsFixed(1)}%',
                                style: TextStyle(
                                  fontSize: 16,
                                  fontWeight: FontWeight.bold,
                                  color: _result!.accepted
                                      ? const Color(0xFF2E7D32)
                                      : const Color(0xFFC62828),
                                ),
                              ),
                              Text(
                                'Confidence',
                                style: TextStyle(
                                  fontSize: 10,
                                  color: _result!.accepted
                                      ? const Color(0xFF2E7D32)
                                      : const Color(0xFFC62828),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),

                    const SizedBox(height: 8),

                    // Acceptance status text
                    Text(
                      _result!.accepted
                          ? '✅ Meets research confidence gate (≥ ${(_result!.gateThreshold * 100).toStringAsFixed(1)}%)'
                          : '⚠️ Uncertain — retake photo or request expert grading',
                      style: TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                        color: _result!.accepted
                            ? const Color(0xFF2E7D32)
                            : const Color(0xFFC62828),
                      ),
                    ),

                    const Divider(height: 24),

                    // Timings Grid (3 Cards)
                    Row(
                      children: [
                        _buildTimingCard('Preprocessing', '${_result!.preprocessMs} ms', Icons.image_outlined),
                        const SizedBox(width: 8),
                        _buildTimingCard('ONNX Infer', '${_result!.inferenceMs} ms', Icons.bolt),
                        const SizedBox(width: 8),
                        _buildTimingCard('Total Latency', '${_result!.totalMs} ms', Icons.timer_outlined, highlight: true),
                      ],
                    ),

                    const Divider(height: 24),

                    // 4-Class Probabilities
                    const Text(
                      'Single-model class probabilities',
                      style: TextStyle(fontSize: 13, fontWeight: FontWeight.bold),
                    ),
                    const SizedBox(height: 8),

                    ...List.generate(4, (i) {
                      final c = kClasses[i];
                      final isTop = c == _result!.label;
                      return Padding(
                        padding: const EdgeInsets.only(bottom: 6),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              mainAxisAlignment: MainAxisAlignment.spaceBetween,
                              children: [
                                Text(
                                  kClassDisplayNames[c] ?? c,
                                  style: TextStyle(
                                    fontSize: 12,
                                    fontWeight: isTop ? FontWeight.bold : FontWeight.normal,
                                    color: isTop ? const Color(0xFF1B4D3E) : Colors.black87,
                                  ),
                                ),
                                Text(
                                  '${(_result!.probs[i] * 100).toStringAsFixed(1)}%',
                                  style: TextStyle(
                                    fontSize: 12,
                                    fontWeight: isTop ? FontWeight.bold : FontWeight.w500,
                                    color: isTop ? const Color(0xFF1B4D3E) : Colors.black87,
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 3),
                            ClipRRect(
                              borderRadius: BorderRadius.circular(4),
                              child: LinearProgressIndicator(
                                value: _result!.probs[i],
                                minHeight: 6,
                                backgroundColor: Colors.grey.shade200,
                                color: isTop ? const Color(0xFF1B4D3E) : const Color(0xFFB3541E),
                              ),
                            ),
                          ],
                        ),
                      );
                    }),

                    const Divider(height: 24),

                    // Expert Ground-Truth Verification
                    const Text(
                      'Expert Ground-Truth Grade (for Accuracy Validation):',
                      style: TextStyle(fontSize: 12.5, fontWeight: FontWeight.bold),
                    ),
                    const SizedBox(height: 6),

                    Wrap(
                      spacing: 8,
                      runSpacing: 6,
                      children: kClasses.map((g) {
                        final isSelected = _expertGrade == g;
                        return ChoiceChip(
                          label: Text(
                            kClassDisplayNames[g]?.split(' ').first ?? g,
                            style: TextStyle(
                              fontSize: 11.5,
                              fontWeight: isSelected ? FontWeight.bold : FontWeight.normal,
                              color: isSelected ? Colors.white : Colors.black87,
                            ),
                          ),
                          selected: isSelected,
                          selectedColor: const Color(0xFF1B4D3E),
                          onSelected: (selected) {
                            setState(() {
                              _expertGrade = selected ? g : '';
                            });
                          },
                        );
                      }).toList(),
                    ),

                    if (_expertGrade.isNotEmpty) ...[
                      const SizedBox(height: 6),
                      Text(
                        _expertGrade == _result!.label
                            ? '✅ Expert grade matches model prediction!'
                            : 'ℹ️ Discrepancy logged for research accuracy tracking.',
                        style: TextStyle(
                          fontSize: 11.5,
                          fontWeight: FontWeight.w500,
                          color: _expertGrade == _result!.label
                              ? const Color(0xFF2E7D32)
                              : const Color(0xFFE65100),
                        ),
                      ),
                    ],

                    const SizedBox(height: 16),

                    // Save Button
                    SizedBox(
                      width: double.infinity,
                      child: FilledButton.icon(
                        onPressed: _savePrediction,
                        icon: const Icon(Icons.save_outlined),
                        label: const Text('Save Prediction to CSV'),
                        style: FilledButton.styleFrom(
                          backgroundColor: const Color(0xFF1B4D3E),
                          padding: const EdgeInsets.symmetric(vertical: 12),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(10),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 14),
          ],

          // Research Accuracy & CSV Export Card
          Card(
            color: Colors.white,
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      const Text(
                        'Research Evaluation',
                        style: TextStyle(fontSize: 14, fontWeight: FontWeight.bold),
                      ),
                      Container(
                        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                        decoration: BoxDecoration(
                          color: Colors.grey.shade100,
                          borderRadius: BorderRadius.circular(10),
                        ),
                        child: Text(
                          '$_savedRowCount records saved',
                          style: TextStyle(fontSize: 11, color: Colors.grey.shade700),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 10),
                  Row(
                    children: [
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              'Paired evaluation on unique expert-labelled images:',
                              style: TextStyle(fontSize: 12, color: Colors.grey.shade600),
                            ),
                            const SizedBox(height: 2),
                            Text(
                              'Unique expert-confirmed images: ${_evaluation.imageCount}',
                              style: const TextStyle(
                                fontSize: 13,
                                fontWeight: FontWeight.bold,
                                color: Color(0xFF1B4D3E),
                              ),
                            ),
                            const SizedBox(height: 6),
                            Text(
                              _evaluation.hasData
                                  ? 'Accuracy, class precision/recall/F1, specificity, confidence-gate coverage, Wilson 95% interval and confusion matrix are available in the full report.'
                                  : _evaluation.report(),
                              style: TextStyle(
                                fontSize: 12,
                                color: Colors.grey.shade700,
                                height: 1.35,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 12),
                  if (_savedRowCount > 0 || _csvRows.length > 1) ...[
                    Row(
                      children: [
                        Expanded(
                          child: OutlinedButton.icon(
                            onPressed: _evaluation.hasData ? _showFullResearchReport : null,
                            icon: const Icon(Icons.article_outlined, size: 18),
                            label: const Text('View Full Report'),
                          ),
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: FilledButton.icon(
                            onPressed: _evaluation.hasData ? _exportResearchPack : null,
                            icon: const Icon(Icons.folder_zip_outlined, size: 18),
                            label: const Text('Export Thesis Pack'),
                            style: FilledButton.styleFrom(
                              backgroundColor: const Color(0xFF1B4D3E),
                            ),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 8),
                    Row(
                      children: [
                        Expanded(
                          child: FilledButton.icon(
                            onPressed: _downloadOrSaveCsv,
                            icon: const Icon(Icons.file_download, size: 18),
                            label: const Text(
                              'Export Research CSV',
                              style: TextStyle(fontWeight: FontWeight.bold),
                            ),
                            style: FilledButton.styleFrom(
                              backgroundColor: const Color(0xFF1B4D3E),
                              padding: const EdgeInsets.symmetric(vertical: 12),
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(10),
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: OutlinedButton.icon(
                            onPressed: _shareCsv,
                            icon: const Icon(Icons.share, size: 18, color: Color(0xFF1B4D3E)),
                            label: const Text(
                              'Share CSV',
                              style: TextStyle(color: Color(0xFF1B4D3E), fontWeight: FontWeight.bold),
                            ),
                            style: OutlinedButton.styleFrom(
                              side: const BorderSide(color: Color(0xFF1B4D3E)),
                              padding: const EdgeInsets.symmetric(vertical: 12),
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(10),
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 6),
                    SizedBox(
                      width: double.infinity,
                      child: TextButton.icon(
                        onPressed: _showCsvPreviewDialog,
                        icon: const Icon(Icons.copy_all, size: 16),
                        label: const Text('View & Copy Raw CSV Data'),
                        style: TextButton.styleFrom(
                          foregroundColor: const Color(0xFF1B4D3E),
                        ),
                      ),
                    ),
                  ] else ...[
                    Text(
                      'Save at least one prediction to generate, download, and share the CSV report.',
                      style: TextStyle(fontSize: 11.5, color: Colors.grey.shade500),
                    ),
                  ],
                ],
              ),
            ),
          ),

          const SizedBox(height: 14),

          // Footnote / Research details
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 4),
            child: Text(
              'Input: ${_engine.modelInputWidth}x${_engine.modelInputHeight} NCHW | Confidence gate: ${(_engine.confidenceGateThreshold * 100).toStringAsFixed(1)}% | Single YOLOv8s-cls ONNX\n'
              'Predictions are model estimates. Confirm grades with an expert during field validation.',
              textAlign: TextAlign.center,
              style: TextStyle(fontSize: 11, color: Colors.grey.shade500),
            ),
          ),
          const SizedBox(height: 20),
        ],
      ),

      // Tab 2: Batch Analysis (Bulk Inspection for 10 - 900+ Trees)
      BulkAnalysisView(
        engine: _engine,
        isModelLoaded: _isModelLoaded,
        onAppendToGlobalCsv: (row) {
          _csvRows.add(row);
          _savedRowCount++;
          if (mounted) setState(() {});
        },
      ),
    ],
  ),
),
);
  }

  Widget _buildTimingCard(String title, String value, IconData icon, {bool highlight = false}) {
    return Expanded(
      child: Container(
        padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 8),
        decoration: BoxDecoration(
          color: highlight ? const Color(0xFFE8F5E9) : const Color(0xFFF5F5F5),
          borderRadius: BorderRadius.circular(8),
          border: Border.all(
            color: highlight ? const Color(0xFFA5D6A7) : Colors.grey.shade300,
          ),
        ),
        child: Column(
          children: [
            Icon(
              icon,
              size: 16,
              color: highlight ? const Color(0xFF2E7D32) : Colors.grey.shade700,
            ),
            const SizedBox(height: 2),
            Text(
              value,
              style: TextStyle(
                fontSize: 13,
                fontWeight: FontWeight.bold,
                color: highlight ? const Color(0xFF2E7D32) : Colors.black87,
              ),
            ),
            Text(
              title,
              style: TextStyle(
                fontSize: 9.5,
                color: highlight ? const Color(0xFF2E7D32) : Colors.grey.shade600,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
