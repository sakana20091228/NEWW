import 'dart:async';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:audioplayers/audioplayers.dart';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:path_provider/path_provider.dart';
import 'package:sensors_plus/sensors_plus.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

// 学習時の data.yaml のクラス順に合わせて調整してください
const List<String> kLabels = ['stop_sign', 'stop_jimen'];
// pubspec.yaml の assets に記述したパスと一致させてください
const String kModelAssetPath = 'android/app/src/main/assets/best_float32.tflite';
const String kAlarmAssetPath = 'alarm.mp3'; // assets/alarm.mp3 を指す相対パス
const int kInputSize = 640;
const int kNumCandidates = 8400;
const int kNumChannels = 6; // [cx, cy, w, h, class0, class1]
const String kLogFileName = 'stop_app_counts.txt';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const MaterialApp(
    debugShowCheckedModeBanner: false,
    home: WarningAppScreen(),
  ));
}

class Detection {
  final double x1, y1, x2, y2;
  final double confidence;
  final int classId;
  final String label;

  Detection({
    required this.x1,
    required this.y1,
    required this.x2,
    required this.y2,
    required this.confidence,
    required this.classId,
    required this.label,
  });
}

class _FramePayload {
  final int width;
  final int height;
  final Uint8List yBytes;
  final Uint8List uBytes;
  final Uint8List vBytes;
  final int yRowStride;
  final int uRowStride;
  final int vRowStride;
  final int uPixelStride;
  final int vPixelStride;
  final int sensorOrientation;

  _FramePayload({
    required this.width,
    required this.height,
    required this.yBytes,
    required this.uBytes,
    required this.vBytes,
    required this.yRowStride,
    required this.uRowStride,
    required this.vRowStride,
    required this.uPixelStride,
    required this.vPixelStride,
    required this.sensorOrientation,
  });
}

@pragma('vm:entry-point')
int _clampByte(int v) => v < 0 ? 0 : (v > 255 ? 255 : v);

// 別IsolateでYUV420 -> 回転補正 -> 640x640バイリニア補間 -> Float32List([1,640,640,3])を生成
Float32List _preprocessInIsolate(_FramePayload p) {
  final int srcW = p.width;
  final int srcH = p.height;
  final int rot = ((p.sensorOrientation % 360) + 360) % 360;

  // 回転後の論理サイズ（90 / 270 度のときは幅と高さが入れ替わる）
  final bool swapWH = (rot == 90 || rot == 270);
  final int rotW = swapWH ? srcH : srcW;
  final int rotH = swapWH ? srcW : srcH;

  final Float32List out = Float32List(1 * kInputSize * kInputSize * 3);
  const double inv255 = 1.0 / 255.0;

  int outIdx = 0;
  for (int dy = 0; dy < kInputSize; dy++) {
    // 640x640 -> rotH 座標（中心合わせ）
    final double syRot = ((dy + 0.5) * rotH / kInputSize) - 0.5;
    int ry0 = syRot.floor();
    int ry1 = ry0 + 1;
    double wy = syRot - ry0;
    if (ry0 < 0) {
      ry0 = 0;
      ry1 = 0;
      wy = 0.0;
    } else if (ry1 >= rotH) {
      ry0 = rotH - 1;
      ry1 = rotH - 1;
      wy = 0.0;
    }
    final double invWy = 1.0 - wy;

    for (int dx = 0; dx < kInputSize; dx++) {
      final double sxRot = ((dx + 0.5) * rotW / kInputSize) - 0.5;
      int rx0 = sxRot.floor();
      int rx1 = rx0 + 1;
      double wx = sxRot - rx0;
      if (rx0 < 0) {
        rx0 = 0;
        rx1 = 0;
        wx = 0.0;
      } else if (rx1 >= rotW) {
        rx0 = rotW - 1;
        rx1 = rotW - 1;
        wx = 0.0;
      }
      final double invWx = 1.0 - wx;

      // 4近傍ピクセルを元YUV座標へ逆変換してバイリニア補間
      double sumR = 0.0;
      double sumG = 0.0;
      double sumB = 0.0;

      for (int oy = 0; oy < 2; oy++) {
        final int py = oy == 0 ? ry0 : ry1;
        final double fy = oy == 0 ? invWy : wy;
        for (int ox = 0; ox < 2; ox++) {
          final int px = ox == 0 ? rx0 : rx1;
          final double w = fy * (ox == 0 ? invWx : wx);
          if (w == 0.0) continue;

          int sx;
          int sy;
          if (rot == 90) {
            sx = py;
            sy = srcH - 1 - px;
          } else if (rot == 180) {
            sx = srcW - 1 - px;
            sy = srcH - 1 - py;
          } else if (rot == 270) {
            sx = srcW - 1 - py;
            sy = px;
          } else {
            sx = px;
            sy = py;
          }

          final int yVal = p.yBytes[sy * p.yRowStride + sx];
          final int uvRow = sy >> 1;
          final int uvCol = sx >> 1;
          final int uVal = p.uBytes[uvRow * p.uRowStride + uvCol * p.uPixelStride];
          final int vVal = p.vBytes[uvRow * p.vRowStride + uvCol * p.vPixelStride];

          final int uShift = uVal - 128;
          final int vShift = vVal - 128;
          final int r = _clampByte((yVal + ((1436 * vShift) >> 10)));
          final int g = _clampByte(
            (yVal - ((352 * uShift + 731 * vShift) >> 10)),
          );
          final int b = _clampByte((yVal + ((1815 * uShift) >> 10)));

          sumR += r * w;
          sumG += g * w;
          sumB += b * w;
        }
      }

      out[outIdx++] = sumR * inv255;
      out[outIdx++] = sumG * inv255;
      out[outIdx++] = sumB * inv255;
    }
  }

  return out;
}

class WarningAppScreen extends StatefulWidget {
  const WarningAppScreen({super.key});

  @override
  State<WarningAppScreen> createState() => _WarningAppScreenState();
}

class _WarningAppScreenState extends State<WarningAppScreen> {
  // ---- 状態管理（監視フラグ） ----
  bool _hasStopSign = false;
  bool _isNotDecelerating = false;

  // ---- 連続フレーム判定用 ----
  static const int _requiredHits = 2; // 連続何フレーム検知で「あり」にするか
  static const int _requiredMisses = 2; // 連続何フレーム未検知で「なし」に戻すか
  int _consecutiveHits = 0;
  int _consecutiveMisses = 0;

  // ---- カウント・ログ記録用 ----
  int _detectionCount = 0;
  int _warningCount = 0;
  bool _warnedInCurrentDetection = false;
  File? _logFile;
  Future<void> _fileWriteQueue = Future.value();

  // ---- 認識の即時性・詳細データ ----
  String _detectedLabel = 'なし';
  double _confidence = 0.0;

  // ---- 警告表示・音声用 ----
  bool _isWarningActive = false;
  Color _backgroundColor = Colors.black;
  Timer? _blinkTimer;
  final AudioPlayer _audioPlayer = AudioPlayer();

  // ---- センサー監視用 ----
  StreamSubscription<UserAccelerometerEvent>? _accelSubscription;

  // ---- カメラ・TFLite用（バッファ再利用でGC削減） ----
  CameraController? _cameraController;
  Interpreter? _interpreter;
  late final Float32List _outputBuffer =
      Float32List(1 * kNumChannels * kNumCandidates);
  int _sensorOrientation = 90;
  bool _isDetecting = false;

  @override
  void initState() {
    super.initState();
    _initLogFile();
    _startAccelerationSensor();
    _initModelAndCamera();
  }

  @override
  void dispose() {
    _accelSubscription?.cancel();
    _blinkTimer?.cancel();
    _audioPlayer.dispose();
    _cameraController?.dispose();
    _interpreter?.close();
    super.dispose();
  }

  Future<void> _initLogFile() async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final file = File('${dir.path}/$kLogFileName');
      if (!await file.exists()) {
        await file.create(recursive: true);
        await file.writeAsString(
          'timestamp,event,label,confidence,detection_count,warning_count\n',
          mode: FileMode.append,
        );
      }
      final startLine =
          '${DateTime.now().toIso8601String()},SESSION_START,none,0.000,$_detectionCount,$_warningCount\n';
      await file.writeAsString(startLine, mode: FileMode.append);

      if (!mounted) return;
      setState(() {
        _logFile = file;
      });
    } catch (e) {
      debugPrint('ログファイル初期化エラー: $e');
    }
  }

  void _recordCountEvent(
    String eventName, {
    required String label,
    required double confidence,
  }) {
    final String line =
        '${DateTime.now().toIso8601String()},$eventName,$label,${confidence.toStringAsFixed(3)},$_detectionCount,$_warningCount\n';

    _fileWriteQueue = _fileWriteQueue.then((_) async {
      final file = _logFile;
      if (file == null) return;
      try {
        await file.writeAsString(line, mode: FileMode.append);
      } catch (e) {
        debugPrint('ログ書き込みエラー: $e');
      }
    });
  }

  Future<void> _initModelAndCamera() async {
    try {
      final options = InterpreterOptions()..threads = 4;
      final interpreter =
          await Interpreter.fromAsset(kModelAssetPath, options: options);
      interpreter.allocateTensors();
      _interpreter = interpreter;

      final cameras = await availableCameras();
      final backCamera = cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );
      _sensorOrientation = backCamera.sensorOrientation;

      final controller = CameraController(
        backCamera,
        ResolutionPreset.low,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420,
      );

      await controller.initialize();
      await controller.startImageStream(_processCameraImage);
    } catch (e) {
      debugPrint('初期化エラー: $e');
    }
  }

  // ==========================================
  // 加速度センサーで減速有無を判断（Z軸）
  // ==========================================
  void _startAccelerationSensor() {
    _accelSubscription =
        userAccelerometerEventStream().listen((UserAccelerometerEvent event) {
      final double zAcceleration = event.z.abs();
      final bool nextNotDecel = zAcceleration < 1.2;
      if (!mounted) return;
      if (_isNotDecelerating != nextNotDecel) {
        setState(() {
          _isNotDecelerating = nextNotDecel;
        });
        _evaluateConditionsAndControlWarning();
      }
    });
  }

  // ==========================================
  // カメラフレーム -> 別Isolate前処理 -> 推論 -> 高速デコード・NMS
  // ==========================================
  Future<void> _processCameraImage(CameraImage cameraImage) async {
    if (_isDetecting || _interpreter == null || !mounted) return;
    _isDetecting = true;

    try {
      if (cameraImage.planes.length < 3) return;

      final payload = _FramePayload(
        width: cameraImage.width,
        height: cameraImage.height,
        yBytes: Uint8List.fromList(cameraImage.planes[0].bytes),
        uBytes: Uint8List.fromList(cameraImage.planes[1].bytes),
        vBytes: Uint8List.fromList(cameraImage.planes[2].bytes),
        yRowStride: cameraImage.planes[0].bytesPerRow,
        uRowStride: cameraImage.planes[1].bytesPerRow,
        vRowStride: cameraImage.planes[2].bytesPerRow,
        uPixelStride: cameraImage.planes[1].bytesPerPixel ?? 1,
        vPixelStride: cameraImage.planes[2].bytesPerPixel ?? 1,
        sensorOrientation: _sensorOrientation,
      );

      final Float32List inputFlat = await compute(_preprocessInIsolate, payload);
      final List<List<List<List<double>>>> inputTensor = [
        List.generate(
          kInputSize,
          (y) {
            final int rowBase = y * kInputSize * 3;
            return List.generate(
              kInputSize,
              (x) {
                final int idx = rowBase + x * 3;
                return [
                  inputFlat[idx],
                  inputFlat[idx + 1],
                  inputFlat[idx + 2],
                ];
              },
            );
          },
        ),
      ];

      final List<List<List<double>>> outputTensor = [
        List.generate(
          kNumChannels,
          (c) => List.generate(
            kNumCandidates,
            (i) => _outputBuffer[c * kNumCandidates + i],
          ),
        ),
      ];

      _interpreter!.run(inputTensor, outputTensor);

      // 推論結果をフラットバッファへ書き戻す
      for (int c = 0; c < kNumChannels; c++) {
        final int base = c * kNumCandidates;
        final row = outputTensor[0][c];
        for (int i = 0; i < kNumCandidates; i++) {
          _outputBuffer[base + i] = row[i];
        }
      }

      final decodeResult = _decodeAndNmsFlat(
        _outputBuffer,
        confThreshold: 0.25,
        iouThreshold: 0.45,
      );

      _applyDetections(decodeResult.detections);
    } catch (e) {
      debugPrint('推論エラー: $e');
    } finally {
      _isDetecting = false;
    }
  }

  double _normalizeScore(double raw) {
    if (raw >= 0.0 && raw <= 1.0) return raw;
    return 1.0 / (1.0 + math.exp(-raw.clamp(-20.0, 20.0)));
  }

  // フラット配置 [c * 8400 + i] から高速デコード・NMS
  ({List<Detection> detections, double maxC0, double maxC1}) _decodeAndNmsFlat(
    Float32List buf, {
    double confThreshold = 0.25,
    double iouThreshold = 0.45,
  }) {
    final candidates = <Detection>[];
    double maxC0 = 0.0;
    double maxC1 = 0.0;

    const int cxOffset = 0;
    const int cyOffset = kNumCandidates;
    const int wOffset = kNumCandidates * 2;
    const int hOffset = kNumCandidates * 3;
    const int c0Offset = kNumCandidates * 4;
    const int c1Offset = kNumCandidates * 5;

    for (int i = 0; i < kNumCandidates; i++) {
      final double c0 = _normalizeScore(buf[c0Offset + i]);
      final double c1 = _normalizeScore(buf[c1Offset + i]);

      if (c0 > maxC0) maxC0 = c0;
      if (c1 > maxC1) maxC1 = c1;

      final int classId = c0 >= c1 ? 0 : 1;
      final double maxScore = c0 >= c1 ? c0 : c1;

      if (maxScore < confThreshold) continue;

      double cx = buf[cxOffset + i];
      double cy = buf[cyOffset + i];
      double w = buf[wOffset + i];
      double h = buf[hOffset + i];

      if (cx <= 1.5 && cy <= 1.5 && w <= 1.5 && h <= 1.5) {
        cx *= kInputSize;
        cy *= kInputSize;
        w *= kInputSize;
        h *= kInputSize;
      }

      final String label =
          classId < kLabels.length ? kLabels[classId] : 'class_$classId';

      candidates.add(
        Detection(
          x1: cx - w * 0.5,
          y1: cy - h * 0.5,
          x2: cx + w * 0.5,
          y2: cy + h * 0.5,
          confidence: maxScore,
          classId: classId,
          label: label,
        ),
      );
    }

    candidates.sort((a, b) => b.confidence.compareTo(a.confidence));
    final selected = <Detection>[];

    for (final det in candidates) {
      bool suppressed = false;
      for (final kept in selected) {
        if (det.classId == kept.classId && _iou(det, kept) > iouThreshold) {
          suppressed = true;
          break;
        }
      }
      if (!suppressed) {
        selected.add(det);
      }
    }

    return (detections: selected, maxC0: maxC0, maxC1: maxC1);
  }

  double _iou(Detection a, Detection b) {
    final double interX1 = a.x1 > b.x1 ? a.x1 : b.x1;
    final double interY1 = a.y1 > b.y1 ? a.y1 : b.y1;
    final double interX2 = a.x2 < b.x2 ? a.x2 : b.x2;
    final double interY2 = a.y2 < b.y2 ? a.y2 : b.y2;

    final double interW = (interX2 - interX1).clamp(0.0, double.infinity);
    final double interH = (interY2 - interY1).clamp(0.0, double.infinity);
    final double interArea = interW * interH;

    final double areaA = (a.x2 - a.x1).clamp(0.0, double.infinity) *
        (a.y2 - a.y1).clamp(0.0, double.infinity);
    final double areaB = (b.x2 - b.x1).clamp(0.0, double.infinity) *
        (b.y2 - b.y1).clamp(0.0, double.infinity);
    final double unionArea = areaA + areaB - interArea;

    return unionArea <= 0 ? 0.0 : interArea / unionArea;
  }

  void _applyDetections(List<Detection> detections) {
    final bool frameDetected = detections.isNotEmpty;
    String currentLabel = 'なし';
    double currentConf = 0.0;

    if (frameDetected) {
      final top = detections.first;
      currentLabel = top.label;
      currentConf = top.confidence;
      _consecutiveHits++;
      _consecutiveMisses = 0;
    } else {
      _consecutiveMisses++;
      _consecutiveHits = 0;
    }

    final bool wasStopSign = _hasStopSign;
    bool nextHasStopSign = _hasStopSign;
    if (_consecutiveHits >= _requiredHits) {
      nextHasStopSign = true;
    } else if (_consecutiveMisses >= _requiredMisses) {
      nextHasStopSign = false;
    }

    // _hasStopSign が false -> true に確定した瞬間のみカウント
    final bool confirmedNewly = !wasStopSign && nextHasStopSign;
    final String activeLabel =
        frameDetected ? currentLabel : (nextHasStopSign ? _detectedLabel : 'なし');
    final double activeConf =
        frameDetected ? currentConf : (nextHasStopSign ? _confidence : 0.0);

    if (!mounted) return;
    setState(() {
      if (confirmedNewly) {
        _detectionCount++;
        _warnedInCurrentDetection = false;
      }
      if (!nextHasStopSign) {
        _warnedInCurrentDetection = false;
      }
      _hasStopSign = nextHasStopSign;
      _detectedLabel = activeLabel;
      _confidence = activeConf;
    });

    if (confirmedNewly) {
      _recordCountEvent(
        'DETECTION',
        label: activeLabel,
        confidence: activeConf,
      );
    }

    _evaluateConditionsAndControlWarning();
  }

  // ==========================================
  // 2条件判定と警告制御
  // ==========================================
  void _evaluateConditionsAndControlWarning() {
    if (_hasStopSign && _isNotDecelerating) {
      if (!_isWarningActive) {
        _startWarning();
      }
    } else {
      if (_isWarningActive) {
        _stopWarning();
      }
    }
  }

  Future<void> _playAlarmSoundOnce() async {
    try {
      await _audioPlayer.stop();
      await _audioPlayer.setReleaseMode(ReleaseMode.stop);
      await _audioPlayer.play(AssetSource(kAlarmAssetPath));
    } catch (e) {
      debugPrint('警告音再生エラー: $e');
    }
  }

  void _startWarning() {
    if (_isWarningActive) return;

    final bool shouldCountWarning = !_warnedInCurrentDetection;

    setState(() {
      _isWarningActive = true;
      _backgroundColor = Colors.red;
      if (shouldCountWarning) {
        _warningCount++;
        _warnedInCurrentDetection = true;
      }
    });

    if (shouldCountWarning) {
      _recordCountEvent(
        'WARNING',
        label: _detectedLabel,
        confidence: _confidence,
      );
      unawaited(_playAlarmSoundOnce());
    }

    _blinkTimer = Timer.periodic(const Duration(milliseconds: 300), (timer) {
      if (!mounted) return;
      setState(() {
        _backgroundColor =
            (_backgroundColor == Colors.red) ? Colors.yellow : Colors.red;
      });
    });
  }

  void _stopWarning() {
    _blinkTimer?.cancel();
    unawaited(_audioPlayer.stop());
    if (!mounted) return;
    setState(() {
      _isWarningActive = false;
      _backgroundColor = Colors.black;
    });
  }

  // ==========================================
  // 画面描画（通常時は最小表示、警告時は巨大な縦書き黒文字「止まれ」）
  // ==========================================
  @override
  Widget build(BuildContext context) {
    final double screenHeight = MediaQuery.of(context).size.height;
    final double charFontSize = (screenHeight * 0.22).clamp(96.0, 220.0);

    return Scaffold(
      backgroundColor: _isWarningActive ? _backgroundColor : Colors.black,
      body: SafeArea(
        child: Center(
          child: _isWarningActive
              ? Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      '止',
                      style: TextStyle(
                        color: Colors.black,
                        fontSize: charFontSize,
                        fontWeight: FontWeight.w900,
                        height: 1.0,
                      ),
                    ),
                    Text(
                      'ま',
                      style: TextStyle(
                        color: Colors.black,
                        fontSize: charFontSize,
                        fontWeight: FontWeight.w900,
                        height: 1.0,
                      ),
                    ),
                    Text(
                      'れ',
                      style: TextStyle(
                        color: Colors.black,
                        fontSize: charFontSize,
                        fontWeight: FontWeight.w900,
                        height: 1.0,
                      ),
                    ),
                  ],
                )
              : const Text(
                  '監視中',
                  style: TextStyle(
                    color: Colors.white24,
                    fontSize: 14,
                    letterSpacing: 4,
                  ),
                ),
        ),
      ),
    );
  }
}