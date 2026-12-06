import 'dart:async';
import 'package:flutter/material.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';
import 'package:sensors_plus/sensors_plus.dart';
import 'package:audioplayers/audioplayers.dart';

void main() {
  runApp(const MaterialApp(
    home: WarningAppScreen(),
  ));
}

class WarningAppScreen extends StatefulWidget {
  const WarningAppScreen({super.key});

  @override
  State<WarningAppScreen> createState() => _WarningAppScreenState();
}

class _WarningAppScreenState extends State<WarningAppScreen> {
  // ---- 状態管理（コードAで監視するフラグ） ----
  bool _hasStopSign = false;        // 条件1: 一時停止があるか（コードC）
  bool _isNotDecelerating = false;  // 条件2: 減速していないか（コードD）

  // ---- 警告表示用（コードE） ----
  bool _isWarningActive = false;
  Color _backgroundColor = Colors.black;
  Timer? _blinkTimer;
  final AudioPlayer _audioPlayer = AudioPlayer();

  // ---- センサー監視用（コードD） ----
  StreamSubscription<UserAccelerometerEvent>? _accelSubscription;

  @override
  void initState() {
    super.initState();
    _startAccelerationSensor(); // コードD: 加速度センサーの監視開始
  }

  @override
  void dispose() {
    _accelSubscription?.cancel();
    _blinkTimer?.cancel();
    _audioPlayer.dispose();
    super.dispose();
  }

  // ==========================================
  // コードD：加速度センサーで減速有無を判断
  // ==========================================
  void _startAccelerationSensor() {
    _accelSubscription = userAccelerometerEventStream().listen((UserAccelerometerEvent event) {
      double totalAcceleration = event.x.abs() + event.y.abs() + event.z.abs();
      setState(() {
        _isNotDecelerating = totalAcceleration < 1.5; 
      });

      _evaluateConditionsAndControlE(); // コードAの条件チェックを呼び出し
    });
  }

  // ==========================================
  // コードC：YOLOでの一時停止検知結果を受け取る
  // ==========================================
  void _onYoloResult(List<dynamic> results) {
    bool detected = false;
    for (var result in results) {
      if ((result.tag == 'stop_sign' || result.tag == 'stop_jimen') && result.confidence > 0.6) {
        detected = true;
        break;
      }
    }

    setState(() {
      _hasStopSign = detected;
    });

    _evaluateConditionsAndControlE(); // コードAの条件チェックを呼び出し
  }

  // ==========================================
  // コードA：2つの条件を満たしたか判定し、コードEを制御
  // ==========================================
  void _evaluateConditionsAndControlE() {
    // 条件: 「一時停止がある」かつ「減速していない」
    if (_hasStopSign && _isNotDecelerating) {
      if (!_isWarningActive) {
        _startCodeE(); // コードE起動
      }
    } else {
      if (_isWarningActive) {
        _stopCodeE();  // 条件外になったら警告停止
      }
    }
  }

  // ==========================================
  // コードE：画面の赤黄点滅と警告音の起動
  // ==========================================
  void _startCodeE() {
    setState(() {
      _isWarningActive = true;
    });

    // 画面を赤と黄色に交互に点滅させるタイマー
    _blinkTimer = Timer.periodic(const Duration(milliseconds: 300), (timer) {
      setState(() {
        _backgroundColor = (_backgroundColor == Colors.red) ? Colors.yellow : Colors.red;
      });
    });
  }

  void _stopCodeE() {
    _blinkTimer?.cancel();
    _audioPlayer.stop();
    setState(() {
      _isWarningActive = false;
      _backgroundColor = Colors.black;
    });
  }

  // ==========================================
  // 画面描画（コードB：カメラ映像表示を含む）
  // ==========================================
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: _backgroundColor,
      appBar: AppBar(title: const Text('一時停止警告アプリ')),
      body: Stack(
        children: [
          // コードB & C: YOLOViewでカメラ映像を取得しリアルタイム解析
          YOLOView(
            task: YOLOTask.detect,
            modelPath: 'best_float32', // 拡張子（.tflite）を除いたモデル名
            onResult: (results) {
              _onYoloResult(results);
            },
          ),

          // デバッグ用ステータス表示
          Positioned(
            bottom: 20,
            left: 20,
            child: Container(
              color: Colors.black54,
              padding: const EdgeInsets.all(10),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('一時停止検知: ${_hasStopSign ? "あり" : "なし"}',
                      style: const TextStyle(color: Colors.white)),
                  Text('減速状態: ${_isNotDecelerating ? "減速していない" : "減速中"}',
                      style: const TextStyle(color: Colors.white)),
                  Text('警告状態: ${_isWarningActive ? "発動中" : "正常"}',
                      style: const TextStyle(color: Colors.yellow, fontWeight: FontWeight.bold)),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}