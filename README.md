# Pakshi (पक्षी) — Offline Acoustic Bird Identification

> On-device bioacoustic bird detection and Marathi field guide for **83 Maharashtra target species**, powered by **BirdNET v2.4** and **Dual RBF SVMs (ONNX)**. Runs 100% offline on Android with zero server or internet dependency.

---

## Features

- **100% Offline Inference** — Processes audio recordings directly on Android using `flutter_litert` (BirdNET v2.4 TFLite) and `flutter_onnxruntime` (Dual RBF SVMs).
- **83 Maharashtra Bird Species** — Includes English common names, scientific binomials, Devanagari Marathi names with Roman transliteration, IUCN status, habitat, size, and diet (`assets/data/birds_maharashtra.json`).
- **Long-Duration Field Recording Support** — Streams 48 kHz mono PCM windows from disk (`PcmWindowReader`) and supports recordings up to **15 minutes** (900 seconds) without loading whole files into RAM.
- **Playable Call Intervals & Soundscape Timeline** — Interactive multi-track call timeline with click-to-play interval pills for every detected species.
- **Approximate Acoustic Bout Counting** — Groups nearby detections (`2.0 s` merge gap) and counts separate calling bouts separated by `> 15.0 s`.
- **On-Device A4 PDF Reports** — Generates clean, printable/shareable survey reports listing recording metadata, detected species, bout counts, and call intervals (raw confidence percentages and unthresholded Top-5 filler predictions are hidden from end users).
- **Searchable Offline Field Guide** — Browse and search all 83 species by English, Marathi, or scientific name.

---

## Architecture & Pipeline

The offline mobile engine (`flutter_app/lib/services/offline_svm_service.dart`) executes a three-stage pipeline on-device:

1. **Audio Decoding & Segmentation**
   - Records 48 kHz mono WAV or decodes `.wav`, `.mp3`, `.flac`, `.ogg`, and `.m4a` files on Android via `MediaExtractor` / `MediaCodec` + Kaiser-windowed sinc resampling (`AudioDecoder.kt`).
   - Slices audio into non-overlapping **3.0 s segments** (144,000 samples per segment; trailing remainders `>= 1.5 s` are zero-padded).
2. **Stage 0 — Feature Extraction (`birdnet_v2.4_dual_output_fp32.tflite`)**
   - Runs patched BirdNET v2.4 via `IsolateInterpreter` (`flutter_litert`) to extract a **1024-D** embedding per 3.0 s segment.
   - Applies L2 normalization to every 1024-D segment embedding.
3. **Stage 1 & Stage 2 — Dual RBF SVM Classification (ONNX)**
   - Pools normalized embeddings via concatenated `[mean | max | std]` into a **3072-D** L2-normalized vector.
   - **`recording_svm.onnx`** scores the whole recording for internal species ranking.
   - **`window_svm.onnx`** scans overlapping **5-segment windows (15.0 s, step size 2 segments / 6.0 s)**, applies the `0.20` confidence threshold, merges detections within `2.0 s`, and counts distinct bouts separated by `> 15.0 s`.

---

## Model Components

| Component | Format | Size | Role |
| :--- | :--- | :--- | :--- |
| `birdnet_v2.4_dual_output_fp32.tflite` | TFLite (FP32) | ~50 MB | Extracts 1024-D embeddings per 3 s segment |
| `recording_svm.onnx` | ONNX (`zipmap: False`) | ~24 MB | Whole-recording 3072-D RBF SVM classifier |
| `window_svm.onnx` | ONNX (`zipmap: False`) | ~37 MB | Sliding-window 3072-D temporal detector |
| `label_map.json` | JSON | ~2.2 KB | 83-species class ID mapping (`0..82`) |
| `birds_maharashtra.json` | JSON | Asset | Marathi & taxonomy field guide metadata |

---

## Repository Layout

```text
Bird-Detection-using-Audio/
├── birdear/                       # Core Python package (core.py, detect.py)
├── config/
│   └── species_maharashtra.txt    # Canonical regional species list
├── scripts/                       # Training, evaluation, and export scripts
├── web/app/                       # FastAPI server & static web UI
├── features/                      # Generated embeddings, label maps & metadata
└── flutter_app/                   # Offline Android/Flutter application (Pakshi)
    ├── android/
    │   ├── app/build.gradle.kts   # noCompress for .tflite/.onnx, release config
    │   ├── app/proguard-rules.pro # Keep rules for TFLite & ONNX Runtime JNI
    │   ├── gradle.properties      # 3 GB JVM heap (-Xmx3g) for asset packaging
    │   └── app/src/main/kotlin/com/example/birdear/
    │       ├── MainActivity.kt    # MethodChannel ('birdear/audio_decoder')
    │       └── AudioDecoder.kt    # Native MediaCodec + Kaiser sinc resampler
    ├── assets/
    │   ├── models/                # BirdNET TFLite, Dual SVM ONNX, label_map.json
    │   └── data/                  # birds_maharashtra.json (83 species)
    ├── lib/
    │   ├── main.dart
    │   ├── theme/app_theme.dart
    │   ├── models/                # DetectionResult, PdfReportData, AudioInput
    │   ├── pages/                 # Home, Results, SpeciesDetail, BrowseBirds, PdfPreview
    │   ├── services/              # OfflineSvmService, BirdCatalogService, PdfReportService
    │   └── widgets/               # PakshiSpeciesCard, SoundscapeCard, AudioPlayerCard
    └── test/
        └── pakshi_smoke_test.dart
```

---

## Build & Run (Offline Android App)

### Prerequisites
- **Flutter SDK** 3.x & **Android SDK** (target `arm64-v8a`)
- **Java 17**

### 1. Install Dependencies, Analyze & Test
```bash
cd flutter_app
flutter pub get
flutter analyze
flutter test
```

### 2. Build Release APK (`arm64-v8a`)
```bash
cd flutter_app
flutter build apk --release --target-platform android-arm64
```
The compiled APK is output to:
```text
flutter_app/build/app/outputs/flutter-apk/app-release.apk
```

### Android Build Notes
- **`noCompress += listOf("tflite", "onnx")`** in `android/app/build.gradle.kts` enables Android to memory-map the ~111 MB model files directly from the APK without allocating duplicate heap buffers.
- **`isMinifyEnabled = false` + `proguard-rules.pro`** prevents R8 from stripping JNI callback classes required by `org.tensorflow.lite.*` and `ai.onnxruntime.*`.
- **`org.gradle.jvmargs=-Xmx3g -XX:MaxMetaspaceSize=1g`** in `android/gradle.properties` prevents Gradle daemon OOM terminations when packaging uncompressed models.

---

## Python Backend & Training Pipeline (Optional)

For dataset preparation, embedding extraction, and retraining:

```bash
conda activate birdear
pip install -r requirements.txt
pip install -e .

# 1. Download recordings from Xeno-canto
python scripts/01_download_weak_species.py

# 2. Extract 1024-D BirdNET embeddings
python scripts/02_extract_birdnet_embeddings.py

# 3. Train whole-recording SVM
python scripts/03_train_classifier_head.py

# 4. Train sliding-window temporal SVM
python scripts/04_train_window_svm.py
```

---

## Key Design Decisions

- **No Raw Confidence Percentages in UI or PDF:** Confidence percentages are hidden on `PakshiSpeciesCard`, `SpeciesDetailPage`, and the A4 PDF report to avoid user confusion over calibrated probabilities, while preserving the exact confidence-sorted ranking order.
- **No Unthresholded Top-5 Table in PDF:** Only species meeting the `0.20` sliding-window threshold are reported in the PDF, with their estimated bout counts and call intervals.
- **ASCII Hyphens in PDF Strings:** Built-in Helvetica fonts in `dart_pdf` lack glyphs for Unicode em/en-dashes (`—`, `–`), so ASCII hyphens (`-`) are used to avoid missing-glyph (`☒`) boxes.
- **No `.env`, Build Artifacts, or Raw Audio in Git:** `.env`, `*.wav`, `*.mp3`, `*.apk`, `*.aab`, `flutter_app/build/`, and `flutter_app/.dart_tool/` are excluded via `.gitignore`.
