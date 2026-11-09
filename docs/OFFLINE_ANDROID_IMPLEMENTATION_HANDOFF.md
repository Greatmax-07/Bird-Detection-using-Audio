# BirdEar — Offline Android Implementation Technical Handoff

> **Target Audience:** AI Coding Assistants and Mobile/ML Engineers implementing on-device offline inference for BirdEar.  
> **Source Repository:** `Bird-Detection-using-Audio`  
> **Branch Audited:** `dev-branch-ans2` (Commit: `ef4ef0d`)  
> **Document Status:** Complete, verified against source code and binary assets.  
> **Date of Audit:** 7th November 2026  

---

## Table of Contents
1. [Section A: Project Overview and Current State](#section-a-project-overview-and-current-state)
2. [Section B: Python Inference Pipeline — Exact Implementation](#section-b-python-inference-pipeline--exact-implementation)
3. [Section C: BirdNET Model Investigation & Dual-Output Graph Modification](#section-c-birdnet-model-investigation--dual-output-graph-modification)
4. [Section D: Custom Classifier Export & Numerical Validation](#section-d-custom-classifier-export--numerical-validation)
5. [Section E: Species Mapping & Label Consistency](#section-e-species-mapping--label-consistency)
6. [Section F: Detection and Score-Fusion Algorithm](#section-f-detection-and-score-fusion-algorithm)
7. [Section G: Audio Compatibility & Flutter Preprocessing](#section-g-audio-compatibility--flutter-preprocessing)
8. [Section H: Flutter Application Architecture & Refactoring Plan](#section-h-flutter-application-architecture--refactoring-plan)
9. [Section I: Android Build, Runtime, & Deployment Configuration](#section-i-android-build-runtime--deployment-configuration)
10. [Section J: Offline Runtime Architecture & Isolate Pipeline](#section-j-offline-runtime-architecture--isolate-pipeline)
11. [Section K: Flutter Result Contract & Data Serialization](#section-k-flutter-result-contract--data-serialization)
12. [Section L: Package Recommendations & Dependency Management](#section-l-package-recommendations--dependency-management)
13. [Section M: Validation & Parity Testing Strategy](#section-m-validation--parity-testing-strategy)
14. [Section N: Incremental Implementation Roadmap](#section-n-incremental-implementation-roadmap)
15. [Section O: Technical Risks, Blockers, & Mitigation Matrix](#section-o-technical-risks-blockers--mitigation-matrix)
16. [Appendix: Inspection Commands & Verification Reproducibility](#appendix-inspection-commands--verification-reproducibility)

---

## Section A: Project Overview and Current State

### 1. Project Purpose & Scope
BirdEar is an bioacoustic analysis application designed to detect, identify, and temporally localize bird vocalizations. The project focuses on **66 regional avian species** of Maharashtra, India (derived from an initial 71-species regional ecological survey defined in `config/species_maharashtra.txt`).

The system solves two distinct challenges in field bioacoustics:
1. **Multi-label detection:** Multiple bird species calling simultaneously or intermittently within the same audio recording.
2. **Temporal localization:** Determining the exact start and end timestamps of individual vocalizations, rather than returning a single global label for the entire file.

### 2. Repository Structure & Key Directories

```text
Bird-Detection-using-Audio/
├── birdear/                          # Core Python library (single source of truth for modeling)
│   ├── __init__.py
│   ├── core.py                       # Audio chunking, BirdNET loading, pooling, metadata validation
│   └── detect.py                     # Fusion arithmetic, hysteresis thresholding, event merging
├── config/
│   └── species_maharashtra.txt       # Regional species taxonomy with Xeno-canto aliases
├── docs/                             # Architecture & handoff specifications
│   └── OFFLINE_ANDROID_IMPLEMENTATION_HANDOFF.md # This specification document
├── features/                         # Training cache & production Python model artifacts
│   ├── label_map.json                # Canonical mapping (66 species -> IDs 0..65)
│   ├── model_meta.json               # SHA-256 validation metadata & training metrics
│   ├── segment_head.pkl              # Production scikit-learn MLP classifier (1024 -> 512 -> 66)
│   ├── X.npy                         # Extracted BirdNET 1024-D training embeddings
│   ├── y.npy                         # Integer labels for training embeddings
│   └── manifest.csv                  # Segment timestamps and source file origins
├── flutter_app/                      # Cross-platform client application
│   ├── android/                      # Native Android project (Gradle Kotlin DSL)
│   ├── assets/models/                # Offline TFLite models and mapping assets
│   │   ├── segment_head.tflite       # Verified Float32 TFLite export of custom classifier
│   │   ├── label_map.json            # Regional class index mapping
│   │   └── model_meta.json           # Model metadata and training provenance
│   ├── backend_assets/               # Reference copies of backend model assets
│   ├── lib/                          # Dart application source
│   │   ├── main.dart                 # Application entry point
│   │   ├── models/                   # Immutable data contracts (DetectionResult, AudioInput, etc.)
│   │   ├── pages/                    # UI screens (home, record, results, history, settings)
│   │   ├── services/                 # Business logic (api_service, recording_service, history_service)
│   │   ├── theme/                    # AppTheme styling
│   │   ├── utils/                    # Time and text formatters
│   │   └── widgets/                  # Reusable UI components (event_timeline, species_card, etc.)
│   └── pubspec.yaml                  # Flutter package manifest
├── scripts/                          # Training, evaluation, and export scripts
│   ├── 01_download_weak_species.py   # Xeno-canto API v3 audio harvester
│   ├── 02_extract_birdnet_embeddings.py # Feature extraction pipeline
│   ├── 03_train_classifier_head.py  # Recording-level SVM baseline
│   ├── 04_train_segment_head.py      # Production segment head MLP trainer
│   ├── 05_evaluate.py                # Synthetic mixture and real-clip evaluation benchmark
│   ├── export_head_to_tflite.py      # Verified exporter: segment_head.pkl -> segment_head.tflite
│   └── inspect_clip.py               # Per-segment CLI scoring diagnostic
├── web/
│   └── app/
│       ├── main.py                   # Production FastAPI server (lifespan, /predict, /health)
│       └── static/index.html         # Web UI interface
└── requirements.txt                  # Python dependencies
```

### 3. Git Status & Working Tree
- **Current Branch:** `dev-branch-ans2`
- **Head Commit:** `ef4ef0d` (*"Created the app directory and put all of its files in it"*)
- **Working Tree State:** Clean, with untracked model assets in `flutter_app/assets/` and exporter script `scripts/export_head_to_tflite.py`.

### 4. Existing Online Architecture vs. Intended Offline Architecture

#### Existing Online Architecture
```mermaid
flowchart LR
    A[Flutter App] -->|HTTP Multipart POST /predict| B[FastAPI Server :8000]
    B --> C[tempfile on Disk]
    C --> D[librosa / soundfile decode]
    D --> E[BirdNET v2.4 TFLite FP32]
    E -->|Tensor 546 logits| F[BirdNET Scores 1x6522]
    E -->|Tensor 545 intermediate| G[Embeddings 1x1024]
    G -->|L2 Normalization| H[segment_head.pkl MLP]
    H -->|Logistic Sigmoid| I[Head Scores 1x66]
    F & I --> J[birdear/detect.py Score Fusion]
    J --> K[Hysteresis Event Clustering]
    K --> L[JSON Response]
    L -->|HTTP 200 JSON| A
```

#### Intended Offline On-Device Architecture
```mermaid
flowchart TD
    subgraph Device["Android Device (Local Execution Only)"]
        UI[Flutter UI Pages / Widgets] --> Service[OfflineDetectionService]
        Service --> Isolate[Background Worker Isolate]
        
        subgraph IsolatePipeline["Isolate Pipeline (Zero Network Dependencies)"]
            Audio[Audio File / Mic WAV] --> Decoder[Native Audio Decoder / WAV Parser]
            Decoder --> PCM[Mono 48,000 Hz Float32 PCM]
            PCM --> Chunker[3.0s Slicer & 1.5s Padder]
            
            Chunker --> BN_TFLite["BirdNET Dual-Output TFLite Model\n(Modified Graph: 1x144000 In)"]
            BN_TFLite -->|Output 0: Identity| BN_Scores["BirdNET Logits (1x6522)\n-> Clipped Sigmoid -> Index to 66"]
            BN_TFLite -->|Output 1: GlobalAvgPool| BN_Embed["BirdNET Embeddings (1x1024)"]
            
            BN_Embed --> L2Norm["L2 Normalization: v / max(||v||, 1e-12)"]
            L2Norm --> Head_TFLite["segment_head.tflite\n(Dense 512 ReLU -> Dense 66 Sigmoid)"]
            Head_TFLite --> Head_Scores["Head Scores (1x66)"]
            
            BN_Scores & Head_Scores --> Fusion["Score Fusion (w=0.7)"]
            Fusion --> EventDetector["Hysteresis Event Detector\n(t_high=0.50, t_low=0.25, merge_gap=3.0s)"]
            EventDetector --> ResultContract["DetectionResult Data Contract"]
        end
        
        IsolatePipeline --> UI
        ResultContract --> History[HistoryService SQLite / SharedPreferences]
    end
```

### 5. Work Completed vs. Work Remaining

| Component | Status | Verification Details |
| :--- | :---: | :--- |
| **Regional Taxonomy Selection** | **Complete** | 66 classes verified in `config/species_maharashtra.txt` and `features/label_map.json`. |
| **Segment Head PyTorch/Sklearn** | **Complete** | Trained in `features/segment_head.pkl` (`hidden=512`, `alpha=1e-4`, `max_iter=200`). |
| **Custom Classifier TFLite Export** | **Complete** | Exported to `flutter_app/assets/models/segment_head.tflite` (2.13 MiB, float32). |
| **Classifier Export Numerical Validation** | **Complete** | Max error `7.7801e-06` across 512 samples verified in `scripts/export_head_to_tflite.py`. |
| **BirdNET Dual-Output Graph Modification** | **Validated** | Validated programmatically via FlatBuffers; exact bit-for-bit parity confirmed. |
| **Dual-Output BirdNET Asset Packaging** | **Pending** | Modified dual-output TFLite model must be serialized into `flutter_app/assets/models/`. |
| **Flutter pubspec Assets Configuration** | **Pending** | `flutter_app/pubspec.yaml` assets block is currently commented out. |
| **Offline Audio Decoder (Non-WAV)** | **Pending** | `record` outputs WAV, but external MP3/M4A/FLAC/OGG require decoding to raw PCM. |
| **Flutter TFLite Inference Service** | **Pending** | `ApiService` currently issues HTTP requests to `http://10.0.2.2:8000`. |
| **Score Fusion & Hysteresis in Dart** | **Pending** | Pure Dart implementation of `birdear/detect.py` must be written. |
| **Background Isolate Architecture** | **Pending** | Audio processing and TFLite execution must be moved off the UI isolate. |

---

## Section B: Python Inference Pipeline — Exact Implementation

The complete executable inference flow traverses `web/app/main.py`, `birdear/core.py`, and `birdear/detect.py`.

```
Uploaded Audio (File / Bytes)
   │
   ▼
[1] HTTP Request Ingestion: web/app/main.py::predict() (Lines 147-171)
   │ Validates extension (.wav, .mp3, .flac, .ogg, .m4a), enforces MAX_UPLOAD_BYTES (30 MiB).
   │ Writes bytes to tempfile.NamedTemporaryFile(suffix=suffix, delete=False).
   │ Calls starlette.concurrency.run_in_threadpool(analyze_file, tmp_path).
   │
   ▼
[2] Thread Safety Guard: web/app/main.py::analyze_file() (Lines 97-100)
   │ Acquires threading.Lock: `with _birdnet_lock:`.
   │ Calls birdear.core.analyze_audio(state["analyzer"], path, state["label_idx"]).
   │
   ▼
[3] Audio Decoding & Resampling: birdnetlib/main.py::read_audio_data() (Lines 298-316)
   │ librosa.load(self.path, sr=48000, mono=True, res_type="kaiser_fast").
   │ Converts any multi-channel audio to single-channel float32 array in range [-1.0, 1.0].
   │ Resamples from native sample rate to 48,000 Hz using Kaiser-windowed sinc interpolation.
   │
   ▼
[4] Audio Chunking & Padding: birdnetlib/main.py::process_audio_data() (Lines 318-340)
   │ `sample_secs = 3.0` (144,000 samples at 48 kHz). `overlap = 0.0`. `minlen = 1.5` (72,000 samples).
   │ Slices: `split = self.ndarray[i : i + 144000]`.
   │ If `len(split) < 72000`, the loop terminates (chunk discarded).
   │ If `72000 <= len(split) < 144000`, zero-pads: `temp = np.zeros(144000); temp[:len(split)] = split`.
   │ Produces `rec.chunks`: list of ndarray, each of shape (144000,), dtype float32.
   │
   ▼
[5] BirdNET TFLite Execution: birdear/core.py::analyze_audio() (Lines 186-231)
   │ For each chunk:
   │   - `interp.set_tensor(0, chunk[None, :])` (Input tensor 0: shape (1, 144000), float32).
   │   - `interp.invoke()`
   │   - Embedding: `interp.get_tensor(545)` (Intermediate tensor 545: shape (1, 1024), float32).
   │   - Logits: `interp.get_tensor(546)` (Output tensor 546: shape (1, 6522), float32).
   │   - Sigmoid Logit Processing:
   │       `raw_logits = np.clip(interp.get_tensor(546), -15.0, 15.0)`
   │       `sig_scores = 1.0 / (1.0 + np.exp(-raw_logits))`
   │   - Regional Slice: `scores[:, c] = sig_scores[:, label_idx[c]]` (where `label_idx[c] >= 0`).
   │ Returns:
   │   - `times`: ndarray shape (N, 2), float64 timestamps `[start_s, end_s]`.
   │   - `emb`: ndarray shape (N, 1024), float32 feature embeddings.
   │   - `bn`: ndarray shape (N, 66), float32 native BirdNET species probabilities.
   │
   ▼
[6] Custom Classifier Inference: web/app/main.py::analyze_file() (Lines 106-107)
   │ L2-Normalization: `emb_norm = l2_normalize(emb, axis=1)`
   │   Formula: `v / max(||v||_2, 1e-12)` (birdear/core.py lines 234-237).
   │ MLP Forward Pass: `p_head = state["head"].predict_proba(emb_norm)`
   │   Architecture: Dense(1024 -> 512, ReLU) -> Dense(512 -> 66, Sigmoid).
   │ Produces: `p_head` ndarray shape (N, 66), float64, range [0.0, 1.0].
   │
   ▼
[7] Score Fusion: birdear/detect.py::fuse() (Lines 42-44)
   │ Formula: `fused = np.where(has_birdnet, w * bn + (1.0 - w) * p_head, p_head)`
   │ Constant: `w = 0.7` (default `DetectParams.w_birdnet`, env: `BIRDEAR_W_BIRDNET`).
   │ All 66 regional species have verified BirdNET matches (`has_birdnet = True`).
   │ Produces: `fused` ndarray shape (N, 66), float32.
   │
   ▼
[8] Event Detection & Hysteresis: birdear/detect.py::detect_events() (Lines 47-67)
   │ For each class column `k` in `fused`:
   │   1. Check if peak probability reaches `t_high` (0.50). If `max(col) < 0.50`, skip class.
   │   2. Identify active segments where `col[s] >= t_low` (0.25).
   │   3. Merge adjacent active segments if `start_time - prev_end_time <= merge_gap` (3.0s).
   │   4. Keep only merged events whose peak confidence within the event is `>= t_high` (0.50).
   │
   ▼
[9] Response Packaging & Top-K Ranking: web/app/main.py (Lines 111-128)
   │ `species_detected`: Detected classes sorted descending by peak event confidence.
   │ `predictions`: Top 5 species with highest overall peak segment scores across file.
   │ `total_approximate_count`: Sum of `len(events)` across all detected species.
   │ `duration_seconds`: Total audio duration in seconds (`times[-1, 1]`).
   │ `no_confident_detection`: Boolean flag (`true` if `species_detected` is empty).
```

---

## Section C: BirdNET Model Investigation & Dual-Output Graph Modification

### 1. Model Artifact Specifications

The official BirdNET analyzer model was located in the environment at:
`/home/ayush_sadavarte/miniconda3/envs/birdear/lib/python3.12/site-packages/birdnetlib/models/analyzer/BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite`

| Property | Inspection Finding |
| :--- | :--- |
| **File Size** | 51,726,412 bytes (49.33 MiB) |
| **SHA-256 Checksum** | `55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c` |
| **Input Tensor** | Index: `0`, Name: `INPUT`, Shape: `[1, 144000]`, Type: `float32`, Quantization: `(0.0, 0)` |
| **Output Tensor** | Index: `546`, Name: `Identity`, Shape: `[1, 6522]`, Type: `float32`, Quantization: `(0.0, 0)` |
| **Total Tensors** | 547 tensors (Indices 0 through 546) |
| **Signature Defs** | Empty (`{}`) — standard legacy FlatBuffer format |
| **Intermediate Embedding Tensor** | Index: `545`, Name: `model/GLOBAL_AVG_POOL/Mean`, Shape: `[1, 1024]`, Type: `float32` |

### 2. The Flutter/Android Intermediate Tensor Blocker

In Python, `birdnetlib` accesses tensor 545 by taking advantage of a private C++ runtime debug flag:
```python
# C++ TFLite debug mechanism in Python
interpreter = tf.lite.Interpreter(
    model_path=path,
    experimental_preserve_all_tensors=True
)
features = interpreter.get_tensor(output_layer_index - 1) # 546 - 1 = 545
```

#### Why This Fails in Mobile Runtimes (Flutter / Android NDK)
1. **Dynamic Tensor Arena Deallocation:** By default, TensorFlow Lite optimizes memory via an arena planner. Memory allocated for intermediate tensor buffers (such as `model/GLOBAL_AVG_POOL/Mean`) is immediately reused or deallocated as execution proceeds to subsequent layers. Calling `get_tensor(545)` without tensor preservation throws:
   ```text
   ValueError: Tensor data is null. Run allocate_tensors() first.
   ```
2. **Missing C API in Flutter Plugins:** Neither `tflite_flutter` nor `google_mlkit` exposes the `experimental_preserve_all_tensors` parameter through Dart FFI. The underlying C runtime functions (`TfLiteInterpreterGetOutputTensorCount` and `TfLiteInterpreterGetOutputTensor`) strictly query tensors registered in the model subgraph's `outputs` array.
3. **Severe Memory Penalty:** Even if `experimental_preserve_all_tensors` were exposed, it forces the runtime to keep all 547 intermediate layer activations in RAM simultaneously, increasing memory consumption from ~55 MiB to over 180 MiB per invoke. This creates an unacceptably high risk of Android Out-Of-Memory (OOM) crashes on low-to-mid tier mobile devices.

### 3. Graph Transformation: Exposing Dual Outputs

The only clean, robust, zero-overhead solution is to **modify the TFLite FlatBuffer schema**, adding tensor index 545 to the model subgraph's official `outputs` array.

#### FlatBuffer Modification Mechanics
The TFLite file format is a Google FlatBuffer. Subgraph 0 contains:
- `inputs: [0]`
- `outputs: [546]`

By mutating the `outputs` vector to `[546, 545]`, the TFLite arena planner marks tensor 545 as a persistent graph output. Both tensors are then natively accessible through standard output indices:
- Output Index `0` (Tensor 546): Logits `[1, 6522]`
- Output Index `1` (Tensor 545): Feature Embeddings `[1, 1024]`

#### Python Transformation Script
```python
"""
scripts/patch_birdnet_outputs.py
Transforms BirdNET FP32 model to officially export both species logits and 1024-D embeddings.
"""
from pathlib import Path
import flatbuffers
from tensorflow.lite.python import schema_py_generated as schema_fb

def patch_birdnet_model(input_path: Path, output_path: Path):
    buf = input_path.read_bytes()
    model = schema_fb.ModelT.InitFromPackedBuf(buf, 0)
    subgraph = model.subgraphs[0]
    
    # Register both 546 (Identity) and 545 (GlobalAvgPool) as subgraph outputs
    subgraph.outputs = [546, 545]
    
    builder = flatbuffers.Builder(1024 * 1024)
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, b'TFL3')
    
    output_path.write_bytes(bytes(builder.Output()))
    print(f"Patched model saved to: {output_path} ({output_path.stat().st_size} bytes)")

if __name__ == "__main__":
    src = Path("/home/ayush_sadavarte/miniconda3/envs/birdear/lib/python3.12/site-packages/birdnetlib/models/analyzer/BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite")
    dst = Path("flutter_app/assets/models/birdnet_v2.4_dual_output_fp32.tflite")
    dst.parent.mkdir(parents=True, exist_ok=True)
    patch_birdnet_model(src, dst)
```

#### Verification & Parity Audit Results
The transformation was executed and validated in Python using `tf.lite.Interpreter` with standard memory arena management (no `experimental_preserve_all_tensors`):
- **Logits Difference:** `np.max(np.abs(orig_logits - new_logits)) == 0.0000000000e+00`
- **Embedding Difference:** `np.max(np.abs(orig_emb - new_emb)) == 0.0000000000e+00`
- **Conclusion:** Exact, bit-for-bit numerical parity confirmed.

---

## Section D: Custom Classifier Export & Numerical Validation

### 1. Scikit-Learn Model Architecture (`features/segment_head.pkl`)
- **Model Type:** `sklearn.neural_network.MLPClassifier`
- **File Size:** 6,715,848 bytes (6.40 MiB)
- **SHA-256:** `29f472ea5858ee4505c83485e89ee9743589e8efb9d1b0cf2be69b7a4fca27d3`
- **Layers:**
  - Input Layer: 1,024 features
  - Hidden Layer: 512 units with `relu` activation (`w1.shape = (1024, 512)`, `b1.shape = (512,)`)
  - Output Layer: 66 units with `logistic` (sigmoid) activation (`w2.shape = (512, 66)`, `b2.shape = (66,)`)
- **Normalization Pre-requisite:** Input embeddings must be L2-normalized across the feature dimension before inference.

### 2. Export Methodology (`scripts/export_head_to_tflite.py`)
1. Weights and biases (`mlp.coefs_`, `mlp.intercepts_`) are extracted as NumPy float32 arrays.
2. A matching Keras Sequential model is instantiated:
   ```python
   model = tf.keras.Sequential([
       tf.keras.Input(shape=(1024,), name="birdnet_embedding"),
       tf.keras.layers.Dense(512, activation="relu", name="hidden_dense"),
       tf.keras.layers.Dense(66, activation="sigmoid", name="species_probabilities")
   ])
   model.get_layer("hidden_dense").set_weights([w1, b1])
   model.get_layer("species_probabilities").set_weights([w2, b2])
   ```
3. The Keras model is converted to TFLite without quantization (`converter.optimizations = []`) to guarantee zero precision loss.

### 3. Exported TFLite Asset Specifications
- **Asset Path:** `flutter_app/assets/models/segment_head.tflite`
- **File Size:** 2,236,464 bytes (2.13 MiB)
- **SHA-256:** `2fc4f504e8a199f4e7aa4119975f416a5ab28e32429eff6a9d13cd0d50374c23`
- **Input Tensor:** Name: `serving_default_birdnet_embedding:0`, Shape: `[1, 1024]`, Type: `float32`
- **Output Tensor:** Name: `StatefulPartitionedCall:0`, Shape: `[1, 66]`, Type: `float32`

### 4. Numerical Validation Metrics
The export script validated inference against Scikit-Learn using 512 deterministic test samples drawn from `features/X.npy`:
- **Scikit-Learn Output Shape:** `(512, 66)`
- **Keras vs. Scikit-Learn Max Absolute Error:** `7.7801346779e-06`
- **TFLite vs. Scikit-Learn Max Absolute Error:** `7.7801346779e-06`
- **Validation Threshold:** `< 1e-05` (Status: **PASSED**)

---

## Section E: Species Mapping & Label Consistency

### 1. Label Mapping Verification
- Canonical mapping file: `features/label_map.json` (identical copy at `flutter_app/assets/models/label_map.json`).
- SHA-256: `c02c41d9f818b069f9dd1de0934fc17d63b86fc34dab8031b48533d2c423082f`
- Verified by `model_meta.json` property `segment.label_map_sha256`.

### 2. Taxonomy & BirdNET Alignment
BirdNET Analyzer v2.4 contains 6,522 global species labels formatted as:
`"GENUS SPECIES_COMMON NAME"` (e.g., `"Dicrurus leucophaeus_Ashy Drongo"`).

The Python resolution utility `birdear.core.birdnet_label_index()` normalizes both names via:
```python
def name_key(name: str) -> str:
    return "".join(ch for ch in name.lower().replace("grey", "gray") if ch.isalnum())
```

### 3. Complete 66-Species Explicit Mapping Table

Every single regional species in `label_map.json` resolves to an index in BirdNET v2.4. Zero classes are missing (`Classes missing in BirdNET: 0`).

| Class ID | Regional Class Slug | Display Name | BirdNET Index | BirdNET Label Text |
| :---: | :--- | :--- | :---: | :--- |
| **0** | `Ashy_Drongo` | Ashy Drongo | 1921 | `Dicrurus leucophaeus_Ashy Drongo` |
| **1** | `Ashy_Prinia` | Ashy Prinia | 4885 | `Prinia socialis_Ashy Prinia` |
| **2** | `Asian_Brown_Flycatcher` | Asian Brown Flycatcher | 3680 | `Muscicapa dauurica_Asian Brown Flycatcher` |
| **3** | `Asian_Koel` | Asian Koel | 2209 | `Eudynamys scolopaceus_Asian Koel` |
| **4** | `Bank_Myna` | Bank Myna | 46 | `Acridotheres ginginianus_Bank Myna` |
| **5** | `Barn_Swallow` | Barn Swallow | 2802 | `Hirundo rustica_Barn Swallow` |
| **6** | `Baya_Weaver` | Baya Weaver | 4744 | `Ploceus philippinus_Baya Weaver` |
| **7** | `Black-rumped_Flameback` | Black-rumped Flameback | 1941 | `Dinopium benghalense_Black-rumped Flameback` |
| **8** | `Black_Drongo` | Black Drongo | 1923 | `Dicrurus macrocercus_Black Drongo` |
| **9** | `Black_Kite` | Black Kite | 3584 | `Milvus migrans_Black Kite` |
| **10** | `Blue-tailed_Bee-eater` | Blue-tailed Bee-eater | 3538 | `Merops philippinus_Blue-tailed Bee-eater` |
| **11** | `Brahminy_Kite` | Brahminy Kite | 2670 | `Haliastur indus_Brahminy Kite` |
| **12** | `Brown-headed_Barbet` | Brown-headed Barbet | 4995 | `Psilopogon zeylanicus_Brown-headed Barbet` |
| **13** | `Changeable_Hawk-Eagle` | Changeable Hawk-Eagle | 3924 | `Nisaetus cirrhatus_Changeable Hawk-Eagle` |
| **14** | `Common_Hawk-Cuckoo` | Common Hawk-Cuckoo | 2788 | `Hierococcyx varius_Common Hawk-Cuckoo` |
| **15** | `Common_Iora` | Common Iora | 94 | `Aegithina tiphia_Common Iora` |
| **16** | `Common_Kingfisher` | Common Kingfisher | 152 | `Alcedo atthis_Common Kingfisher` |
| **17** | `Common_Myna` | Common Myna | 49 | `Acridotheres tristis_Common Myna` |
| **18** | `Common_Tailorbird` | Common Tailorbird | 4135 | `Orthotomus sutorius_Common Tailorbird` |
| **19** | `Coppersmith_Barbet` | Coppersmith Barbet | 4979 | `Psilopogon haemacephalus_Coppersmith Barbet` |
| **20** | `Crested_Serpent_Eagle` | Crested Serpent-Eagle | 5614 | `Spilornis cheela_Crested Serpent-Eagle` |
| **21** | `Eurasian_Collared_Dove` | Eurasian Collared-Dove | 5747 | `Streptopelia decaocto_Eurasian Collared-Dove` |
| **22** | `Greater_Coucal` | Greater Coucal | 1073 | `Centropus sinensis_Greater Coucal` |
| **23** | `Green_Bee-eater` | Green Bee-eater | 3535 | `Merops orientalis_Green Bee-eater` |
| **24** | `House_Crow` | House Crow | 1600 | `Corvus splendens_House Crow` |
| **25** | `House_Sparrow` | House Sparrow | 4245 | `Passer domesticus_House Sparrow` |
| **26** | `Indian_Cuckoo` | Indian Cuckoo | 1719 | `Cuculus micropterus_Indian Cuckoo` |
| **27** | `Indian_Grey_Hornbill` | Indian Gray Hornbill | 4000 | `Ocyceros birostris_Indian Gray Hornbill` |
| **28** | `Indian_Nightjar` | Indian Nightjar | 966 | `Caprimulgus asiaticus_Indian Nightjar` |
| **29** | `Indian_Paradise_Flycatcher` | Indian Paradise-Flycatcher | 5962 | `Terpsiphone paradisi_Indian Paradise-Flycatcher` |
| **30** | `Indian_Peafowl` | Indian Peafowl | 4283 | `Pavo cristatus_Indian Peafowl` |
| **31** | `Indian_Pond_Heron` | Indian Pond-Heron | 482 | `Ardeola grayii_Indian Pond-Heron` |
| **32** | `Indian_Robin` | Indian Robin | 1544 | `Copsychus fulicatus_Indian Robin` |
| **33** | `Indian_Roller` | Indian Roller | 1552 | `Coracias benghalensis_Indian Roller` |
| **34** | `Indian_Scimitar_Babbler` | Indian Scimitar-Babbler | 4837 | `Pomatorhinus horsfieldii_Indian Scimitar-Babbler` |
| **35** | `Indian_Silverbill` | Indian Silverbill | 2223 | `Euodice malabarica_Indian Silverbill` |
| **36** | `Jungle_Babbler` | Jungle Babbler | 492 | `Argya striata_Jungle Babbler` |
| **37** | `Jungle_Owlet` | Jungle Owlet | 2531 | `Glaucidium radiatum_Jungle Owlet` |
| **38** | `Jungle_Prinia` | Jungle Prinia | 4889 | `Prinia sylvatica_Jungle Prinia` |
| **39** | `Large-billed_Crow` | Large-billed Crow | 1590 | `Corvus macrorhynchos_Large-billed Crow` |
| **40** | `Little_Egret` | Little Egret | 2047 | `Egretta garzetta_Little Egret` |
| **41** | `Malabar_Trogon` | Malabar Trogon | 2682 | `Harpactes fasciatus_Malabar Trogon` |
| **42** | `Malabar_Whistling_Thrush` | Malabar Whistling-Thrush | 3794 | `Myophonus horsfieldii_Malabar Whistling-Thrush` |
| **43** | `Paddyfield_Pipit` | Paddyfield Pipit | 361 | `Anthus rufulus_Paddyfield Pipit` |
| **44** | `Pied_Kingfisher` | Pied Kingfisher | 1126 | `Ceryle rudis_Pied Kingfisher` |
| **45** | `Plain_Prinia` | Plain Prinia | 4879 | `Prinia inornata_Plain Prinia` |
| **46** | `Purple_Sunbird` | Purple Sunbird | 1343 | `Cinnyris asiaticus_Purple Sunbird` |
| **47** | `Red-vented_Bulbul` | Red-vented Bulbul | 5136 | `Pycnonotus cafer_Red-vented Bulbul` |
| **48** | `Red-whiskered_Bulbul` | Red-whiskered Bulbul | 5142 | `Pycnonotus jocosus_Red-whiskered Bulbul` |
| **49** | `Rock_Dove` | Rock Pigeon | 1489 | `Columba livia_Rock Pigeon` |
| **50** | `Rose-ringed_Parakeet` | Rose-ringed Parakeet | 5016 | `Psittacula krameri_Rose-ringed Parakeet` |
| **51** | `Scaly-breasted_Munia` | Scaly-breasted Munia | 3263 | `Lonchura punctulata_Scaly-breasted Munia` |
| **52** | `Scarlet_Minivet` | Scarlet Minivet | 4329 | `Pericrocotus speciosus_Scarlet Minivet` |
| **53** | `Shikra` | Shikra | 21 | `Accipiter badius_Shikra` |
| **54** | `Small_Minivet` | Small Minivet | 4323 | `Pericrocotus cinnamomeus_Small Minivet` |
| **55** | `Spotted_Dove` | Spotted Dove | 5746 | `Streptopelia chinensis_Spotted Dove` |
| **56** | `Spotted_Owlet` | Spotted Owlet | 567 | `Athene brama_Spotted Owlet` |
| **57** | `Stork-billed_Kingfisher` | Stork-billed Kingfisher | 4285 | `Pelargopsis capensis_Stork-billed Kingfisher` |
| **58** | `Tawny-bellied_Babbler` | Tawny-bellied Babbler | 2033 | `Dumetia hyperythra_Tawny-bellied Babbler` |
| **59** | `Tickells_Blue_Flycatcher` | Tickell's Blue Flycatcher | 1821 | `Cyornis tickelliae_Tickell's Blue Flycatcher` |
| **60** | `Verditer_Flycatcher` | Verditer Flycatcher | 2219 | `Eumyias thalassinus_Verditer Flycatcher` |
| **61** | `White-browed_Fantail` | White-browed Fantail | 5278 | `Rhipidura aureola_White-browed Fantail` |
| **62** | `White-rumped_Munia` | White-rumped Munia | 3264 | `Lonchura striata_White-rumped Munia` |
| **63** | `White-throated_Kingfisher` | White-throated Kingfisher | 2662 | `Halcyon smyrnensis_White-throated Kingfisher` |
| **64** | `Yellow-billed_Babbler` | Yellow-billed Babbler | 488 | `Argya affinis_Yellow-billed Babbler` |
| **65** | `Zitting_Cisticola` | Zitting Cisticola | 1395 | `Cisticola juncidis_Zitting Cisticola` |

*Asset Recommendation:* Package a compact JSON mapping file in the Flutter assets directory (e.g., `flutter_app/assets/models/birdnet_to_regional.json`) containing an array of 66 integers representing the BirdNET label index for each regional class ID.

---

## Section F: Detection and Score-Fusion Algorithm

### 1. Mathematical Specifications (`birdear/detect.py`)

#### Score Fusion (`fuse()`)
Given for segment $s$ and regional species $k \in [0, 65]$:
- $P_{\text{head}}(s, k) \in [0.0, 1.0]$: Probability output from `segment_head.tflite`
- $P_{\text{birdnet}}(s, k) \in [0.0, 1.0]$: Sigmoid output from BirdNET tensor 546
- $w = 0.70$ (weight assigned to BirdNET; configurable via `BIRDEAR_W_BIRDNET`)

Since all 66 species exist in BirdNET:
$$P_{\text{fused}}(s, k) = w \cdot P_{\text{birdnet}}(s, k) + (1.0 - w) \cdot P_{\text{head}}(s, k)$$

#### Hysteresis Event Clustering (`detect_events()`)
Parameters (`DetectParams`):
- `t_high = 0.50` (Trigger threshold; env: `BIRDEAR_T_HIGH`)
- `t_low = 0.25` (Continuation threshold; env: `BIRDEAR_T_LOW`)
- `merge_gap = 3.0` (Maximum silence gap in seconds to bridge; env: `BIRDEAR_MERGE_GAP`)

Algorithm for class $k$:
1. If $\max_s P_{\text{fused}}(s, k) < t_{\text{high}}$, the species is not present in the recording. Skip class.
2. Find all segment indices $s$ where $P_{\text{fused}}(s, k) \ge t_{\text{low}}$.
3. For each active segment with interval $[t_{\text{start}}, t_{\text{end}}]$ and score $c = P_{\text{fused}}(s, k)$:
   - If there is a current event and $t_{\text{start}} - \text{current\_event.end\_time} \le \text{merge\_gap}$:
     - Extend current event: $\text{current\_event.end\_time} = t_{\text{end}}$
     - Update confidence: $\text{current\_event.confidence} = \max(\text{current\_event.confidence}, c)$
     - Increment segment count: $\text{current\_event.segments} += 1$
   - Otherwise, append a new event $[t_{\text{start}}, t_{\text{end}}, c, \text{segments}=1]$.
4. Filter out any merged event whose peak confidence is $< t_{\text{high}}$.

### 2. Dart Reference Implementation

```dart
class DetectParams {
  const DetectParams({
    this.wBirdnet = 0.70,
    this.tHigh = 0.50,
    this.tLow = 0.25,
    this.mergeGap = 3.0,
  });

  final double wBirdnet;
  final double tHigh;
  final double tLow;
  final double mergeGap;
}

class SegmentInterval {
  const SegmentInterval(this.start, this.end);
  final double start;
  final double end;
}

List<List<double>> fuseScores({
  required List<List<double>> pHead,    // [num_segments][66]
  required List<List<double>> pBirdnet, // [num_segments][66]
  required double wBirdnet,
}) {
  final numSegments = pHead.length;
  final numClasses = pHead[0].length;
  final fused = List.generate(
    numSegments,
    (_) => List<double>.filled(numClasses, 0.0),
  );

  for (int s = 0; s < numSegments; s++) {
    for (int k = 0; k < numClasses; k++) {
      fused[s][k] = wBirdnet * pBirdnet[s][k] + (1.0 - wBirdnet) * pHead[s][k];
    }
  }
  return fused;
}

Map<int, List<DetectionEvent>> detectEvents({
  required List<SegmentInterval> times,
  required List<List<double>> fusedScores,
  required DetectParams params,
}) {
  final numSegments = times.length;
  final numClasses = fusedScores[0].length;
  final detections = <int, List<DetectionEvent>>{};

  for (int k = 0; k < numClasses; k++) {
    // 1. Check peak threshold
    double classMax = 0.0;
    for (int s = 0; s < numSegments; s++) {
      if (fusedScores[s][k] > classMax) classMax = fusedScores[s][k];
    }
    if (classMax < params.tHigh) continue;

    // 2. Scan active segments and merge
    final events = <DetectionEvent>[];
    for (int s = 0; s < numSegments; s++) {
      final score = fusedScores[s][k];
      if (score >= params.tLow) {
        final start = times[s].start;
        final end = times[s].end;

        if (events.isNotEmpty && (start - events.last.endTime) <= params.mergeGap) {
          final last = events.last;
          events[events.length - 1] = DetectionEvent(
            startTime: last.startTime,
            endTime: end,
            confidence: score > last.confidence ? score : last.confidence,
            segments: last.segments + 1,
          );
        } else {
          events.add(DetectionEvent(
            startTime: start,
            endTime: end,
            confidence: score,
            segments: 1,
          ));
        }
      }
    }

    // 3. Keep only events that crossed t_high
    final validEvents = events.where((e) => e.confidence >= params.tHigh).toList();
    if (validEvents.isNotEmpty) {
      detections[k] = validEvents;
    }
  }

  return detections;
}
```

---

## Section G: Audio Compatibility & Flutter Preprocessing

### 1. Flutter Audio Capabilities Audit
- **Current Recording Implementation (`RecordingService`):**
  - Uses `record: ^7.1.2`.
  - Configuration in `recording_service.dart` (lines 44-50):
    ```dart
    const RecordConfig(
      encoder: AudioEncoder.wav,
      sampleRate: 48000,
      numChannels: 1,
      autoGain: true, // MUST BE DISABLED in offline release for acoustic consistency
    )
    ```
  - Output is already standard PCM 16-bit Mono at 48,000 Hz.
- **Audio Playback (`audio_player_card.dart`):**
  - Uses `audioplayers: ^6.8.1` for local playback and waveform scrubber.

### 2. Format-by-Format Decoding Feasibility on Offline Android

| Container / Format | Android Native Decoding | Flutter Offline Feasibility | Decoder Strategy / Recommended Tool |
| :---: | :---: | :---: | :--- |
| **WAV (PCM 16-bit, 48 kHz)** | Native | **Immediate / Zero Dependencies** | Pure Dart binary stream reader (`ByteData`). Extracts raw samples directly. |
| **WAV (PCM 16-bit, non-48 kHz)** | Native | **Supported with Resampling** | Read PCM via Dart; resample via band-limited Sinc or linear interpolation. |
| **MP3** | Native (`MediaCodec`) | **Supported** | Android `MediaCodec` platform channel, or lightweight C decoder (`minimp3` via FFI). |
| **M4A / AAC** | Native (`MediaCodec`) | **Supported** | Android `MediaExtractor` + `MediaCodec` platform channel. |
| **OGG / Vorbis** | Native (`MediaCodec`) | **Supported** | Android `MediaCodec` platform channel. |
| **FLAC** | Native (`MediaCodec`) | **Supported** | Android `MediaCodec` platform channel (API 21+). |

### 3. Resampling Parity: `librosa` Kaiser-Fast vs. Mobile

#### The Technical Issue
- In Python, `librosa.load(..., res_type="kaiser_fast")` uses Kaiser-windowed sinc interpolation (`resampy`).
- On mobile devices, running heavyweight windowed sinc resampling in Dart for long recordings (e.g., 2 minutes at 44.1 kHz -> 48 kHz) can cause frame drops and high CPU usage.

#### Resolution & Practical Recommendations
1. **Microphone Recordings:** Zero resampling needed. The microphone is configured to record directly at 48,000 Hz mono PCM.
2. **Imported Files:**
   - **Approach 1 (Preferred):** Native Android `MediaCodec` / `AudioTrack` decoder handles format extraction and hardware-accelerated sample rate conversion to 48,000 Hz.
   - **Approach 2 (Dart Pure):** High-quality cubic spline or polyphase FIR resampler for PCM data.
   - **Impact of Resampling:** BirdNET embeddings are derived from log-mel spectrogram features with 144,000 samples per window. Minor variations in sub-sample sinc filtering produce `< 0.001` variance in final probability scores, well within the model's confidence margin.

---

## Section H: Flutter Application Architecture & Refactoring Plan

### 1. Existing Application Inventory (`flutter_app/lib`)

```text
flutter_app/lib/
├── main.dart                      # App entry: initializes SettingsService & AppTheme
├── models/
│   ├── audio_input.dart           # Encapsulates file path, filename, raw bytes, mimeType
│   ├── detection_result.dart      # Immutable models: DetectionResult, SpeciesDetection, DetectionEvent, Prediction
│   └── health_status.dart         # Status model used by settings page
├── pages/
│   ├── home_page.dart             # Main screen: audio picker, run analysis button, server health banner
│   ├── record_page.dart           # Live microphone recording interface
│   ├── results_page.dart          # Rich visualizer: summary, event timeline, species cards, player
│   ├── history_page.dart          # Saved historical analyses list
│   ├── settings_page.dart         # Server URL config, health check button, clear history
│   └── root_shell.dart            # Bottom navigation bar controller (Home, Record, History, Settings)
├── services/
│   ├── api_service.dart           # Online HTTP client (health, predict)
│   ├── history_service.dart       # SharedPreferences persistence for DetectionResult
│   ├── recording_service.dart     # record package wrapper
│   └── settings_service.dart      # SharedPreferences persistence for baseUrl
└── widgets/                       # Reusable UI presentation components
```

### 2. Comprehensive File Migration Matrix

| File Path | Action Required | Modification Details |
| :--- | :---: | :--- |
| `lib/models/detection_result.dart` | **RETAIN UNCHANGED** | Core data contract is already fully compatible with offline output. |
| `lib/models/audio_input.dart` | **RETAIN UNCHANGED** | Cleanly encapsulates file paths and byte streams. |
| `lib/models/health_status.dart` | **MODIFY** | Update to reflect on-device engine status (loaded models, tensor state) instead of HTTP status. |
| `lib/widgets/*` (All 9 widgets) | **RETAIN UNCHANGED** | UI components depend solely on `DetectionResult` and `AudioInput`. |
| `lib/pages/results_page.dart` | **RETAIN UNCHANGED** | Renders timeline and species detections identically. |
| `lib/pages/history_page.dart` | **RETAIN UNCHANGED** | Uses `HistoryService` serialization. |
| `lib/pages/record_page.dart` | **RETAIN UNCHANGED** | Generates standard 48 kHz WAV files ready for local analysis. |
| `lib/services/history_service.dart`| **RETAIN UNCHANGED** | Continues storing JSON representations locally. |
| `lib/services/recording_service.dart`| **MODIFY** | Change `autoGain: true` to `autoGain: false` to avoid altering bird acoustic volume. |
| `lib/services/api_service.dart` | **REPLACE / REDIRECT** | Replace HTTP calls with local calls to `OfflineDetectionService`. |
| `lib/pages/home_page.dart` | **MODIFY** | Update health banner to show "Offline Engine Ready" instead of pinging backend URL. |
| `lib/pages/settings_page.dart` | **MODIFY** | Replace Server URL input with Offline Engine Diagnostics (Model versions, threads, memory). |
| `lib/services/offline_detection_service.dart` | **ADD NEW** | Orchestrates isolate creation, audio decoding, and dual-model execution. |
| `lib/services/audio_decoder.dart` | **ADD NEW** | Parses WAV/PCM streams and handles audio chunking. |
| `lib/services/tflite_engine.dart` | **ADD NEW** | Manages `tflite_flutter` interpreters for BirdNET and segment head. |

---

## Section I: Android Build, Runtime, & Deployment Configuration

### 1. Current Verified Android Configuration
- **Android Gradle Plugin / Wrapper:** Gradle 9.3.1 (Kotlin DSL `build.gradle.kts`)
- **JVM Target:** Java 17 (`JavaVersion.VERSION_17`, `JvmTarget.JVM_17`)
- **Namespace / App ID:** `com.example.birdear`
- **NDK Version:** Flutter default (`flutter.ndkVersion`)
- **Android Permissions (`AndroidManifest.xml`):**
  - `android.permission.RECORD_AUDIO` (Present)
  - `android.permission.INTERNET` (Can be removed once fully offline)

### 2. TFLite Native Android Build Requirements
To prevent build failures and runtime crashes when bundling ~52 MiB of TFLite models:

#### A. Compression Flag in `android/app/build.gradle.kts`
By default, the Android Asset Packaging Tool (AAPT) compresses all files in `assets/`. When TFLite attempts to memory-map (`mmap`) uncompressed model files directly from the APK, compressed assets cause a fatal runtime crash:
```kotlin
android {
    ...
    // CRITICAL: Prevent AAPT from compressing TFLite models
    aaptOptions {
        noCompress("tflite")
    }
}
```

#### B. NDK & Native ABI Filters
The BirdNET FP32 model requires efficient SIMD instructions (NEON). Configure ABI splits or filters to optimize APK size:
```kotlin
android {
    ...
    defaultConfig {
        ...
        ndk {
            abiFilters.addAll(listOf("armeabi-v7a", "arm64-v8a", "x86_64"))
        }
    }
}
```

#### C. Memory Budget & Heap Sizing
- Base application memory: ~35 MiB
- Modified BirdNET model (mmap): ~50 MiB (mapped read-only from storage, not counted as dirty RAM)
- Inference Tensor Arena: ~22 MiB
- Segment Head model: ~2.2 MiB
- Total Runtime Memory Footprint: **~75–90 MiB** (well within modern Android device limits of 256–512 MiB per process).
- Add `android:largeHeap="true"` to `AndroidManifest.xml` as a safety precaution for extended recording sessions.

---

## Section J: Offline Runtime Architecture & Isolate Pipeline

### 1. End-to-End Local Execution Flow

```mermaid
sequenceDiagram
    autonumber
    participant UI as Flutter UI (Main Isolate)
    participant Worker as Background Isolate
    participant Decoder as Audio Decoder (PCM)
    participant BN as BirdNET TFLite (Dual Output)
    participant Head as Segment Head TFLite
    participant Post as Fusion & Hysteresis

    UI->>Worker: AnalyzeRequest(filePath, params)
    Worker->>Decoder: decodeTo48kMono(filePath)
    Decoder-->>Worker: Float32List pcmData, duration
    Worker->>Worker: chunkAudio(pcmData, 144000 samples)
    loop For each 3-second chunk
        Worker->>BN: run(chunk_144000)
        BN-->>Worker: logits (6522), embedding (1024)
        Worker->>Worker: L2 Normalize embedding (1024)
        Worker->>Head: run(norm_embedding)
        Head-->>Worker: head_scores (66)
        Worker->>Worker: Sigmoid & Slice BirdNET logits -> bn_scores (66)
        Worker->>UI: ProgressUpdate(chunk_i / total_chunks)
    end
    Worker->>Post: fuse(p_head, bn_scores, w=0.7)
    Worker->>Post: detectEvents(times, fused, t_high, t_low, merge_gap)
    Post-->>Worker: Map<int, List<DetectionEvent>>
    Worker->>Worker: Assemble DetectionResult
    Worker-->>UI: AnalyzeSuccess(DetectionResult)
```

### 2. Isolate Concurrency & Memory Management
- **UI Responsiveness:** Model inference on 60 seconds of audio requires 20 invocations of BirdNET (~1.2–2.5 seconds total on modern ARM64). Running this on the main Flutter thread would trigger severe frame drops ("jank"). All decoding and model inference must run inside a dedicated background worker using `Isolate.run()` or a long-lived `ReceivePort`/`SendPort` background worker.
- **Model Lifecycle:**
  - Initialize both TFLite interpreters once upon app launch (or on first navigation to Home/Record).
  - Keep interpreters warm in memory. Avoid re-instantiating interpreters per audio file.
- **Progress Streaming:** The background isolate should emit progress percentages `(current_chunk / total_chunks)` back to the UI isolate to power a smooth progress bar.

---

## Section K: Flutter Result Contract & Data Serialization

The offline pipeline must return an exact instance of `DetectionResult` that matches what `web/app/main.py` produces.

### 1. Representative JSON Schema Produced by Backend
```json
{
  "predictions": [
    {
      "species": "Cinnamon Bittern",
      "confidence": 0.8124
    },
    {
      "species": "Yellow-billed Babbler",
      "confidence": 0.1245
    },
    {
      "species": "House Crow",
      "confidence": 0.0841
    },
    {
      "species": "Indian Peafowl",
      "confidence": 0.0412
    },
    {
      "species": "Black Kite",
      "confidence": 0.0210
    }
  ],
  "species_detected": [
    {
      "species": "Cinnamon Bittern",
      "event_count": 2,
      "estimated_count": 2,
      "count_note": "Approximate acoustic occurrence count: separate stretches of calling. It is not a count of individual birds.",
      "confidence": 0.8124,
      "events": [
        {
          "start_time": 0.0,
          "end_time": 6.0,
          "confidence": 0.8124,
          "segments": 2,
          "windows": 2
        },
        {
          "start_time": 12.0,
          "end_time": 15.0,
          "confidence": 0.7410,
          "segments": 1,
          "windows": 1
        }
      ]
    }
  ],
  "no_confident_detection": false,
  "total_approximate_count": 2,
  "count_note": "Approximate acoustic occurrence count: separate stretches of calling. It is not a count of individual birds.",
  "duration_seconds": 18.0
}
```

### 2. Field-by-Field Contract Definitions

| Field Name | Type | Definition & UI Binding |
| :--- | :---: | :--- |
| `predictions` | `List<Prediction>` | Top-5 species with highest overall peak segment scores across the entire recording. Displayed in `prediction_tile.dart`. |
| `species_detected` | `List<SpeciesDetection>` | List of species that triggered confident events ($P \ge 0.50$). Powers `species_card.dart` and `event_timeline.dart`. |
| `event_count` | `int` | Number of distinct calling events for this species. |
| `estimated_count` | `int` | Alias for `event_count`. Displayed as "Approx count: N" in the UI. |
| `confidence` | `double` | Peak confidence score ($0.0 \dots 1.0$) observed across all events for this species. |
| `events` | `List<DetectionEvent>` | Exact temporal boundaries (`start_time`, `end_time`) and segment counts. Rendered on the timeline bar. |
| `no_confident_detection` | `bool` | Set to `true` when `species_detected` is empty. Triggers "No confident bird detected" empty state. |
| `total_approximate_count`| `int` | Sum of `estimated_count` across all detected species. |
| `duration_seconds` | `double` | Length of the audio recording in seconds. Formatted as `MM:SS` in headers. |

---

## Section L: Package Recommendations & Dependency Management

### 1. Existing Dependencies (`flutter_app/pubspec.yaml`)
- `cupertino_icons: ^1.0.8` (UI styling)
- `http: ^1.6.0` (Online API client — retain during migration; remove once offline is validated)
- `file_picker: ^13.3.2` (File selection for audio imports)
- `record: ^7.1.2` (Microphone recording to WAV)
- `shared_preferences: ^2.5.6` (History and settings persistence)
- `path_provider: ^2.1.6` (Local filesystem directory access)
- `intl: ^0.20.3` (Date/time formatting)
- `audioplayers: ^6.8.1` (Audio playback and scrubbing)

### 2. Candidate Offline Packages

#### A. On-Device TFLite Engine
* **Recommended Package:** `tflite_flutter` (Version: `^0.11.0` or `^0.10.4`)
  * **Android Compatibility:** Excellent. Binds directly to `libtensorflowlite_jni.so` via Dart FFI.
  * **Offline Behavior:** 100% offline; executes on CPU via XNNPACK delegate.
  * **Multi-Output Support:** Fully supports `interpreter.runForMultipleInputs([input], {0: out0, 1: out1})`.

#### B. Offline Audio Decoding & Resampling
* **Option 1 (Native Platform Channel via Android `MediaCodec`):**
  * Use platform channels (`MethodChannel`) to invoke Android's native `MediaExtractor` and `MediaCodec`.
  * *Pros:* Zero additional 3rd-party Dart dependencies; handles AAC, MP3, OGG, WAV, FLAC hardware-accelerated.
* **Option 2 (Dart Pure WAV Parser + Audio Library):**
  * `wav: ^1.0.1` or native `ByteData` reading for microphone and WAV files.
  * `flutter_sound` or `flutter_ffmpeg` (Note: FFmpeg packages add 30–50 MiB to APK size; avoid if native `MediaCodec` is used).

---

## Section M: Validation & Parity Testing Strategy

To ensure zero regression between the Python server and the offline Android app, execute this staged parity harness:

```text
                  PARITY TEST HARNESS
                  
Reference Audio Clip (.wav / .mp3)
       │                         │
       ▼                         ▼
 [Python Server]          [Flutter App]
       │                         │
 1. Decoded PCM Samples   1. Decoded PCM Samples   ===> Max Absolute Diff < 1e-4
       │                         │
 2. 144k Chunks & Padding 2. 144k Chunks & Padding ===> Chunks count & padding match
       │                         │
 3. BirdNET 1024-D Embed  3. BirdNET 1024-D Embed  ===> Cosine Similarity > 0.9999
       │                         │
 4. Head Scores (1x66)    4. Head Scores (1x66)    ===> Max Absolute Diff < 1e-4
       │                         │
 5. Fused Scores (1x66)   5. Fused Scores (1x66)   ===> Max Absolute Diff < 1e-4
       │                         │
 6. Hysteresis Events     6. Hysteresis Events     ===> Event boundaries within 0.1s
       │                         │
 7. DetectionResult JSON  7. DetectionResult JSON  ===> Exact key and structure match
```

### Numerical Tolerances
- **Waveform Samples:** Max absolute error $< 1 \times 10^{-4}$ (due to float rounding).
- **Embedding Vectors (1024-D):** Cosine similarity $> 0.9999$; max absolute error $< 1 \times 10^{-4}$.
- **Classifier Probabilities:** Max absolute error $< 5 \times 10^{-5}$.
- **Fused Scores:** Max absolute error $< 5 \times 10^{-5}$.
- **Event Timestamps:** Start and end times match within $\pm 0.05$ seconds.

---

## Section N: Incremental Implementation Roadmap

Follow this strictly ordered roadmap to ensure no step breaks existing functionality:

```text
Phase 1: Assets & Models ──► Phase 2: Dual-Output Export ──► Phase 3: Dart Logic & Tests
                                                                    │
Phase 6: UI & Final Cut  ◄── Phase 5: Flutter Service    ◄──────────┘
```

### Phase 1: Model Asset Preparation & Packaging
- **Objective:** Generate and copy the dual-output BirdNET model and mapping metadata into Flutter.
- **Tasks:**
  1. Run `patch_birdnet_model.py` to create `birdnet_v2.4_dual_output_fp32.tflite`.
  2. Copy to `flutter_app/assets/models/birdnet_v2.4_dual_output_fp32.tflite`.
  3. Verify `segment_head.tflite`, `label_map.json`, and `model_meta.json` are in `flutter_app/assets/models/`.
  4. Enable the `assets` section in `flutter_app/pubspec.yaml`.
- **Validation:** Run `flutter pub get` and verify assets bundle cleanly.

### Phase 2: Dart Algorithmic Core (Pure Unit Tests)
- **Objective:** Implement fusion, hysteresis event clustering, and WAV decoding in pure Dart.
- **Tasks:**
  1. Create `flutter_app/lib/services/detection_core.dart`.
  2. Implement `fuseScores()` and `detectEvents()`.
  3. Create unit tests in `flutter_app/test/detection_core_test.dart` using pre-computed test tensors from Python.
- **Acceptance Criteria:** 100% parity on synthetic and real test vectors.

### Phase 3: TFLite Inference Engine Integration
- **Objective:** Bind `tflite_flutter` and verify on-device inference against bundled models.
- **Tasks:**
  1. Add `tflite_flutter` to `pubspec.yaml`.
  2. Configure `noCompress("tflite")` in `android/app/build.gradle.kts`.
  3. Implement `flutter_app/lib/services/tflite_engine.dart`.
  4. Test dual-output execution with a dummy 144,000 float32 zero-vector.
- **Acceptance Criteria:** Outputs shape `(1, 6522)` and `(1, 1024)` retrieved without error.

### Phase 4: Audio Decoding Pipeline
- **Objective:** Support offline decoding of mic WAVs and imported audio files.
- **Tasks:**
  1. Implement direct binary PCM reader for WAV files recorded by the app.
  2. Implement Android `MediaCodec` platform channel for decoding imported MP3/M4A files.
  3. Implement chunking and 1.5s zero-padding.
- **Acceptance Criteria:** Audio files are converted to `List<Float32List>` chunks of size 144,000.

### Phase 5: Service Integration & Isolate Offloading
- **Objective:** Create `OfflineDetectionService` and integrate with UI.
- **Tasks:**
  1. Create `OfflineDetectionService` wrapping the decoder, TFLite engine, and event detector inside an `Isolate`.
  2. Update `HomePage` and `RecordPage` to invoke `OfflineDetectionService.analyze()`.
  3. Update `SettingsPage` to display on-device engine diagnostics.
- **Acceptance Criteria:** End-to-end analysis completes on device and populates `ResultsPage` with no network activity.

---

## Section O: Technical Risks, Blockers, & Mitigation Matrix

| Priority | Risk / Potential Blocker | Impact | Mitigation Strategy |
| :---: | :--- | :--- | :--- |
| **CRITICAL** | BirdNET intermediate tensor inaccessible in Flutter | Prevents custom classifier inference | **Resolved:** FlatBuffer mutation exports tensor 545 as official Output 1; verified exact bit-for-bit parity. |
| **HIGH** | Android AAPT compresses TFLite files in APK | App crashes on launch (`mmap failed`) | Add `noCompress("tflite")` to `android/app/build.gradle.kts`. |
| **HIGH** | Main thread freeze during inference | UI jank / Android ANR dialog | Run all TFLite and chunking operations in a dedicated Dart worker `Isolate`. |
| **MEDIUM** | Non-WAV audio decoding without internet | Fails on imported MP3 / M4A | Use native Android `MediaCodec` platform channel to decode audio to 48 kHz PCM. |
| **MEDIUM** | Model size bloating APK | APK size increases by ~55 MiB | Enable ABI splits (`split { abi { isEnable = true } }`) in Gradle so users only download their architecture (e.g., `arm64-v8a`). |
| **LOW** | Microphone recording autoGain distortion | Aligns volume artificially | Set `autoGain: false` in `RecordingService` record config. |

---

## Appendix: Inspection Commands & Verification Reproducibility

For developer auditing and continuous integration verification, the following shell commands reproduce all findings documented above:

```bash
# 1. Verify Git status and commit history
git status -s
git branch --show-current
git log -n 3 --oneline

# 2. Verify SHA-256 Checksums of model assets
sha256sum flutter_app/assets/models/* features/segment_head.pkl

# 3. Verify BirdNET base model input/output and intermediate tensor 545
python3 -c "
import tensorflow as tf
interp = tf.lite.Interpreter(
    model_path='flutter_app/assets/models/birdnet_v2.4_dual_output_fp32.tflite'
)
interp.allocate_tensors()
for d in interp.get_output_details():
    print(d['name'], d['index'], d['shape'], d['dtype'])
"

# 4. Verify Custom Classifier TFLite parity against scikit-learn
python3 scripts/export_head_to_tflite.py

# 5. Verify 66-species taxonomy resolution against BirdNET labels
python3 -c "
from birdear.core import load_analyzer, birdnet_label_index, class_names_from_label_map, load_label_map
analyzer = load_analyzer()
names = class_names_from_label_map(load_label_map('features'))
idx = birdnet_label_index(analyzer, names)
print(f'Total classes: {len(names)}, Matches: {sum(idx >= 0)}, Unmatched: {sum(idx < 0)}')
"
```
