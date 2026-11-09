#!/usr/bin/env python3

from pathlib import Path
import hashlib
import os
import tempfile

import birdnetlib
import flatbuffers
from tensorflow.lite.python import schema_py_generated as schema_fb


EXPECTED_SHA256 = (
    "55f3e4055b1a13bfa9a2452731d0d34"
    "f6a02d6b775a334362665892794165e4c"
)

EMBEDDING_TENSOR = 545
SCORES_TENSOR = 546

EXPECTED_INPUT_SHAPE = [1, 144000]
EXPECTED_EMBEDDING_SHAPE = [1, 1024]
EXPECTED_SCORES_SHAPE = [1, 6522]

OUTPUT_PATH = (
    Path("flutter_app/assets/models")
    / "birdnet_v2.4_dual_output_fp32.tflite"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main():
    source_path = (
        Path(birdnetlib.__file__).parent
        / "models/analyzer/BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"
    )

    print("Source model:", source_path)
    print("Target model:", OUTPUT_PATH)

    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing model: {OUTPUT_PATH}"
        )

    original_bytes = source_path.read_bytes()
    original_hash = sha256(original_bytes)

    print("\nOriginal SHA-256:", original_hash)

    if original_hash != EXPECTED_SHA256:
        raise RuntimeError("Original model SHA-256 does not match expected value.")

    model = schema_fb.ModelT.InitFromPackedBuf(original_bytes, 0)

    if len(model.subgraphs) != 1:
        raise RuntimeError(
            f"Expected exactly one subgraph, found {len(model.subgraphs)}."
        )

    subgraph = model.subgraphs[0]

    if list(subgraph.inputs) != [0]:
        raise RuntimeError(
            f"Unexpected model inputs: {list(subgraph.inputs)}"
        )

    if list(subgraph.outputs) != [SCORES_TENSOR]:
        raise RuntimeError(
            f"Unexpected original outputs: {list(subgraph.outputs)}"
        )

    if len(subgraph.tensors) <= SCORES_TENSOR:
        raise RuntimeError("Expected tensors are missing.")

    input_tensor = subgraph.tensors[0]
    embedding_tensor = subgraph.tensors[EMBEDDING_TENSOR]
    scores_tensor = subgraph.tensors[SCORES_TENSOR]

    checks = [
        ("input", input_tensor, EXPECTED_INPUT_SHAPE),
        ("embedding", embedding_tensor, EXPECTED_EMBEDDING_SHAPE),
        ("scores", scores_tensor, EXPECTED_SCORES_SHAPE),
    ]

    for name, tensor, expected_shape in checks:
        actual_shape = list(tensor.shape)
        print(f"{name.capitalize()} tensor: {tensor.name!r}, shape={actual_shape}, type={tensor.type}")

        if actual_shape != expected_shape:
            raise RuntimeError(
                f"{name} shape mismatch: {actual_shape} != {expected_shape}"
            )

        # TensorType.FLOAT32 is enum value 0 in the TFLite schema.
        if tensor.type != 0:
            raise RuntimeError(
                f"{name} tensor is not FLOAT32; type={tensor.type}"
            )

    producers = [
        op_index
        for op_index, op in enumerate(subgraph.operators)
        if EMBEDDING_TENSOR in op.outputs
    ]

    print("Embedding tensor producer operators:", producers)

    if len(producers) != 1:
        raise RuntimeError(
            f"Expected one producer for embedding tensor, found {producers}"
        )

    # Preserve the original scores output and expose the embedding as output 2.
    subgraph.outputs = [SCORES_TENSOR, EMBEDDING_TENSOR]

    print("\nNew graph outputs:", list(subgraph.outputs))

    builder = flatbuffers.Builder(1024 * 1024)
    model_offset = model.Pack(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    patched_bytes = bytes(builder.Output())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file in the target directory, then atomically rename.
    fd, temp_name = tempfile.mkstemp(
        prefix=OUTPUT_PATH.name + ".",
        suffix=".tmp",
        dir=OUTPUT_PATH.parent,
    )

    try:
        with os.fdopen(fd, "wb") as temp_file:
            temp_file.write(patched_bytes)
            temp_file.flush()
            os.fsync(temp_file.fileno())

        if OUTPUT_PATH.exists():
            raise FileExistsError(
                f"Target appeared during patching: {OUTPUT_PATH}"
            )

        os.replace(temp_name, OUTPUT_PATH)

    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

    print("\nPatch generated successfully.")
    print("Output:", OUTPUT_PATH)
    print("Size:", f"{OUTPUT_PATH.stat().st_size / (1024 * 1024):.2f} MiB")
    print("SHA-256:", sha256(patched_bytes))


if __name__ == "__main__":
    main()
