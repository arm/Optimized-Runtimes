"""End-to-end public runtime and detector behavior on Linux AArch64.

These tests require `YOLO26N_E2E_RUNTIME` and `YOLO26N_E2E_MODELS`. They exercise the runtime,
NumPy, and repository Python code. No local component is replaced.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from arm_yolo26n import DetectorConfig, Yolo26Detector, Yolo26nError, Yolo26nTensorSession
from tests.support import (
    configured_model,
    configured_models,
    configured_runtime,
    read_json,
)


def _models_by_resolution() -> dict[int, Path]:
    return {
        read_json(model / "manifest.json")["model"]["input_shape"][2]: model
        for model in configured_models()
    }


def _reference_input(rgb: np.ndarray, resolution: int) -> np.ndarray:
    """Reference bilinear sampling at pixel centers, independent of OpenCV versions."""
    height, width = rgb.shape[:2]
    scale = resolution / max(height, width)
    width, height = round(width * scale), round(height * scale)
    left, top = (resolution - width) // 2, (resolution - height) // 2
    canvas = np.full((resolution, resolution, 3), 114, dtype=np.float32)
    pixels = rgb.astype(np.float32)
    for axis, size in enumerate((height, width)):
        length = pixels.shape[axis]
        coord = ((np.arange(size) + 0.5) * length / size - 0.5).clip(0, length - 1)
        lo = coord.astype(np.intp)
        weight = (coord - lo).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        first = pixels.take(lo, axis=axis)
        second = pixels.take(np.minimum(lo + 1, length - 1), axis=axis)
        pixels = first + weight * (second - first)
    canvas[top : top + height, left : left + width] = pixels
    return canvas.transpose(2, 0, 1) / 255


class TensorSessionBehaviorTests(unittest.TestCase):
    def test_session_executes_each_model_and_owns_its_lifecycle(self) -> None:
        for resolution, model in _models_by_resolution().items():
            with self.subTest(resolution=resolution):
                session = Yolo26nTensorSession(runtime=configured_runtime(), model=model)
                try:
                    output = session.execute(np.zeros(session.input_shape, dtype=np.float32))
                    self.assertEqual(tuple(output.shape), session.output_shape)
                    self.assertTrue(np.isfinite(output).all())
                    self.assertEqual(len(session.class_names), session.output_shape[1] - 4)
                finally:
                    session.close()

                session.close()
                with self.assertRaises(Yolo26nError):
                    session.execute(np.zeros(session.input_shape, dtype=np.float32))

    def test_session_accepts_unaligned_input(self) -> None:
        with Yolo26nTensorSession(
            runtime=configured_runtime(), model=configured_model()
        ) as session:
            aligned = np.zeros(session.input_shape, dtype=np.float32)
            storage = bytearray(aligned.nbytes + 1)
            unaligned = np.ndarray(aligned.shape, aligned.dtype, buffer=storage, offset=1)
            self.assertFalse(unaligned.flags.aligned)
            np.testing.assert_array_equal(session.execute(unaligned), session.execute(aligned))

    def test_session_rejects_incompatible_public_inputs_and_model(self) -> None:
        with Yolo26nTensorSession(
            runtime=configured_runtime(), model=configured_model()
        ) as session:
            wrong_shape = (1, 3, session.input_shape[2] - 1, session.input_shape[3])
            cases = (
                np.zeros(wrong_shape, dtype=np.float32),
                np.zeros(session.input_shape, dtype=np.float16),
            )
            for tensor in cases:
                with self.subTest(shape=tuple(tensor.shape), dtype=tensor.dtype):
                    with self.assertRaises((TypeError, ValueError)):
                        session.execute(tensor)

        with TemporaryDirectory() as directory:
            damaged = Path(directory) / "model"
            shutil.copytree(configured_model(), damaged)
            (damaged / "model.bin").write_bytes(b"damaged")
            with self.assertRaisesRegex(
                Yolo26nError, "model artifact 'model.bin' does not match its manifest"
            ):
                Yolo26nTensorSession(runtime=configured_runtime(), model=damaged)

            # A matching manifest lets the same damaged bytes reach the native loader.
            manifest_path = damaged / "manifest.json"
            manifest = read_json(manifest_path)
            manifest["artifact"]["bytes"] = len(b"damaged")
            manifest["artifact"]["sha256"] = hashlib.sha256(b"damaged").hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(Yolo26nError, "invalid or unsupported model"):
                Yolo26nTensorSession(runtime=configured_runtime(), model=damaged)

    def test_session_checks_manifest_classes_against_native_output(self) -> None:
        model = configured_model()
        with TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle / "model.bin").symlink_to(model / "model.bin")
            manifest = read_json(model / "manifest.json")
            manifest["model"]["class_names"].append("extra")
            manifest["model"]["output_shape"][1] += 1
            (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(Yolo26nError, "runtime and model shapes disagree"):
                Yolo26nTensorSession(runtime=configured_runtime(), model=bundle)


class DetectorBehaviorTests(unittest.TestCase):
    def test_equivalent_bgr_rgb_and_bgrx_frames_produce_equivalent_results(self) -> None:
        with Yolo26Detector(runtime=configured_runtime(), model=configured_model()) as detector:
            resolution = detector.input_shape[2]
            rng = np.random.default_rng(7)
            shapes = (
                (resolution * 3 // 4, resolution),  # Vertical padding.
                (resolution, resolution - 1),  # Only the rightmost column needs padding.
                (resolution, resolution - 13),  # Horizontal padding and odd width.
                (resolution * 2 // 3 + 1, resolution - 13),  # Upscale.
                (resolution + 37, resolution - 9),  # Downscale a portrait frame.
                (resolution * 3 // 2, resolution * 2),  # Halve both dimensions.
                (resolution * 9 // 4, resolution * 3),  # Reduce both dimensions by three.
            )
            for height, width in shapes:
                with self.subTest(shape=(height, width)):
                    bgr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
                    rgb = np.ascontiguousarray(bgr[..., ::-1])
                    storage = np.zeros((height, width + 4, 4), dtype=np.uint8)
                    storage[:, :width, :3] = bgr
                    bgrx = storage[:, :width]

                    expected = _reference_input(rgb, resolution)
                    # Fixed-point interpolation rounds to a byte before normalization.
                    tolerance = 1e-7 if max(height, width) == resolution else 1 / 255
                    outputs = []
                    for fmt, frame in (("BGR", bgr), ("RGB", rgb), ("BGRX", bgrx)):
                        detector._input_tensor.fill(-1)  # Expose any unwritten padding.
                        result = detector.detect(frame, pixel_format=fmt)
                        self.assertEqual(result.source_shape, bgr.shape[:2])
                        np.testing.assert_allclose(
                            detector._input_tensor[0], expected, rtol=0, atol=tolerance, err_msg=fmt
                        )
                        outputs.append(result.detections)
                    self.assertEqual(outputs[0], outputs[1])
                    self.assertEqual(outputs[0], outputs[2])

    def test_detector_applies_thresholds_and_reports_source_coordinates(self) -> None:
        """Check the public filtering contract; COCO validation measures accuracy."""
        rng = np.random.default_rng(7)
        resolution = read_json(configured_model() / "manifest.json")["model"]["input_shape"][2]
        height = resolution * 3 // 4
        frame = rng.integers(0, 256, (height, resolution, 3), dtype=np.uint8)
        # This fixed frame has observed detections above 0.001 but none above
        # 0.01, so both threshold outcomes are observable without accepting
        # arbitrary zero-confidence boxes.
        with Yolo26Detector(
            runtime=configured_runtime(),
            model=configured_model(),
            config=DetectorConfig(confidence=0.001, max_detections=5),
        ) as detector:
            detections = detector.detect(frame, pixel_format="BGR").detections

        self.assertTrue(detections)
        self.assertLessEqual(len(detections), 5)
        for detection in detections:
            x1, y1, x2, y2 = detection.box
            self.assertTrue(0 <= x1 < x2 <= resolution)
            self.assertTrue(0 <= y1 < y2 <= height)
            self.assertGreaterEqual(detection.confidence, 0.001)
            self.assertEqual(detection.class_name, detector.class_names[detection.class_id])

        with Yolo26Detector(
            runtime=configured_runtime(),
            model=configured_model(),
            config=DetectorConfig(confidence=0.01),
        ) as detector:
            self.assertEqual(detector.detect(frame, pixel_format="BGR").detections, ())

    def test_detector_reports_public_metadata_callback_and_rejections(self) -> None:
        consumed: list[bool] = []
        with Yolo26Detector(
            runtime=configured_runtime(),
            model=configured_model(),
            config=DetectorConfig(confidence=0.25, iou=0.7, max_detections=20),
        ) as detector:
            resolution = detector.input_shape[2]
            frame = np.zeros((resolution, resolution, 3), dtype=np.uint8)
            baseline = detector.detect(frame.copy(), pixel_format="BGR")

            def reuse_frame() -> None:
                consumed.append(True)
                frame.fill(255)

            result = detector.detect(
                frame,
                pixel_format="BGR",
                on_frame_consumed=reuse_frame,
            )
            self.assertEqual(consumed, [True])
            self.assertEqual(result.detections, baseline.detections)
            self.assertTrue(np.all(frame == 255))
            self.assertEqual(result.source_shape, (resolution, resolution))
            self.assertEqual(len(detector.class_names), detector.output_shape[1] - 4)
            with self.assertRaises(TypeError):
                detector.detect(
                    np.zeros((resolution, resolution, 3), dtype=np.float32),
                    pixel_format="BGR",
                )


if __name__ == "__main__":
    unittest.main()
