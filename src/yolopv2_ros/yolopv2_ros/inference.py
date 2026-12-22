"""ROS-facing adapter for official YOLOPv2 TorchScript inference."""

from pathlib import Path
import importlib.util

import cv2
import numpy as np
import torch


class YOLOPv2Inference:
    """Run official YOLOPv2 inference and return a binary drivable-area mask."""

    def __init__(
        self,
        weights_path: str,
        repo_path: str,
        device: str = "cpu",
        image_size: int = 640,
    ):
        weights = Path(weights_path).expanduser()
        repo = Path(repo_path).expanduser().resolve()
        utils_file = repo / "utils" / "utils.py"

        if not weights.is_file():
            raise FileNotFoundError(
                f"YOLOPv2 checkpoint not found: {weights}"
            )

        if not utils_file.is_file():
            raise FileNotFoundError(
                f"Official YOLOPv2 utilities not found: {utils_file}. "
                "Check the yolopv2_repo parameter and initialize the submodule."
            )

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")

        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu', 'cuda', or 'auto'.")

        # Load the official utility module without modifying upstream files.
        spec = importlib.util.spec_from_file_location(
            "_yolopv2_official_utils", utils_file
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load official utilities: {utils_file}")

        official_utils = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official_utils)

        self.letterbox = official_utils.letterbox
        self.driving_area_mask = official_utils.driving_area_mask

        self.device = torch.device(device)
        self.image_size = int(image_size)

        self.model = torch.jit.load(
            str(weights), map_location=self.device
        )
        self.model.to(self.device)
        self.model.eval()

    def predict(self, bgr_image: np.ndarray) -> np.ndarray:
        if bgr_image is None or bgr_image.size == 0:
            raise ValueError("Received an empty camera image.")

        # Official YOLOPv2 preprocessing.
        padded, _, _ = self.letterbox(
            bgr_image,
            new_shape=self.image_size,
            auto=True,
            stride=32,
        )

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))

        tensor = torch.from_numpy(chw).to(self.device).float() / 255.0
        tensor = tensor.unsqueeze(0)

        with torch.inference_mode():
            # Official YOLOPv2 output structure.
            _, segmentation, _ = self.model(tensor)

            # Official YOLOPv2 drivable-area post-processing.
            mask = self.driving_area_mask(segmentation)

        mask = np.asarray(mask, dtype=np.uint8)

        # Restore original camera dimensions.
        mask = cv2.resize(
            mask,
            (bgr_image.shape[1], bgr_image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

        # Publish as binary mono8: 0 = background, 255 = drivable.
        return np.where(mask > 0, 255, 0).astype(np.uint8)
