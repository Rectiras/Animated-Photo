"""
segmentation.py
---------------
Two-stage segmentation pipeline:
  1. GroundingDINO  — zero-shot text → bounding boxes
  2. SAM 2          — boxes / points → pixel masks

Both models are loaded lazily on first use so the app starts instantly.
Models are cached at HuggingFace's default location (~/.cache/huggingface).
"""

from __future__ import annotations

import torch
import numpy as np
from PIL import Image
from typing import Optional


class Segmentor:
    """
    Wraps GroundingDINO + SAM2 for prompted segmentation.

    Usage:
        seg = Segmentor(device="cuda")
        mask = seg.segment_from_prompt(pil_image, "superhero cape")
        mask = seg.segment_from_point(pil_image, (320, 240))
    """

    GDINO_MODEL = "IDEA-Research/grounding-dino-tiny"
    SAM2_MODEL  = "facebook/sam2-hiera-small"

    def __init__(self, device: str = "cuda"):
        device = self._resolve_device(device)
        self.device = device
        self._gdino = None
        self._gdino_proc = None
        self._sam2 = None
        self._sam2_proc = None

    @staticmethod
    def _resolve_device(requested: str) -> str:
        """Pick the best available device, falling back to CPU gracefully."""
        if requested != "cuda":
            return requested
        if not torch.cuda.is_available():
            print("[Segmentor] CUDA not available – using CPU.")
            return "cpu"
        try:
            cc_major, cc_minor = torch.cuda.get_device_capability(0)
            gpu_name = torch.cuda.get_device_name(0)
            _ = torch.zeros(1, device="cuda")  # sanity check
            print(f"[Segmentor] GPU: {gpu_name}  CC {cc_major}.{cc_minor}")
            return "cuda"
        except (RuntimeError, AssertionError) as e:
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = "unknown"
            print(
                f"[Segmentor] GPU '{gpu_name}' not supported by this PyTorch build.\n"
                f"  Details: {e}\n"
                f"  Fix: pip uninstall torch torchvision -y && pip install torch torchvision\n"
                f"  Falling back to CPU (segmentation will be ~30-60s instead of ~5s)."
            )
            return "cpu"

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------
    def _load_gdino(self):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        print(f"[Segmentor] Loading GroundingDINO ({self.GDINO_MODEL}) …")
        self._gdino_proc = AutoProcessor.from_pretrained(self.GDINO_MODEL)
        self._gdino = (AutoModelForZeroShotObjectDetection
                       .from_pretrained(self.GDINO_MODEL)
                       .to(self.device)
                       .eval())
        print("[Segmentor] GroundingDINO ready.")

    def _load_sam2(self):
        from transformers import AutoProcessor, Sam2Model
        print(f"[Segmentor] Loading SAM 2 ({self.SAM2_MODEL}) …")
        self._sam2_proc = AutoProcessor.from_pretrained(self.SAM2_MODEL)
        self._sam2 = (Sam2Model
                      .from_pretrained(self.SAM2_MODEL)
                      .to(self.device)
                      .eval())
        print("[Segmentor] SAM 2 ready.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def segment_from_prompt(
        self,
        image: Image.Image,
        text_prompt: str,
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
    ) -> np.ndarray:
        """
        Full pipeline: text_prompt → GroundingDINO boxes → SAM2 mask.
        Returns bool mask (H, W).
        """
        boxes, scores, _ = self._detect_boxes(image, text_prompt,
                                               box_threshold, text_threshold)
        if len(boxes) == 0:
            print(f"[Segmentor] No boxes detected for '{text_prompt}'.")
            return np.zeros((image.size[1], image.size[0]), dtype=bool)
        return self._segment_boxes(image, boxes)

    def segment_from_point(
        self,
        image: Image.Image,
        point: tuple[int, int],
        foreground: bool = True,
    ) -> np.ndarray:
        """
        Point-click segmentation via SAM2.
        point: (x, y) in image pixel coords.
        Returns bool mask (H, W).
        """
        if self._sam2 is None:
            self._load_sam2()

        label = 1 if foreground else 0
        inputs = self._sam2_proc(
            images=image,
            input_points=[[[list(point)]]],
            input_labels=[[[label]]],
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self._sam2(**inputs)

        orig_h, orig_w = image.size[1], image.size[0]
        masks = self._resize_pred_masks(outputs.pred_masks, orig_h, orig_w)
        # Best mask: highest iou score for object 0
        best = outputs.iou_scores[0, 0].argmax().item()
        return masks[0, 0, best]

    def detect_boxes_only(
        self,
        image: Image.Image,
        text_prompt: str,
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
    ) -> tuple[np.ndarray, np.ndarray, list]:
        """Expose GroundingDINO detections without running SAM2."""
        return self._detect_boxes(image, text_prompt, box_threshold, text_threshold)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _detect_boxes(
        self,
        image: Image.Image,
        text_prompt: str,
        box_threshold: float,
        text_threshold: float,
    ) -> tuple[np.ndarray, np.ndarray, list]:
        if self._gdino is None:
            self._load_gdino()

        # GroundingDINO expects period-terminated, dot-separated labels
        text = text_prompt.strip()
        if not text.endswith("."):
            text += "."

        inputs = self._gdino_proc(images=image, text=text,
                                   return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._gdino(**inputs)

        # transformers >= 4.48 renamed box_threshold → threshold.
        # Try new API first, fall back to old if needed.
        try:
            results = self._gdino_proc.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[image.size[::-1]],
            )[0]
        except TypeError:
            results = self._gdino_proc.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[image.size[::-1]],
            )[0]

        boxes  = results["boxes"].cpu().numpy()    # (N, 4) xyxy
        scores = results["scores"].cpu().numpy()
        labels = results["labels"]
        return boxes, scores, labels

    def _segment_boxes(
        self,
        image: Image.Image,
        boxes: np.ndarray,
    ) -> np.ndarray:
        if self._sam2 is None:
            self._load_sam2()

        orig_h, orig_w = image.size[1], image.size[0]
        combined = np.zeros((orig_h, orig_w), dtype=bool)

        # Process each box individually — batching multiple boxes in one
        # SAM2 forward pass causes shape mismatches in the transformers API.
        for box in boxes:
            inputs = self._sam2_proc(
                images=image,
                input_boxes=[[box.tolist()]],   # 3 levels: [image, box, coords]
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self._sam2(**inputs)

            # Pick the candidate mask with the highest IOU score
            masks = self._resize_pred_masks(outputs.pred_masks, orig_h, orig_w)
            best = outputs.iou_scores[0, 0].argmax().item()
            combined |= masks[0, 0, best]
            print(f"[Segmentor] box mask pixels: {masks[0, 0, best].sum()}")

        return combined

    @staticmethod
    def _resize_pred_masks(
        pred_masks: torch.Tensor,
        target_h: int,
        target_w: int,
    ) -> np.ndarray:
        """
        Resize SAM2 pred_masks logits to the original image resolution.

        pred_masks shape: (batch, num_objects, num_candidates, H_enc, W_enc)
        Returns a bool numpy array of shape (batch, num_objects, num_candidates, target_h, target_w).

        This bypasses the version-fragile Sam2Processor.post_process_masks API
        and works with any transformers release.
        """
        import torch.nn.functional as F
        b, n_obj, n_cand, h_enc, w_enc = pred_masks.shape
        # Flatten leading dims so F.interpolate sees (N, 1, H, W)
        flat = pred_masks.reshape(b * n_obj * n_cand, 1, h_enc, w_enc).float()
        resized = F.interpolate(
            flat,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )
        # Threshold at 0 (logits > 0 → foreground)
        bool_masks = (resized[:, 0] > 0).reshape(b, n_obj, n_cand, target_h, target_w)
        return bool_masks.cpu().numpy()