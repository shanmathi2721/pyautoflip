import logging
from typing import Any, Dict, List, Sequence, Tuple

logger = logging.getLogger("autoflip.cropping.frame_crop_region")

# (x, y, width, height) in pixels
Box = Tuple[float, float, float, float]


def union_box(a: Box, b: Box) -> Box:
    """Smallest box containing both boxes."""
    x1 = min(a[0], b[0])
    y1 = min(a[1], b[1])
    x2 = max(a[0] + a[2], b[0] + b[2])
    y2 = max(a[1] + a[3], b[1] + b[3])
    return (x1, y1, x2 - x1, y2 - y1)


def fit_boxes_greedily(
    boxes: Sequence[Box], window_width: float, window_height: float
) -> Tuple[Box, List[int]]:
    """
    Greedily pack boxes into one fixed-size window.

    The first box is always kept. Each following box is added only if the union
    of the kept boxes still fits inside window_width x window_height; boxes that
    do not fit are skipped and later (smaller) ones are still tried. Pass boxes
    in priority order, most important first.

    Returns:
        (union of the kept boxes, indices of the kept boxes)
    """
    if not boxes:
        raise ValueError("fit_boxes_greedily needs at least one box")

    kept = [0]
    union = boxes[0]
    if union[2] > window_width or union[3] > window_height:
        # The top box alone is larger than the window: nothing else can fit
        return union, kept

    for i in range(1, len(boxes)):
        candidate = union_box(union, boxes[i])
        if candidate[2] <= window_width and candidate[3] <= window_height:
            union = candidate
            kept.append(i)
    return union, kept


class FrameCropRegionComputer:
    """
    Computes a fixed-size crop region for a frame from salient detections.

    The window is always target_width x target_height (clamped to the frame), so
    it keeps the target aspect ratio and never needs padding. Required
    detections are packed into it greedily by priority: the most important one is
    always framed, and the others are kept only if they fit alongside it.
    """

    def __init__(
        self,
        target_width: int,
        target_height: int,
        non_required_region_min_coverage_fraction: float = 0.7,
    ):
        """
        Initialize the frame crop region computer.

        Args:
            target_width: Width of the crop window (never changes)
            target_height: Height of the crop window (never changes)
            non_required_region_min_coverage_fraction: Kept for API compatibility;
                not used.
        """
        self.target_width = target_width
        self.target_height = target_height
        self.non_required_region_min_coverage_fraction = (
            non_required_region_min_coverage_fraction
        )

        logger.debug(
            f"Initialized FrameCropRegionComputer with target dimensions: "
            f"{target_width}x{target_height}"
        )

    def compute_frame_crop_region(
        self,
        fused_detections: List[Dict[str, Any]],
        frame_width: int,
        frame_height: int,
    ) -> Tuple[Tuple[int, int, int, int], float]:
        """
        Compute the crop region for a frame based on detections.

        Args:
            fused_detections: List of fused detections (normalised x, y, width,
                height, priority, is_required)
            frame_width: Width of the frame
            frame_height: Height of the frame

        Returns:
            Tuple containing:
            - crop_region: (x, y, width, height), always target-sized
            - crop_score: Sum of the priorities of the detections it frames
        """
        win_w = min(self.target_width, frame_width)
        win_h = min(self.target_height, frame_height)

        required = sorted(
            (d for d in fused_detections if d.get("is_required", False)),
            key=lambda d: d.get("priority", d.get("confidence", 1.0)),
            reverse=True,
        )

        if not required:
            crop_region = self._place_window(
                (0, 0, frame_width, frame_height), win_w, win_h, frame_width, frame_height
            )
            logger.debug(f"No required detections - centre crop {crop_region}")
            return crop_region, 0.0

        boxes = [self._to_pixels(d, frame_width, frame_height) for d in required]
        region, kept = fit_boxes_greedily(boxes, win_w, win_h)
        score = sum(
            required[i].get("priority", required[i].get("confidence", 1.0))
            for i in kept
        )
        if len(kept) < len(required):
            logger.debug(
                f"Framed {len(kept)} of {len(required)} required detections "
                f"(the rest do not fit in {win_w}x{win_h})"
            )

        crop_region = self._place_window(region, win_w, win_h, frame_width, frame_height)
        logger.debug(f"Final crop region: {crop_region}, score: {score:.2f}")
        return crop_region, score

    @staticmethod
    def _to_pixels(d: Dict[str, Any], frame_width: int, frame_height: int) -> Box:
        """Normalised detection -> pixel box clamped to the frame."""
        x = max(0.0, d["x"] * frame_width)
        y = max(0.0, d["y"] * frame_height)
        x2 = min(float(frame_width), (d["x"] + d["width"]) * frame_width)
        y2 = min(float(frame_height), (d["y"] + d["height"]) * frame_height)
        return (x, y, max(0.0, x2 - x), max(0.0, y2 - y))

    @staticmethod
    def _place_window(
        region: Box, win_w: int, win_h: int, frame_width: int, frame_height: int
    ) -> Tuple[int, int, int, int]:
        """
        Place a win_w x win_h window on the region, inside the frame. Centred on
        the region; if the region is taller than the window its top (usually
        the head) is kept in view.
        """
        x, y, w, h = region
        cx = x + w / 2
        cy = y + h / 2 if h <= win_h else y + win_h / 2
        new_x = int(round(min(max(cx - win_w / 2, 0), frame_width - win_w)))
        new_y = int(round(min(max(cy - win_h / 2, 0), frame_height - win_h)))
        return (new_x, new_y, win_w, win_h)
