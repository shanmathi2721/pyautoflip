"""
Primary-subject crop planning for the detection method.

This replaces the old "union of all required regions" logic. The union grows
the crop window until every face/person fits, and whenever that window no longer
has the target aspect ratio the frame gets padded. Here the window never grows:

1. Required detections in a key frame are grouped into subjects (a face whose
   centre lies inside a person box belongs to that person).
2. An anchor subject is chosen per key frame. By default it is the subject with
   the highest score (priority x size x centrality), but the subject already in
   the previous window (matched by overlap, not by tracking) stays the anchor
   unless another subject scores clearly higher (switch_margin). This stops the
   camera flip-flopping between people with similar scores.
3. The window is filled greedily: the anchor is always framed, then the other
   subjects are added in score order if the union still fits inside the fixed
   window. Two people stay together when there is room; otherwise only the
   anchor is kept.
4. A fixed target_width x target_height window is placed on the framed group. A
   dead zone keeps the window still while the group stays in its central part
   and fully inside it, so detector noise does not move the camera. Key frames
   with no required subject keep the previous position.

The window always has the target aspect ratio, so no padding is ever needed.

The same logic frames whatever SceneCropper hands it as required: faces and
people, or, in scenes without them, other detected objects or a saliency region.
"""

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from pyautoflip.cropping.frame_crop_region import fit_boxes_greedily

logger = logging.getLogger("autoflip.cropping.subject_selector")

# (x, y, width, height) in pixels
Box = Tuple[float, float, float, float]


@dataclass
class Subject:
    """One subject (person or face) in one key frame."""

    box: Box  # area to keep inside the window when it fits
    focus: Box  # area to centre on when the box is larger than the window
    score: float
    label: str

    @property
    def center(self) -> Tuple[float, float]:
        x, y, w, h = self.box
        return x + w / 2, y + h / 2


@dataclass
class _Group:
    """The subjects framed together in one key frame."""

    members: List[Subject]
    target: Subject  # what the window is placed on (the anchor, or the union)


class PrimarySubjectCropper:
    """Computes fixed-size crop windows that frame an anchor subject per key frame,
    plus any other subjects that fit alongside it."""

    def __init__(
        self,
        target_width: int,
        target_height: int,
        dead_zone: float = 0.25,
        face_bonus: float = 1.2,
        center_weight: float = 0.8,
        switch_margin: float = 0.25,
        incumbent_overlap: float = 0.5,
    ):
        """
        Args:
            target_width: Crop window width in pixels (never changes).
            target_height: Crop window height in pixels (never changes).
            dead_zone: Fraction of the window on each side that the subject's focus
                point may drift into before the window moves. 0.25 = the subject
                may move freely within the middle 50% of the window.
            face_bonus: Score multiplier for a person whose face is visible.
            center_weight: How strongly subjects near the frame centre are
                preferred (0 = no preference, 1 = subjects at the edge score 0).
            switch_margin: The subject already in the previous window stays the
                anchor unless another subject's score is more than this fraction
                higher (0.25 = 25% higher).
            incumbent_overlap: Fraction of a subject's focus area (face, or body
                when no face) that must lie inside the previous window for it to
                count as the subject already on screen.
        """
        self.target_width = target_width
        self.target_height = target_height
        self.dead_zone = dead_zone
        self.face_bonus = face_bonus
        self.center_weight = center_weight
        self.switch_margin = switch_margin
        self.incumbent_overlap = incumbent_overlap

    # ------------------------------------------------------------------ public

    def compute_key_crop_regions(
        self,
        detections_per_key_frame: List[List[Dict[str, Any]]],
        frame_width: int,
        frame_height: int,
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """
        Compute one fixed-size crop window per key frame.

        Args:
            detections_per_key_frame: Processed detections for each key frame, in
                key frame order (dicts with normalised x, y, width, height,
                priority, class and is_required).
            frame_width: Frame width in pixels.
            frame_height: Frame height in pixels.

        Returns:
            List of ((x, y, width, height), score) per key frame. Every window has
            the same size: target_width x target_height (clamped to the frame).
        """
        win_w = min(self.target_width, frame_width)
        win_h = min(self.target_height, frame_height)
        num_keys = len(detections_per_key_frame)

        subjects_per_key = [
            self._build_subjects(dets, frame_width, frame_height)
            for dets in detections_per_key_frame
        ]
        if not any(subjects_per_key):
            logger.debug("No required subjects in scene - using centre crop")
            centre = (
                ((frame_width - win_w) // 2, (frame_height - win_h) // 2, win_w, win_h),
                0.0,
            )
            return [centre] * num_keys

        regions: List[Optional[Tuple[Tuple[int, int, int, int], float]]] = []
        prev_pos: Optional[Tuple[int, int]] = None

        for key_pos, subjects in enumerate(subjects_per_key):
            if not subjects:
                # Nothing detected here: hold the camera still (leading key
                # frames are filled in below once the first position is known)
                regions.append(
                    None
                    if prev_pos is None
                    else ((prev_pos[0], prev_pos[1], win_w, win_h), 0.0)
                )
                continue

            anchor = self._choose_anchor(subjects, prev_pos, win_w, win_h)
            group = self._fill_window(anchor, subjects, win_w, win_h)
            logger.debug(
                f"Key frame {key_pos}: {len(subjects)} subject(s), anchor {anchor.label} "
                f"score={anchor.score:.3f} centre=({anchor.center[0]:.0f}, "
                f"{anchor.center[1]:.0f}), framing {len(group.members)} subject(s)"
            )

            ideal_x, ideal_y = self._ideal_position(
                group.target, win_w, win_h, frame_width, frame_height
            )
            if prev_pos is None:
                new_x, new_y = ideal_x, ideal_y
            else:
                x, y, w, h = group.target.box
                fx, fy, fw, fh = group.target.focus
                prev_x, prev_y = prev_pos
                new_x = (
                    prev_x
                    if self._still_framed(x, w, fx, fw, prev_x, win_w)
                    else ideal_x
                )
                new_y = (
                    prev_y
                    if self._still_framed(y, h, fy, fh, prev_y, win_h)
                    else ideal_y
                )
                if (new_x, new_y) != prev_pos:
                    logger.debug(
                        f"Key frame {key_pos}: framing left the dead zone, window moves "
                        f"{prev_pos} -> ({new_x}, {new_y})"
                    )

            prev_pos = (new_x, new_y)
            regions.append(((new_x, new_y, win_w, win_h), group.target.score))

        # Key frames before the first detected subject use its position
        first_window = next(r for r in regions if r is not None)[0]
        return [r if r is not None else (first_window, 0.0) for r in regions]

    # --------------------------------------------------------------- subjects

    def _build_subjects(
        self, detections: List[Dict[str, Any]], frame_width: int, frame_height: int
    ) -> List[Subject]:
        """Group a key frame's required detections into subjects and score them."""
        required = [d for d in detections if d.get("is_required", False)]
        faces = [d for d in required if d.get("class", "").lower() == "face"]
        bodies = [d for d in required if d.get("class", "").lower() != "face"]

        def to_px(d: Dict[str, Any]) -> Box:
            x = max(0.0, d["x"] * frame_width)
            y = max(0.0, d["y"] * frame_height)
            x2 = min(float(frame_width), (d["x"] + d["width"]) * frame_width)
            y2 = min(float(frame_height), (d["y"] + d["height"]) * frame_height)
            return x, y, max(0.0, x2 - x), max(0.0, y2 - y)

        subjects: List[Subject] = []
        used_faces = set()

        for body in bodies:
            body_box = to_px(body)
            bx, by, bw, bh = body_box

            # Attach the highest-priority face whose centre lies inside this body
            face_box: Optional[Box] = None
            best_face_idx, best_face_prio = None, -1.0
            for i, face in enumerate(faces):
                if i in used_faces:
                    continue
                fx, fy, fw, fh = to_px(face)
                cx, cy = fx + fw / 2, fy + fh / 2
                if bx <= cx <= bx + bw and by <= cy <= by + bh:
                    if face.get("priority", 0.0) > best_face_prio:
                        best_face_idx, best_face_prio = i, face.get("priority", 0.0)
            if best_face_idx is not None:
                used_faces.add(best_face_idx)
                face_box = to_px(faces[best_face_idx])

            priority = body.get("priority", 1.0)
            if face_box is not None:
                priority *= self.face_bonus

            # A detection may name its own focus area (normalised x, y, w, h),
            # e.g. the saliency centre of mass; a face takes precedence
            focus = face_box
            if focus is None and body.get("focus") is not None:
                fx, fy, fw, fh = body["focus"]
                focus = to_px({"x": fx, "y": fy, "width": fw, "height": fh})
                if focus[2] <= 0 or focus[3] <= 0:
                    focus = None

            subjects.append(
                Subject(
                    box=body_box,
                    focus=focus if focus is not None else body_box,
                    score=self._score(body_box, priority, frame_width, frame_height),
                    label=body.get("class", "person"),
                )
            )

        # Faces without a detected body are subjects on their own (e.g. close-ups)
        for i, face in enumerate(faces):
            if i in used_faces:
                continue
            face_box = to_px(face)
            subjects.append(
                Subject(
                    box=face_box,
                    focus=face_box,
                    score=self._score(
                        face_box, face.get("priority", 1.0), frame_width, frame_height
                    ),
                    label="face",
                )
            )

        return [s for s in subjects if s.box[2] > 0 and s.box[3] > 0]

    def _score(
        self, box: Box, priority: float, frame_width: int, frame_height: int
    ) -> float:
        """priority x sqrt(relative area) x centrality."""
        x, y, w, h = box
        area_fraction = (w * h) / float(frame_width * frame_height)
        cx = (x + w / 2) / frame_width
        cy = (y + h / 2) / frame_height
        # Distance from the frame centre: 0 at the centre, 1 at the edge
        off_centre = min(1.0, math.hypot((cx - 0.5) / 0.5, (cy - 0.5) / 0.5))
        centrality = 1.0 - self.center_weight * off_centre
        return priority * math.sqrt(area_fraction) * centrality

    # ---------------------------------------------------------------- windows

    def _choose_anchor(
        self,
        subjects: List[Subject],
        prev_pos: Optional[Tuple[int, int]],
        win_w: int,
        win_h: int,
    ) -> Subject:
        """
        The subject the window must frame. The best-scoring subject wins, unless
        a subject is already on screen in the previous window and the best one
        is not clearly (switch_margin) better than it.
        """
        best = max(subjects, key=lambda s: s.score)
        if prev_pos is None:
            return best

        prev_window = (prev_pos[0], prev_pos[1], win_w, win_h)
        on_screen = [
            s
            for s in subjects
            if self._fraction_inside(s.focus, prev_window) >= self.incumbent_overlap
        ]
        if not on_screen:
            return best

        incumbent = max(on_screen, key=lambda s: s.score)
        if best.score > incumbent.score * (1.0 + self.switch_margin):
            logger.debug(
                f"Switching to {best.label} (score {best.score:.3f} > "
                f"{1.0 + self.switch_margin:.2f} x {incumbent.score:.3f})"
            )
            return best
        return incumbent

    def _fill_window(
        self, anchor: Subject, subjects: List[Subject], win_w: int, win_h: int
    ) -> "_Group":
        """
        Greedily add subjects (by score) to the anchor while their union still
        fits inside the window.
        """
        ordered = [anchor] + sorted(
            (s for s in subjects if s is not anchor),
            key=lambda s: s.score,
            reverse=True,
        )
        union, kept = fit_boxes_greedily([s.box for s in ordered], win_w, win_h)
        members = [ordered[i] for i in kept]

        if len(members) == 1:
            # Only the anchor: keep its own focus (face) for oversized bodies
            return _Group(members=members, target=anchor)

        target = Subject(
            box=union,
            focus=union,  # the union fits in the window by construction
            score=sum(s.score for s in members),
            label="+".join(s.label for s in members),
        )
        return _Group(members=members, target=target)

    @staticmethod
    def _fraction_inside(box: Box, window: Box) -> float:
        """Fraction of box's area that lies inside window."""
        x, y, w, h = box
        wx, wy, ww, wh = window
        if w <= 0 or h <= 0:
            return 0.0
        ix = max(0.0, min(x + w, wx + ww) - max(x, wx))
        iy = max(0.0, min(y + h, wy + wh) - max(y, wy))
        return (ix * iy) / (w * h)

    def _ideal_position(
        self,
        subject: Subject,
        win_w: int,
        win_h: int,
        frame_width: int,
        frame_height: int,
    ) -> Tuple[int, int]:
        """Window position that centres the subject (or its face if it is too big)."""
        x, y, w, h = subject.box
        fx, fy, fw, fh = subject.focus

        # Horizontal: centre the whole box if it fits, otherwise centre the face
        cx = x + w / 2 if w <= win_w else fx + fw / 2
        # Vertical: centre the box if it fits; otherwise centre the face, or keep
        # the top of the body (head) in view when no face is known
        if h <= win_h:
            cy = y + h / 2
        elif subject.focus != subject.box:
            cy = fy + fh / 2
        else:
            cy = y + win_h / 2

        new_x = int(round(min(max(cx - win_w / 2, 0), frame_width - win_w)))
        new_y = int(round(min(max(cy - win_h / 2, 0), frame_height - win_h)))
        return new_x, new_y

    def _still_framed(
        self,
        start: float,
        length: float,
        focus_start: float,
        focus_length: float,
        win_start: int,
        win_length: int,
    ) -> bool:
        """
        True if the current window position still frames the subject well on
        one axis, so the window can stay where it is.
        """
        if length <= win_length:
            # Whole subject must be inside, and its centre in the dead zone
            if start < win_start or start + length > win_start + win_length:
                return False
            centre = start + length / 2
        else:
            centre = focus_start + focus_length / 2

        margin = self.dead_zone * win_length
        return win_start + margin <= centre <= win_start + win_length - margin
