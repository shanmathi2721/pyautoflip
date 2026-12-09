"""
Primary-subject crop planning for the detection method.

This replaces the old "union of all required regions" logic. The union grows
the crop window until every face/person fits, and whenever that window no longer
has the target aspect ratio the frame gets padded. Here the window never grows:

1. Required detections in a key frame are grouped into subjects (a face whose
   centre lies inside a person box belongs to that person).
2. Subjects are linked across the scene's key frames into tracks by nearest
   centre.
3. ONE track is chosen for the whole scene: the one with the highest score
   summed over all key frames (size x centrality x class). Because the choice is
   made once per scene, the crop never flips between subjects from one key frame
   to the next.
4. A fixed target_width x target_height window is placed on that subject. A dead
   zone keeps the window still while the subject stays in its central part and
   fully inside it, so detector noise does not move the camera. Key frames where
   the subject was not detected keep the previous position.

The window always has the target aspect ratio, so no padding is ever needed.
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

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
class Track:
    """The same subject followed across key frames."""

    subjects: Dict[int, Subject] = field(default_factory=dict)  # key position -> subject
    last_center: Tuple[float, float] = (0.0, 0.0)

    @property
    def score(self) -> float:
        return sum(s.score for s in self.subjects.values())


class PrimarySubjectCropper:
    """Computes fixed-size crop windows that follow one primary subject per scene."""

    def __init__(
        self,
        target_width: int,
        target_height: int,
        match_distance: float = 0.4,
        dead_zone: float = 0.25,
        face_bonus: float = 1.2,
        center_weight: float = 0.8,
    ):
        """
        Args:
            target_width: Crop window width in pixels (never changes).
            target_height: Crop window height in pixels (never changes).
            match_distance: Max centre distance (fraction of frame size) to link a
                subject to the same track in the next key frame.
            dead_zone: Fraction of the window on each side that the subject's focus
                point may drift into before the window moves. 0.25 = the subject
                may move freely within the middle 50% of the window.
            face_bonus: Score multiplier for a person whose face is visible.
            center_weight: How strongly subjects near the frame centre are
                preferred (0 = no preference, 1 = subjects at the edge score 0).
        """
        self.target_width = target_width
        self.target_height = target_height
        self.match_distance = match_distance
        self.dead_zone = dead_zone
        self.face_bonus = face_bonus
        self.center_weight = center_weight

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
        tracks = self._link_tracks(subjects_per_key, frame_width, frame_height)

        if not tracks:
            logger.debug("No required subjects in scene - using centre crop")
            centre = (
                ((frame_width - win_w) // 2, (frame_height - win_h) // 2, win_w, win_h),
                0.0,
            )
            return [centre] * num_keys

        primary = max(tracks, key=lambda t: t.score)
        for i, t in enumerate(sorted(tracks, key=lambda t: -t.score)):
            first = t.subjects[min(t.subjects)]
            logger.debug(
                f"Track {i}: {first.label} seen in {len(t.subjects)}/{num_keys} key frames, "
                f"score={t.score:.3f}, first centre=({first.center[0]:.0f}, {first.center[1]:.0f})"
                + ("  <- primary subject" if t is primary else "")
            )

        return self._place_windows(
            primary, num_keys, win_w, win_h, frame_width, frame_height
        )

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

            subjects.append(
                Subject(
                    box=body_box,
                    focus=face_box if face_box is not None else body_box,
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

    # ----------------------------------------------------------------- tracks

    def _link_tracks(
        self,
        subjects_per_key: List[List[Subject]],
        frame_width: int,
        frame_height: int,
    ) -> List[Track]:
        """Link subjects across key frames by greedy nearest-centre matching."""
        tracks: List[Track] = []

        def distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
            return math.hypot((a[0] - b[0]) / frame_width, (a[1] - b[1]) / frame_height)

        for key_pos, subjects in enumerate(subjects_per_key):
            pairs = sorted(
                (distance(track.last_center, subj.center), ti, si)
                for ti, track in enumerate(tracks)
                for si, subj in enumerate(subjects)
            )
            matched_tracks, matched_subjects = set(), set()
            for dist, ti, si in pairs:
                if dist > self.match_distance:
                    break
                if ti in matched_tracks or si in matched_subjects:
                    continue
                tracks[ti].subjects[key_pos] = subjects[si]
                tracks[ti].last_center = subjects[si].center
                matched_tracks.add(ti)
                matched_subjects.add(si)

            for si, subj in enumerate(subjects):
                if si not in matched_subjects:
                    tracks.append(Track(subjects={key_pos: subj}, last_center=subj.center))

        return tracks

    # ---------------------------------------------------------------- windows

    def _place_windows(
        self,
        track: Track,
        num_keys: int,
        win_w: int,
        win_h: int,
        frame_width: int,
        frame_height: int,
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """Place a fixed-size window on the subject at every key frame."""
        # Key frames before the subject first appears use its first position
        first_key = min(track.subjects)
        prev_x, prev_y = self._ideal_position(
            track.subjects[first_key], win_w, win_h, frame_width, frame_height
        )

        regions = []
        for key_pos in range(num_keys):
            subject = track.subjects.get(key_pos)
            if subject is None:
                # Not detected here: hold the camera still
                regions.append(((prev_x, prev_y, win_w, win_h), 0.0))
                continue

            ideal_x, ideal_y = self._ideal_position(
                subject, win_w, win_h, frame_width, frame_height
            )
            x, y, w, h = subject.box
            fx, fy, fw, fh = subject.focus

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

            if (new_x, new_y) != (prev_x, prev_y):
                logger.debug(
                    f"Key frame {key_pos}: subject left the dead zone, window moves "
                    f"({prev_x}, {prev_y}) -> ({new_x}, {new_y})"
                )
            prev_x, prev_y = new_x, new_y
            regions.append(((new_x, new_y, win_w, win_h), subject.score))

        return regions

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
