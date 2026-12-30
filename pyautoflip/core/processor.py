import time
import logging
from typing import List, Tuple, Dict, Any
import cv2
import numpy as np
from tqdm import tqdm
import concurrent.futures
import os

from pyautoflip.detection.shot_boundary import ShotBoundaryDetector
from pyautoflip.detection.face_detector import FaceDetector
from pyautoflip.detection.mediapipe_object_detector import ObjectDetector
from pyautoflip.cropping.scene_cropper import SceneCropper
from pyautoflip.cropping.saliency_cropper import SaliencyCropper
from pyautoflip.utils.video import VideoReader, VideoWriter

logger = logging.getLogger("autoflip")


class AutoFlipProcessor:
    """
    Main processor for AutoFlip video reframing.

    This class orchestrates the entire process of reframing a video:
    1. Breaking the video into shots/scenes
    2. Detecting important content in each frame
    3. Determining optimal crop windows
    4. Generating the reframed video

    Attributes:
        target_aspect_ratio (str): Target aspect ratio in "width:height" format
        motion_threshold (float): Threshold for camera motion (0.0-1.0)
        padding_method (str): Method for padding ("blur" or "solid_color")
    """

    def __init__(
        self,
        target_aspect_ratio: str = "9:16",
        motion_threshold: float = 0.5,
        padding_method: str = "blur",
        debug_mode: bool = False,
        detection_method: str = "detection",
        encoder_preset: str = "veryfast",
    ):
        """
        Initialize the AutoFlip processor.

        Args:
            target_aspect_ratio: Target aspect ratio as "width:height" (e.g., "9:16")
            motion_threshold: Threshold for camera motion (0.0-1.0)
            padding_method: Method for padding ("blur" or "solid_color")
            debug_mode: If True, draw debug visualizations
            detection_method: "detection" for face/object detection pipeline,
                            "saliency" for UNISAL saliency-based pipeline
            encoder_preset: libx264 preset for the output (e.g. "veryfast",
                            "medium"); faster presets encode quicker at slightly
                            lower quality
        """
        self.target_aspect_ratio = self._parse_aspect_ratio(target_aspect_ratio)
        self.target_aspect_ratio_str = target_aspect_ratio
        self.motion_threshold = motion_threshold
        self.padding_method = padding_method
        self.debug_mode = debug_mode
        self.detection_method = detection_method
        self.encoder_preset = encoder_preset

        logger.debug(
            f"Initializing AutoFlipProcessor with target AR: {target_aspect_ratio}, "
            f"motion threshold: {motion_threshold}, method: {detection_method}"
        )
        logger.debug(f"Debug mode: {debug_mode}, Padding method: {padding_method}")

        # Initialize detectors
        self.shot_detector = ShotBoundaryDetector()

        if detection_method == "detection":
            self.face_detector = FaceDetector()
            self.object_detector = ObjectDetector()
        # Saliency cropper is initialized lazily per scene

        # Directory for debug output
        self.debug_dir = "debug_frames"

        # Timing information
        self.timing_info = {}

    def _parse_aspect_ratio(self, aspect_ratio_str: str) -> float:
        """
        Parse aspect ratio string into a float.

        Args:
            aspect_ratio_str: Aspect ratio as "width:height" (e.g., "9:16")

        Returns:
            float: Aspect ratio as width/height
        """
        try:
            width, height = map(int, aspect_ratio_str.split(":"))
            ratio = width / height
            logger.debug(f"Parsed aspect ratio {aspect_ratio_str} to {ratio:.4f}")
            return ratio
        except (ValueError, ZeroDivisionError):
            error_msg = f"Invalid aspect ratio: {aspect_ratio_str}. Format should be 'width:height' (e.g., '9:16')."
            logger.error(error_msg)
            raise ValueError(error_msg)

    def process_video(
        self,
        input_path: str,
        output_path: str,
    ) -> str:
        """
        Process a video file and generate a reframed version.

        Uses a streaming approach to avoid loading all frames in memory at once.

        Args:
            input_path: Path to the input video file
            output_path: Path to save the output video
        Returns:
            str: Path to the output video file
        """
        # Start total timing
        total_start_time = time.time()

        # Step 1: Initialize video reader
        video_reader, metadata = self._initialize_video(input_path)

        # Step 2: Initialize video writer
        video_writer = self._initialize_writer(output_path, video_reader)

        # Step 3: Detect scene boundaries
        scene_boundaries = self._detect_scenes(input_path, metadata["frame_count"])

        # Step 4: Process the scenes. The video is read twice, front to back,
        # without seeking: once to collect the key frames and work out every
        # scene's crop windows, once to crop the frames and write them. (Seeking
        # to each key frame decoded the video from the previous keyframe every
        # time, which cost several full decodes of the video.)
        if self.detection_method == "saliency":
            total_frames_processed = self._process_scenes_saliency(
                scene_boundaries, video_reader, video_writer
            )
        else:
            total_frames_processed = self._process_scenes(
                scene_boundaries, video_reader, video_writer
            )

        # Step 5: Finish encoding (ffmpeg flushes its last frames)
        finalize_start = time.time()
        output_path = video_writer.finalize()
        self.timing_info["finalize"] = time.time() - finalize_start

        # Log summary statistics
        self._log_processing_summary(total_start_time, total_frames_processed)

        logger.debug(f"Completed processing. Output saved to: {output_path}")
        return output_path

    def _initialize_video(self, input_path: str):
        """
        Initialize the video reader and get metadata.

        Args:
            input_path: Path to the input video file

        Returns:
            video_reader: VideoReader object
            metadata: Metadata of the video: width, height, fps, frame_count, aspect_ratio, duration
        """
        logger.debug(f"Reading video: {input_path}")
        start_time = time.time()

        video_reader = VideoReader(input_path)
        metadata = video_reader.get_metadata()

        logger.debug(
            f"Video info: {metadata['width']}x{metadata['height']} @ {metadata['fps']} fps"
        )
        logger.debug(
            f"Total frames: {metadata['frame_count']} ({metadata['duration']:.2f} seconds)"
        )

        self.timing_info["video_setup"] = time.time() - start_time
        logger.debug(
            f"Video setup completed in {self.timing_info['video_setup']:.2f} seconds"
        )

        return video_reader, metadata

    def _detect_scenes(
        self, input_path: str, frame_count: int
    ) -> List[Tuple[int, int]]:
        """
        Detect scene boundaries in the video.

        Args:
            input_path: Path to the input video file
            frame_count: Number of frames in the video

        Returns:
            List of scene boundaries: [(start_frame, end_frame), ...]
        """
        logger.debug("Detecting scene boundaries...")
        start_time = time.time()

        # Scene detection always runs. It used to be skipped for videos under
        # 900 frames (assumed 30 fps), so cuts in short clips were ignored: one
        # subject track was linked across different shots and the camera started
        # panning before each cut.
        try:
            shot_boundaries = self.shot_detector.detect(input_path)

            self.timing_info["shot_detection"] = time.time() - start_time
            logger.debug(
                f"Shot detection completed in {self.timing_info['shot_detection']:.2f} seconds"
            )
            logger.debug(
                f"Found {len(shot_boundaries)} boundaries at frames {shot_boundaries}"
            )

            # If no boundaries detected, treat the entire video as one scene
            if not shot_boundaries:
                logger.warning(
                    "No scene changes detected. Treating the video as a single scene."
                )
                scene_boundaries = [(0, frame_count)]
            else:
                # Convert boundaries to scene ranges
                scene_boundaries = []
                last_boundary = 0
                for boundary in shot_boundaries:
                    scene_boundaries.append((last_boundary, boundary))
                    last_boundary = boundary
                # Add the last scene
                scene_boundaries.append((last_boundary, frame_count))

        except Exception as e:
            self.timing_info["shot_detection"] = time.time() - start_time
            logger.error(f"Scene detection failed: {e}")
            logger.warning("Falling back to processing the video as a single scene")
            scene_boundaries = [(0, frame_count)]

        logger.debug(f"Processing {len(scene_boundaries)} scenes...")
        return scene_boundaries

    def _initialize_writer(self, output_path: str, video_reader: VideoReader):
        """
        Initialize the video writer.

        Args:
            output_path: Path to save the output video
            video_reader: VideoReader object
        """
        # The audio is taken straight from the input video
        audio_source = video_reader.video_path if video_reader.has_audio() else None
        video_writer = VideoWriter(
            output_path,
            fps=video_reader.fps,
            audio_source=audio_source,
            preset=self.encoder_preset,
        )

        # Pass input metadata to the writer to help with verification
        video_writer.set_input_metadata(
            frame_count=video_reader.frame_count,
            duration=video_reader.frame_count / video_reader.fps,
        )

        return video_writer

    @staticmethod
    def _key_frame_offsets(scene_length: int) -> List[int]:
        """Key frames of a scene, as offsets from its first frame: evenly spaced
        from the first to the last frame."""
        # sample less frequently for longer scenes (>30s at 30fps)
        if scene_length > 900:  # >30 seconds at 30fps
            num_samples = min(10, max(3, scene_length // 60))  # 1 every 2 seconds
        else:
            num_samples = min(15, max(3, scene_length // 30))  # 1 every second
        return sorted([int(i) for i in np.linspace(0, scene_length - 1, num_samples)])

    @staticmethod
    def _talking_head_offsets(scene_length: int) -> List[int]:
        """Frames sampled by the talking head check: start, middle, end."""
        return [0, scene_length // 2, scene_length - 1]

    def _process_scenes(
        self,
        scene_boundaries: List[Tuple[int, int]],
        video_reader: VideoReader,
        video_writer: VideoWriter,
    ) -> int:
        """Process each scene in the video.

        Args:
            scene_boundaries: List of scene boundaries: [(start_frame, end_frame), ...]
            video_reader: VideoReader object
            video_writer: VideoWriter object

        Returns:
            Total number of frames processed
        """
        # Read 1: key frames, detections and crop windows of every scene
        detection_start_time = time.time()
        reader = ForwardFrameReader(video_reader.cap)
        scene_plans = []

        for scene_idx, (start_frame, end_frame) in tqdm(
            enumerate(scene_boundaries),
            total=len(scene_boundaries),
            desc="Analysing scenes",
        ):
            scene_length = end_frame - start_frame
            logger.debug(
                f"Analysing scene {scene_idx+1}/{len(scene_boundaries)} with {scene_length} frames..."
            )
            if scene_length <= 0:
                scene_plans.append(None)
                continue

            key_frame_data = self._process_key_frames(reader, start_frame, scene_length)
            if not key_frame_data:
                logger.error("No key frames available for scene processing")
                scene_plans.append(None)
                continue

            scene_plans.append(self._plan_scene_crop(scene_length, key_frame_data))

        self.timing_info["detection"] = time.time() - detection_start_time

        # Read 2: crop every frame and write it
        cropping_start_time = time.time()
        video_reader.reopen()
        reader = ForwardFrameReader(video_reader.cap)
        total_frames_processed = 0
        max_workers = os.cpu_count() or 4

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            for (start_frame, end_frame), plan in tqdm(
                list(zip(scene_boundaries, scene_plans)), desc="Cropping scenes"
            ):
                if plan is None:
                    # Skipped scene: its frames are not written, as before
                    continue
                cropper, rel_crop_windows = plan
                total_frames_processed += self._apply_cropping(
                    reader,
                    video_writer,
                    executor,
                    start_frame,
                    end_frame - start_frame,
                    rel_crop_windows,
                    cropper.apply_crop_window,
                )

        self.timing_info["cropping"] = time.time() - cropping_start_time

        return total_frames_processed

    def _plan_scene_crop(self, scene_length: int, key_frame_data: Dict[str, Any]):
        """Work out the crop window of every frame of a scene.

        Returns:
            (cropper, relative crop windows), the cropper being needed to apply them
        """
        cropper = SceneCropper(
            target_aspect_ratio=self.target_aspect_ratio,
            motion_threshold=self.motion_threshold,
            padding_method=self.padding_method,
            debug_mode=self.debug_mode,
        )
        try:
            rel_crop_windows = cropper.process_scene(
                key_frame_data["key_frames"],
                key_frame_data["face_detections"],
                key_frame_data["object_detections"],
                scene_length,
            )
            if not rel_crop_windows:
                raise ValueError("No crop windows generated")
        except Exception as e:
            logger.error(f"Scene cropping failed: {e}.")
            raise e
        return cropper, rel_crop_windows

    def _apply_cropping(
        self,
        reader: "ForwardFrameReader",
        video_writer: VideoWriter,
        executor: concurrent.futures.Executor,
        start_frame: int,
        scene_length: int,
        rel_crop_windows: List[Tuple],
        crop_frame,
    ) -> int:
        """Read a scene's frames in order, crop them in parallel and write them.

        Args:
            reader: Forward reader of the video
            video_writer: VideoWriter object
            executor: Thread pool for cropping
            start_frame: Start frame of the scene
            scene_length: Length of the scene
            rel_crop_windows: Crop window of every frame of the scene
            crop_frame: Function (frame, crop window) -> output frame

        Returns:
            Number of frames written
        """
        frames_processed = 0
        # Process frames in batches to avoid memory issues
        batch_size = 60
        current_frame = 0

        while current_frame < scene_length:
            batch_end = min(current_frame + batch_size, scene_length)
            batch_frames = []

            for i in range(current_frame, batch_end):
                frame = reader.read_at(start_frame + i)
                if frame is None:
                    logger.warning(f"Failed to read frame at position {start_frame + i}")
                    continue
                batch_frames.append((frame, rel_crop_windows[i]))

            cropped_batch = list(executor.map(lambda x: crop_frame(x[0], x[1]), batch_frames))
            for cropped_frame in cropped_batch:
                video_writer.write_frame(cropped_frame)
                frames_processed += 1

            current_frame = batch_end

        return frames_processed

    def _process_scenes_saliency(
        self,
        scene_boundaries: List[Tuple[int, int]],
        video_reader: VideoReader,
        video_writer: VideoWriter,
    ) -> int:
        """Process scenes using the saliency-based pipeline."""
        saliency_cropper = SaliencyCropper(
            target_aspect_ratio=self.target_aspect_ratio,
            motion_threshold=self.motion_threshold,
            padding_method=self.padding_method,
        )

        # Read 1: sampled frames and crop windows of every scene
        detection_start = time.time()
        reader = ForwardFrameReader(video_reader.cap)
        scene_plans = []

        for start_frame, end_frame in tqdm(scene_boundaries, desc="Analysing scenes"):
            scene_length = end_frame - start_frame
            if scene_length <= 0:
                scene_plans.append(None)
                continue

            # Sample key frames for this scene
            n_samples = min(scene_length, saliency_cropper.max_frames_per_scene)
            sample_indices = sorted(
                [int(i) for i in np.linspace(0, scene_length - 1, max(2, n_samples))]
            )
            frames = {}
            for idx in sorted(set(sample_indices)):
                frame = reader.read_at(start_frame + idx)
                if frame is not None:
                    frames[idx] = frame
            key_frames = [frames[idx] for idx in sample_indices if idx in frames]

            if not key_frames:
                scene_plans.append(None)
                continue

            # Process scene to get crop windows
            rel_crop_windows = saliency_cropper.process_scene(key_frames, scene_length)
            if not rel_crop_windows:
                scene_plans.append(None)
                continue
            # The split-screen decision is per scene: keep it for the render
            scene_plans.append((rel_crop_windows, saliency_cropper._split_faces))

        self.timing_info["detection"] = time.time() - detection_start

        # Read 2: crop every frame and write it
        cropping_start = time.time()
        video_reader.reopen()
        reader = ForwardFrameReader(video_reader.cap)
        total_frames_processed = 0
        max_workers = os.cpu_count() or 4

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            for (start_frame, end_frame), plan in tqdm(
                list(zip(scene_boundaries, scene_plans)), desc="Cropping scenes"
            ):
                if plan is None:
                    continue
                scene_length = end_frame - start_frame
                rel_crop_windows, saliency_cropper._split_faces = plan

                if not saliency_cropper.needs_split_screen():
                    total_frames_processed += self._apply_cropping(
                        reader,
                        video_writer,
                        executor,
                        start_frame,
                        scene_length,
                        rel_crop_windows,
                        saliency_cropper.apply_crop_window,
                    )
                    continue

                for i in range(scene_length):
                    frame = reader.read_at(start_frame + i)
                    if frame is None:
                        continue
                    result = saliency_cropper.apply_split_screen(frame)
                    if result is None:
                        result = saliency_cropper.apply_crop_window(frame, rel_crop_windows[i])
                    video_writer.write_frame(result)
                    total_frames_processed += 1

        self.timing_info["cropping"] = time.time() - cropping_start
        return total_frames_processed

    def _quick_talking_head_check(self, frames: List[np.ndarray]) -> bool:
        """
        Quick check if scene is likely a talking head (face-only content).

        Checks whether faces are consistently present in 3 frames (start,
        middle, end). This allows us to skip expensive object detection.

        Args:
            frames: The 3 sampled frames (None where a frame could not be read)

        Returns:
            True if likely a talking head scene, False otherwise
        """
        face_count = 0

        for frame in frames:
            if frame is None:
                continue
            # Use small frame for quick detection
            small_frame = cv2.resize(frame, (320, 320))
            try:
                faces = self.face_detector.detect(small_frame)
                if len(faces) > 0:
                    face_count += 1
            except Exception as e:
                logger.debug(f"Face detection failed in quick check: {e}")

        # If 2 out of 3 frames have faces, likely talking head
        is_talking_head = face_count >= 2
        logger.debug(f"Quick talking head check: {face_count}/3 frames with faces -> {is_talking_head}")
        return is_talking_head

    def _process_key_frames(
        self, reader: "ForwardFrameReader", start_frame: int, scene_length: int
    ) -> Dict[str, Any]:
        """Read the scene's key frames (in order, no seeking) and detect content."""
        relative_key_indices = self._key_frame_offsets(scene_length)
        talking_head_indices = self._talking_head_offsets(scene_length)

        logger.debug(
            f"Selected {len(relative_key_indices)} key frames for content detection"
        )

        # Read every frame the scene needs in one forward pass
        frames = {}
        for idx in sorted(set(relative_key_indices) | set(talking_head_indices)):
            frame = reader.read_at(start_frame + idx)
            if frame is not None:
                frames[idx] = frame

        # quick check if this is a talking head scene
        is_likely_talking_head = self._quick_talking_head_check(
            [frames.get(idx) for idx in talking_head_indices]
        )
        if is_likely_talking_head:
            logger.debug("Detected talking head scene - skipping object detection")

        key_frames = {}
        face_detections = {}
        object_detections = {}

        for idx in relative_key_indices:
            frame = frames.get(idx)
            if frame is None:
                logger.warning(f"Failed to read frame at position {start_frame + idx}")
                continue

            # Store frame
            key_frames[idx] = frame

            # use 320x320 for faster detection
            resized_frame = cv2.resize(frame, (320, 320))
            # Detect faces
            try:
                faces = self.face_detector.detect(resized_frame)
                face_detections[idx] = faces
            except Exception as e:
                logger.error(f"Face detection failed for frame {start_frame + idx}: {e}")
                face_detections[idx] = []

            # detect objects (skip if talking head to save time)
            if not is_likely_talking_head:
                try:
                    objects = self.object_detector.detect(resized_frame)
                    object_detections[idx] = objects
                except Exception as e:
                    logger.error(f"Object detection failed for frame {start_frame + idx}: {e}")
                    object_detections[idx] = []
            else:
                # skip object detection for talking heads
                object_detections[idx] = []

        if not key_frames:
            return None

        return {
            "key_frames": key_frames,
            "face_detections": face_detections,
            "object_detections": object_detections,
        }

    def _log_processing_summary(self, total_start_time, total_frames_processed):
        """Log the processing summary statistics."""
        total_time = time.time() - total_start_time
        self.timing_info["total"] = total_time

        print("\n===== Processing Summary =====")
        print(f"Total processing time: {self.timing_info['total']:.2f} seconds")
        print(f"Frames processed: {total_frames_processed}")
        print(
            f"Frames per second: {total_frames_processed / self.timing_info['total']:.2f}"
        )
        print(
            f"Video setup: {self.timing_info.get('video_setup', 0):.2f} seconds ({self.timing_info.get('video_setup', 0) / self.timing_info['total'] * 100:.1f}%)"
        )
        print(
            f"Shot detection: {self.timing_info['shot_detection']:.2f} seconds ({self.timing_info['shot_detection'] / self.timing_info['total'] * 100:.1f}%)"
        )
        print(
            f"Content detection: {self.timing_info['detection']:.2f} seconds ({self.timing_info['detection'] / self.timing_info['total'] * 100:.1f}%)"
        )
        print(
            f"Cropping + encoding: {self.timing_info['cropping']:.2f} seconds ({self.timing_info['cropping'] / self.timing_info['total'] * 100:.1f}%)"
        )
        print(
            f"Encoding finish: {self.timing_info.get('finalize', 0):.2f} seconds ({self.timing_info.get('finalize', 0) / self.timing_info['total'] * 100:.1f}%)"
        )
        print("===========================")


class ForwardFrameReader:
    """
    Reads frames of a cv2.VideoCapture in increasing frame order, never seeking.

    Frames that are not needed are only decoded (grab), not converted to BGR.
    """

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.position = 0  # index of the frame the next read returns
        self.ended = False

    def read_at(self, index: int):
        """Return frame `index`, or None if the video ends before it."""
        if index < self.position:
            raise ValueError(
                f"Frame {index} was requested after frame {self.position - 1}: "
                "frames must be read in increasing order"
            )
        if self.ended:
            return None
        while self.position < index:
            if not self.cap.grab():
                self.ended = True
                return None
            self.position += 1
        ret, frame = self.cap.read()
        if not ret:
            self.ended = True
            return None
        self.position += 1
        return frame
