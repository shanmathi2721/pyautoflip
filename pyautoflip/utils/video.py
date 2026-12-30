import os
import logging
import tempfile
import subprocess
from fractions import Fraction
from typing import Dict, Any, Optional

import cv2
import numpy as np

logger = logging.getLogger("autoflip.utils.video")


class VideoReader:
    """
    Utility for reading video files.

    VideoReader provides functionality for loading video frames,
    extracting metadata and checking for an audio stream.
    """

    def __init__(self, video_path: str):
        """
        Initialize the video reader.

        Args:
            video_path: Path to the video file
        """
        self.video_path = video_path

        # Open the video file
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            logger.error(f"Could not open video: {video_path}", exc_info=True)
            raise ValueError(f"Could not open video: {video_path}")

        # Get video properties
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def get_metadata(self) -> Dict[str, Any]:
        """
        Get video metadata.

        Returns:
            Dictionary containing video metadata: width, height, fps, frame_count, aspect_ratio, duration
        """
        return {
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "aspect_ratio": self.width / self.height,
            "duration": self.frame_count / self.fps if self.fps > 0 else 0,
        }

    def has_audio(self) -> bool:
        """Whether the video file has an audio stream (needs ffprobe)."""
        try:
            result = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-select_streams", "a",
                    "-show_entries", "stream=index",
                    "-of", "csv=p=0",
                    self.video_path,
                ],
                check=True, capture_output=True, text=True,
            )
            return bool(result.stdout.strip())
        except (subprocess.SubprocessError, OSError) as e:
            logger.warning(f"Could not check the video for audio: {e}")
            return False

    def reopen(self) -> None:
        """Reopen the video so the next read() returns frame 0."""
        self.cap.release()
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Could not reopen video: {self.video_path}")

    def __del__(self):
        """Clean up resources."""
        if hasattr(self, "cap") and self.cap.isOpened():
            self.cap.release()


class VideoWriter:
    """
    Writes frames straight into one ffmpeg process.

    ffmpeg encodes the frames with libx264 and, when an audio source is given,
    adds its audio in the same step, so the video is encoded only once. (It used
    to be written with OpenCV first and then encoded a second time by ffmpeg to
    add the audio.) ffmpeg must be installed.
    """

    def __init__(
        self,
        output_path: str,
        fps: float = 30.0,
        audio_source: Optional[str] = None,
        frame_size: Optional[tuple] = None,
        crf: int = 18,
        preset: str = "veryfast",
    ):
        """
        Initialize the video writer.

        Args:
            output_path: Path to save the output video
            fps: Frames per second for the output video
            audio_source: File whose first audio stream is added (usually the
                          input video), or None for no audio
            frame_size: Optional (width, height) tuple. If None, will be determined
                       from the first frame passed to write_frame
            crf: libx264 quality (lower is better, 18 is visually lossless)
            preset: libx264 speed preset (ultrafast ... veryslow); faster presets
                    encode quicker at slightly lower quality
        """
        self.output_path = output_path
        self.fps = fps
        self.audio_source = audio_source
        self.frame_size = frame_size
        self.crf = crf
        self.preset = preset
        self.process = None
        self._stderr = None
        self.frame_count = 0
        self.total_expected_frames = None
        self.input_frame_count = None  # Used to verify consistency
        self.input_duration = None  # Used to verify output duration

    def set_input_metadata(self, frame_count: int, duration: float):
        """Set metadata from input video for verification purposes."""
        self.input_frame_count = frame_count
        self.input_duration = duration

    def _init_writer(self, frame: np.ndarray) -> None:
        """Start ffmpeg once the frame size is known."""
        if self.process is not None:
            return

        if self.frame_size is None:
            height, width = frame.shape[:2]
            self.frame_size = (width, height)
        width, height = self.frame_size

        # Exact frame rate: 29.97 is really 30000/1001
        rate = Fraction(self.fps).limit_denominator(1001)

        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            # Raw BGR frames from this process
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-framerate", f"{rate.numerator}/{rate.denominator}",
            "-i", "pipe:0",
        ]
        if self.audio_source:
            cmd += ["-i", self.audio_source]
        cmd += ["-map", "0:v:0"]
        if self.audio_source:
            # No "-shortest": it trimmed video frames when the audio track was
            # slightly shorter, breaking frame alignment with the input.
            cmd += ["-map", "1:a:0", "-c:a", "aac"]
        if width % 2 or height % 2:
            # yuv420p needs even dimensions: drop the odd last row / column
            cmd += ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2"]
        cmd += [
            "-c:v", "libx264", "-crf", str(self.crf), "-preset", self.preset,
            "-pix_fmt", "yuv420p",
            self.output_path,
        ]

        # stderr goes to a file so a full pipe can never block ffmpeg
        self._stderr = tempfile.TemporaryFile()
        self.process = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._stderr
        )

        logger.debug(
            f"Started ffmpeg for {width}x{height} @ {rate} fps, preset {self.preset}, "
            f"crf {self.crf}, audio: {bool(self.audio_source)}"
        )

    def _ffmpeg_error(self) -> str:
        """ffmpeg's error output, for exceptions."""
        if self._stderr is None:
            return ""
        self._stderr.seek(0)
        return self._stderr.read().decode(errors="replace").strip()

    def _fail(self, message: str) -> None:
        """Stop ffmpeg, remove the partial output and raise."""
        if self.process is not None:
            self.process.kill()
            self.process.wait()
        error = self._ffmpeg_error()
        self.process = None
        if os.path.exists(self.output_path):
            try:
                os.remove(self.output_path)
            except OSError:
                pass
        raise RuntimeError(f"{message}: {error}" if error else message)

    def write_frame(self, frame: np.ndarray) -> None:
        """
        Write a single frame to the video.

        Args:
            frame: Video frame to write
        """
        if self.process is None:
            self._init_writer(frame)

        # Ensure the frame has the correct data type
        if frame.dtype != np.uint8:
            logger.warning(f"Converting frame from {frame.dtype} to uint8")
            if np.issubdtype(frame.dtype, np.floating):
                # Scale float values to 0-255 range
                frame = cv2.convertScaleAbs(frame, alpha=255.0)
            else:
                # For other types, use convertScaleAbs for proper conversion
                frame = cv2.convertScaleAbs(frame)

        # Ensure the frame has 3 channels in BGR format (OpenCV's default)
        if len(frame.shape) == 2:  # Grayscale
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:  # RGBA
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        elif frame.shape[2] != 3:  # Not RGB/BGR
            raise ValueError(f"Unsupported number of channels: {frame.shape[2]}")

        # Ensure the frame has the correct size
        current_height, current_width = frame.shape[:2]
        target_width, target_height = self.frame_size

        if current_width != target_width or current_height != target_height:
            logger.warning(
                f"Resizing frame from {current_width}x{current_height} to {target_width}x{target_height}"
            )
            frame = cv2.resize(frame, self.frame_size)

        try:
            self.process.stdin.write(np.ascontiguousarray(frame).data)
        except (BrokenPipeError, OSError):
            self._fail("ffmpeg stopped while writing the video")
        self.frame_count += 1

        # Show progress at intervals if total frames is known
        if self.total_expected_frames:
            if self.frame_count % max(1, self.total_expected_frames // 100) == 0:
                logger.debug(
                    f"Writing frame {self.frame_count}/{self.total_expected_frames} "
                    f"({self.frame_count / self.total_expected_frames * 100:.1f}%)"
                )

    def finalize(self) -> str:
        """
        Finish encoding and return the path.

        This method should be called after all frames have been written.

        Returns:
            Path to the output video file
        """
        if self.process is None:
            raise ValueError("No frames have been written")

        try:
            self.process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        return_code = self.process.wait()
        if return_code != 0:
            self._fail(f"ffmpeg failed with exit code {return_code}")
        self.process = None
        self._stderr.close()
        self._stderr = None

        logger.debug(f"Wrote {self.frame_count} frames to {self.output_path}")
        if self.input_frame_count and self.frame_count != self.input_frame_count:
            logger.debug(
                f"Input reported {self.input_frame_count} frames, wrote {self.frame_count}"
            )

        return self.output_path

    def __del__(self):
        """Clean up resources."""
        if getattr(self, "process", None) is not None:
            try:
                self.process.kill()
                self.process.wait()
            except OSError:
                pass
        if getattr(self, "_stderr", None) is not None:
            self._stderr.close()
