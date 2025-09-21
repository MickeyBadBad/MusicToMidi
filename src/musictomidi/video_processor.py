"""
Video processing module for extracting frames and analyzing Synthesia videos.
"""

import cv2
import numpy as np
from typing import Generator, Tuple, Optional
import os


class VideoProcessor:
    """Handles video file processing and frame extraction."""

    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = None
        self.fps = None
        self.frame_count = None
        self.duration = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def open(self) -> bool:
        """Open video file and extract metadata."""
        if not os.path.exists(self.video_path):
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {self.video_path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.frame_count / self.fps if self.fps > 0 else 0

        return True

    def close(self):
        """Close video file."""
        if self.cap:
            self.cap.release()
            self.cap = None

    def get_frame_at_time(self, timestamp: float) -> Optional[np.ndarray]:
        """Get frame at specific timestamp in seconds."""
        if not self.cap:
            return None

        frame_number = int(timestamp * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.cap.read()

        return frame if ret else None

    def get_frames(self, start_time: float = 0, end_time: Optional[float] = None,
                   step: float = 1.0) -> Generator[Tuple[float, np.ndarray], None, None]:
        """
        Generate frames at specified intervals.

        Args:
            start_time: Start time in seconds
            end_time: End time in seconds (None for full video)
            step: Time step between frames in seconds

        Yields:
            Tuple of (timestamp, frame)
        """
        if not self.cap:
            return

        if end_time is None:
            end_time = self.duration

        current_time = start_time
        while current_time <= end_time:
            frame = self.get_frame_at_time(current_time)
            if frame is not None:
                yield current_time, frame
            current_time += step

    def extract_piano_region(self, frame: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Extract the piano keyboard region from the frame.

        Returns:
            Tuple of (piano_region, (x, y, w, h))
        """
        # Convert to grayscale for edge detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Find horizontal lines (piano keys)
        edges = cv2.Canny(gray, 50, 150)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)

        # Find the piano region (typically in bottom portion)
        height, width = frame.shape[:2]
        piano_region_start = int(height * 0.6)  # Look in bottom 40% of frame

        # Find horizontal lines in piano region
        piano_edges = horizontal_lines[piano_region_start:, :]

        # Find the strongest horizontal line (likely the key separator)
        line_sums = np.sum(piano_edges, axis=1)
        if len(line_sums) > 0:
            max_line_idx = np.argmax(line_sums)
            piano_y = piano_region_start + max_line_idx

            # Define piano region
            piano_height = height - piano_y
            piano_region = frame[piano_y:, :]
            bbox = (0, piano_y, width, piano_height)

            return piano_region, bbox

        # Fallback: use bottom 25% of frame
        fallback_y = int(height * 0.75)
        piano_region = frame[fallback_y:, :]
        bbox = (0, fallback_y, width, height - fallback_y)

        return piano_region, bbox