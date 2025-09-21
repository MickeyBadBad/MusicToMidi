"""
Note detection module for identifying falling notes and hand separation.
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional, NamedTuple
from dataclasses import dataclass
from enum import Enum


class Hand(Enum):
    LEFT = "left"
    RIGHT = "right"
    UNKNOWN = "unknown"


@dataclass
class Note:
    """Represents a detected note."""
    x_position: int
    y_position: int
    width: int
    height: int
    color: Tuple[int, int, int]  # BGR color
    hand: Hand
    intensity: float
    timestamp: float
    midi_note: Optional[int] = None


class NoteDetector:
    """Detects falling notes and determines hand separation."""

    def __init__(self):
        # Color ranges for different hands (in HSV)
        # Cyan/light blue typically for one hand
        self.cyan_lower = np.array([85, 100, 100])
        self.cyan_upper = np.array([100, 255, 255])

        # Dark blue typically for other hand
        self.blue_lower = np.array([100, 100, 50])
        self.blue_upper = np.array([130, 255, 200])

        # General note detection parameters
        self.min_note_area = 100
        self.max_note_area = 5000

    def detect_notes(self, frame: np.ndarray, piano_bbox: Tuple[int, int, int, int],
                     timestamp: float) -> List[Note]:
        """
        Detect falling notes in the frame.

        Args:
            frame: Video frame
            piano_bbox: Bounding box of piano region (x, y, w, h)
            timestamp: Current video timestamp

        Returns:
            List of detected notes
        """
        notes = []

        # Extract the region above the piano (where notes fall)
        x, y, w, h = piano_bbox
        note_region_height = y  # Everything above the piano
        if note_region_height > 0:
            note_region = frame[:note_region_height, x:x+w]

            # Detect cyan notes (typically right hand)
            cyan_notes = self._detect_notes_by_color(
                note_region, self.cyan_lower, self.cyan_upper, Hand.RIGHT, timestamp
            )

            # Detect blue notes (typically left hand)
            blue_notes = self._detect_notes_by_color(
                note_region, self.blue_lower, self.blue_upper, Hand.LEFT, timestamp
            )

            # Adjust coordinates to full frame
            for note in cyan_notes + blue_notes:
                note.x_position += x
                notes.append(note)

        return notes

    def _detect_notes_by_color(self, region: np.ndarray, lower_hsv: np.ndarray,
                               upper_hsv: np.ndarray, hand: Hand, timestamp: float) -> List[Note]:
        """Detect notes of a specific color range."""
        notes = []

        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

        # Create mask for the color range
        mask = cv2.inRange(hsv, lower_hsv, upper_hsv)

        # Apply morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)

            # Filter by area
            if self.min_note_area <= area <= self.max_note_area:
                x, y, w, h = cv2.boundingRect(contour)

                # Calculate average color
                note_region = region[y:y+h, x:x+w]
                avg_color = np.mean(note_region.reshape(-1, 3), axis=0)

                # Calculate intensity (brightness)
                intensity = np.mean(cv2.cvtColor(note_region, cv2.COLOR_BGR2GRAY))

                notes.append(Note(
                    x_position=x + w // 2,  # Center x
                    y_position=y + h // 2,  # Center y
                    width=w,
                    height=h,
                    color=tuple(map(int, avg_color)),
                    hand=hand,
                    intensity=intensity / 255.0,  # Normalize to 0-1
                    timestamp=timestamp
                ))

        return notes

    def refine_hand_separation(self, notes: List[Note], frame_width: int) -> List[Note]:
        """
        Refine hand separation based on position and musical logic.

        Args:
            notes: List of detected notes
            frame_width: Width of the video frame

        Returns:
            Notes with refined hand assignments
        """
        if not notes:
            return notes

        # Calculate center line of the piano
        center_x = frame_width // 2

        # Separate notes by initial color detection
        cyan_notes = [n for n in notes if n.hand == Hand.RIGHT]
        blue_notes = [n for n in notes if n.hand == Hand.LEFT]

        # Refine based on position
        for note in cyan_notes:
            # If cyan note is on the left side, it might be left hand
            if note.x_position < center_x * 0.6:  # Left 60% of frame
                note.hand = Hand.LEFT

        for note in blue_notes:
            # If blue note is on the right side, it might be right hand
            if note.x_position > center_x * 1.4:  # Right 60% of frame
                note.hand = Hand.RIGHT

        return notes

    def track_note_duration(self, current_notes: List[Note], previous_notes: List[Note],
                           position_tolerance: int = 20) -> Dict[str, float]:
        """
        Track note durations by matching notes across frames.

        Args:
            current_notes: Notes detected in current frame
            previous_notes: Notes from previous frame
            position_tolerance: Maximum pixel distance to consider notes as the same

        Returns:
            Dictionary mapping note IDs to durations
        """
        note_durations = {}

        for curr_note in current_notes:
            # Find matching note in previous frame
            best_match = None
            min_distance = float('inf')

            for prev_note in previous_notes:
                distance = np.sqrt((curr_note.x_position - prev_note.x_position) ** 2 +
                                   (curr_note.y_position - prev_note.y_position) ** 2)

                if distance < min_distance and distance <= position_tolerance:
                    min_distance = distance
                    best_match = prev_note

            if best_match:
                # Calculate duration
                duration = curr_note.timestamp - best_match.timestamp
                note_id = f"{curr_note.x_position}_{curr_note.hand.value}"
                note_durations[note_id] = duration

        return note_durations

    def filter_note_regions(self, notes: List[Note], piano_region_y: int,
                           min_distance_from_piano: int = 50) -> List[Note]:
        """
        Filter out notes that are too close to the piano (likely artifacts).

        Args:
            notes: List of detected notes
            piano_region_y: Y coordinate where piano region starts
            min_distance_from_piano: Minimum distance from piano in pixels

        Returns:
            Filtered list of notes
        """
        return [
            note for note in notes
            if note.y_position < piano_region_y - min_distance_from_piano
        ]

    def get_note_velocity(self, note: Note) -> int:
        """
        Calculate MIDI velocity based on note properties.

        Args:
            note: The note object

        Returns:
            MIDI velocity (0-127)
        """
        # Base velocity on intensity and size
        size_factor = min(note.width * note.height / 1000.0, 1.0)
        velocity = int((note.intensity * 0.7 + size_factor * 0.3) * 127)
        return max(1, min(127, velocity))  # Clamp to valid MIDI range