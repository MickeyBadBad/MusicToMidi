"""
Piano key detection and mapping module.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class PianoKey:
    """Represents a piano key with its properties."""
    note_name: str
    midi_number: int
    x_position: int
    width: int
    is_black: bool
    octave: int


class PianoDetector:
    """Detects piano keys and maps them to MIDI notes."""

    def __init__(self):
        self.keys: List[PianoKey] = []
        self.key_positions: Dict[int, PianoKey] = {}  # x_position -> PianoKey

    def detect_keys(self, piano_region: np.ndarray) -> List[PianoKey]:
        """
        Detect piano keys in the given piano region.

        Args:
            piano_region: Image containing only the piano keyboard

        Returns:
            List of detected piano keys
        """
        height, width = piano_region.shape[:2]

        # Convert to grayscale
        gray = cv2.cvtColor(piano_region, cv2.COLOR_BGR2GRAY)

        # Detect white keys first (they're larger and easier to detect)
        white_keys = self._detect_white_keys(gray)

        # Detect black keys
        black_keys = self._detect_black_keys(gray, white_keys)

        # Combine and sort by x position
        all_keys = white_keys + black_keys
        all_keys.sort(key=lambda k: k.x_position)

        # Map to MIDI notes
        self._map_to_midi_notes(all_keys, width)

        self.keys = all_keys
        self.key_positions = {key.x_position: key for key in all_keys}

        return self.keys

    def _detect_white_keys(self, gray: np.ndarray) -> List[PianoKey]:
        """Detect white piano keys."""
        height, width = gray.shape

        # Find vertical edges (key separators)
        edges = cv2.Canny(gray, 50, 150)
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20))
        vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vertical_kernel)

        # Find vertical line positions
        vertical_sums = np.sum(vertical_lines, axis=0)
        key_separators = []

        # Find peaks in vertical line sums
        threshold = np.mean(vertical_sums) + np.std(vertical_sums)
        for i in range(1, len(vertical_sums) - 1):
            if (vertical_sums[i] > threshold and
                vertical_sums[i] > vertical_sums[i-1] and
                vertical_sums[i] > vertical_sums[i+1]):
                key_separators.append(i)

        # Create white keys from separators
        white_keys = []
        if len(key_separators) >= 2:
            for i in range(len(key_separators) - 1):
                x_start = key_separators[i]
                x_end = key_separators[i + 1]
                key_width = x_end - x_start

                if key_width > 10:  # Minimum key width
                    white_keys.append(PianoKey(
                        note_name="",  # Will be set later
                        midi_number=0,  # Will be set later
                        x_position=x_start + key_width // 2,
                        width=key_width,
                        is_black=False,
                        octave=0  # Will be set later
                    ))

        return white_keys

    def _detect_black_keys(self, gray: np.ndarray, white_keys: List[PianoKey]) -> List[PianoKey]:
        """Detect black piano keys."""
        height, width = gray.shape

        # Look for dark regions in the upper portion of the piano
        upper_region = gray[:height//2, :]

        # Threshold to find dark regions (black keys)
        _, binary = cv2.threshold(upper_region, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = cv2.bitwise_not(binary)  # Invert so black keys are white

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        black_keys = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)

            # Filter by size (black keys should be smaller than white keys)
            if w > 5 and h > 10 and w < width // 20:  # Reasonable black key size
                center_x = x + w // 2

                # Check if this black key is between white keys
                if self._is_between_white_keys(center_x, white_keys):
                    black_keys.append(PianoKey(
                        note_name="",  # Will be set later
                        midi_number=0,  # Will be set later
                        x_position=center_x,
                        width=w,
                        is_black=True,
                        octave=0  # Will be set later
                    ))

        return black_keys

    def _is_between_white_keys(self, x_position: int, white_keys: List[PianoKey]) -> bool:
        """Check if a position is between two white keys."""
        for i in range(len(white_keys) - 1):
            left_key = white_keys[i]
            right_key = white_keys[i + 1]

            left_edge = left_key.x_position + left_key.width // 2
            right_edge = right_key.x_position - right_key.width // 2

            if left_edge < x_position < right_edge:
                return True

        return False

    def _map_to_midi_notes(self, keys: List[PianoKey], piano_width: int):
        """Map detected keys to MIDI note numbers."""
        if not keys:
            return

        # Standard piano layout: C, C#, D, D#, E, F, F#, G, G#, A, A#, B
        white_note_pattern = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
        black_note_pattern = ['C#', 'D#', None, 'F#', 'G#', 'A#', None]  # None for E# and B#

        # Estimate the starting octave based on key count
        white_keys = [k for k in keys if not k.is_black]
        estimated_octaves = len(white_keys) / 7

        # Assume we start around C3 for a typical Synthesia video
        start_octave = max(1, int(4 - estimated_octaves / 2))

        # Map white keys first
        white_key_index = 0
        for key in keys:
            if not key.is_black:
                octave = start_octave + white_key_index // 7
                note_index = white_key_index % 7
                note_name = white_note_pattern[note_index]

                key.note_name = f"{note_name}{octave}"
                key.octave = octave
                key.midi_number = self._note_to_midi(note_name, octave)

                white_key_index += 1

        # Map black keys
        for key in keys:
            if key.is_black:
                # Find adjacent white keys
                left_white = None
                right_white = None

                for white_key in [k for k in keys if not k.is_black]:
                    if white_key.x_position < key.x_position:
                        if left_white is None or white_key.x_position > left_white.x_position:
                            left_white = white_key
                    elif white_key.x_position > key.x_position:
                        if right_white is None or white_key.x_position < right_white.x_position:
                            right_white = white_key

                if left_white and right_white:
                    # Determine which black key this is based on white key pattern
                    left_note = left_white.note_name[:-1]  # Remove octave
                    octave = left_white.octave

                    if left_note == 'C':
                        key.note_name = f"C#{octave}"
                        key.midi_number = self._note_to_midi('C#', octave)
                    elif left_note == 'D':
                        key.note_name = f"D#{octave}"
                        key.midi_number = self._note_to_midi('D#', octave)
                    elif left_note == 'F':
                        key.note_name = f"F#{octave}"
                        key.midi_number = self._note_to_midi('F#', octave)
                    elif left_note == 'G':
                        key.note_name = f"G#{octave}"
                        key.midi_number = self._note_to_midi('G#', octave)
                    elif left_note == 'A':
                        key.note_name = f"A#{octave}"
                        key.midi_number = self._note_to_midi('A#', octave)

                    key.octave = octave

    def _note_to_midi(self, note_name: str, octave: int) -> int:
        """Convert note name and octave to MIDI number."""
        note_offsets = {
            'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
            'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11
        }

        if note_name in note_offsets:
            return (octave + 1) * 12 + note_offsets[note_name]
        return 60  # Default to middle C

    def get_key_at_position(self, x_position: int, tolerance: int = 10) -> Optional[PianoKey]:
        """Get the piano key at a given x position."""
        for key in self.keys:
            if abs(key.x_position - x_position) <= tolerance:
                return key
        return None

    def get_midi_number_at_position(self, x_position: int, tolerance: int = 10) -> Optional[int]:
        """Get MIDI note number at a given x position."""
        key = self.get_key_at_position(x_position, tolerance)
        if key:
            return key.midi_number
        else:
            # Fallback: create a simple linear mapping if no keys detected
            return self._fallback_position_to_midi(x_position)

    def _fallback_position_to_midi(self, x_position: int, width: int = 1920) -> int:
        """
        Fallback linear mapping from x position to MIDI note.
        Assumes a standard 88-key piano layout across the video width.
        """
        # Standard piano range: A0 (MIDI 21) to C8 (MIDI 108) - 88 keys
        # Map video width to piano range
        piano_start_midi = 21  # A0
        piano_end_midi = 108   # C8
        piano_range = piano_end_midi - piano_start_midi

        # Normalize x position to 0-1 range
        normalized_x = max(0, min(1, x_position / width))

        # Map to MIDI range
        midi_number = int(piano_start_midi + (normalized_x * piano_range))

        # Clamp to valid range
        return max(piano_start_midi, min(piano_end_midi, midi_number))