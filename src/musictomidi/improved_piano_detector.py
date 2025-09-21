"""
Improved piano key detection with better accuracy and template matching.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import json


@dataclass
class ImprovedPianoKey:
    """Enhanced piano key with more detailed information."""
    note_name: str
    midi_number: int
    x_center: int
    x_left: int
    x_right: int
    width: int
    is_black: bool
    octave: int
    confidence: float


class ImprovedPianoDetector:
    """Improved piano key detector using template matching and pattern recognition."""

    def __init__(self):
        self.keys: List[ImprovedPianoKey] = []
        self.video_width = 1920  # Will be updated when processing
        self.piano_region_height = 100  # Will be updated
        self.calibration_data = None

    def detect_piano_layout_advanced(self, piano_region: np.ndarray,
                                    video_width: int) -> List[ImprovedPianoKey]:
        """Advanced piano layout detection using multiple techniques."""
        self.video_width = video_width
        height, width = piano_region.shape[:2]
        self.piano_region_height = height

        print(f"🎹 Analyzing piano region: {width}x{height}")

        # Method 1: Edge-based detection
        edge_keys = self._detect_keys_by_edges(piano_region)
        print(f"Edge detection found {len(edge_keys)} potential keys")

        # Method 2: Template-based detection
        template_keys = self._detect_keys_by_template(piano_region)
        print(f"Template detection found {len(template_keys)} potential keys")

        # Method 3: Statistical analysis of pixel patterns
        pattern_keys = self._detect_keys_by_patterns(piano_region)
        print(f"Pattern detection found {len(pattern_keys)} potential keys")

        # Combine and validate detections
        combined_keys = self._combine_detections(edge_keys, template_keys, pattern_keys)

        # If detection fails, use intelligent fallback
        if len(combined_keys) < 20:  # Too few keys detected
            print("⚠️  Key detection insufficient, using intelligent fallback...")
            combined_keys = self._intelligent_fallback_mapping(width)

        # Map to MIDI numbers
        final_keys = self._map_keys_to_midi(combined_keys, width)

        self.keys = final_keys
        return final_keys

    def _detect_keys_by_edges(self, piano_region: np.ndarray) -> List[Dict]:
        """Detect piano keys using edge detection and contour analysis."""
        gray = cv2.cvtColor(piano_region, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape

        # Enhance contrast for better edge detection
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)

        # Multi-scale edge detection
        edges1 = cv2.Canny(enhanced, 30, 90)
        edges2 = cv2.Canny(enhanced, 50, 150)
        edges = cv2.bitwise_or(edges1, edges2)

        # Find vertical edges (key separators)
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, height//3))
        vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vertical_kernel)

        # Find vertical line positions
        vertical_sum = np.sum(vertical_lines, axis=0)

        # Smooth the signal to reduce noise
        try:
            from scipy import ndimage
            smoothed = ndimage.gaussian_filter1d(vertical_sum, sigma=2)
        except ImportError:
            # Fallback if scipy not available
            smoothed = np.convolve(vertical_sum, np.ones(5)/5, mode='same')

        # Find peaks (key separators)
        separators = []
        threshold = np.mean(smoothed) + 0.5 * np.std(smoothed)

        for i in range(1, len(smoothed) - 1):
            if (smoothed[i] > threshold and
                smoothed[i] > smoothed[i-1] and
                smoothed[i] > smoothed[i+1]):
                separators.append(i)

        # Filter separators to remove noise
        filtered_separators = []
        min_key_width = width // 100  # Minimum reasonable key width

        for i, sep in enumerate(separators):
            if i == 0:
                filtered_separators.append(sep)
            elif sep - filtered_separators[-1] >= min_key_width:
                filtered_separators.append(sep)

        # Create key regions
        keys = []
        for i in range(len(filtered_separators) - 1):
            x_left = filtered_separators[i]
            x_right = filtered_separators[i + 1]
            x_center = (x_left + x_right) // 2
            key_width = x_right - x_left

            if key_width > min_key_width:
                # Determine if it's a black key by checking the upper region
                upper_region = gray[:height//2, x_left:x_right]
                avg_brightness = np.mean(upper_region)
                is_black = avg_brightness < 100  # Threshold for black keys

                keys.append({
                    'x_center': x_center,
                    'x_left': x_left,
                    'x_right': x_right,
                    'width': key_width,
                    'is_black': is_black,
                    'confidence': min(1.0, smoothed[x_center] / (threshold * 2))
                })

        return keys

    def _detect_keys_by_template(self, piano_region: np.ndarray) -> List[Dict]:
        """Detect keys using template matching for common Synthesia layouts."""
        gray = cv2.cvtColor(piano_region, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape

        # Create templates for white and black keys
        white_key_template = self._create_white_key_template(height)
        black_key_template = self._create_black_key_template(height)

        keys = []

        # Template matching for white keys
        white_result = cv2.matchTemplate(gray, white_key_template, cv2.TM_CCOEFF_NORMED)
        white_locations = np.where(white_result >= 0.3)

        for pt in zip(*white_locations[::-1]):
            x, y = pt
            x_center = x + white_key_template.shape[1] // 2

            keys.append({
                'x_center': x_center,
                'x_left': x,
                'x_right': x + white_key_template.shape[1],
                'width': white_key_template.shape[1],
                'is_black': False,
                'confidence': white_result[y, x]
            })

        # Template matching for black keys
        black_result = cv2.matchTemplate(gray[:height//2], black_key_template, cv2.TM_CCOEFF_NORMED)
        black_locations = np.where(black_result >= 0.3)

        for pt in zip(*black_locations[::-1]):
            x, y = pt
            x_center = x + black_key_template.shape[1] // 2

            keys.append({
                'x_center': x_center,
                'x_left': x,
                'x_right': x + black_key_template.shape[1],
                'width': black_key_template.shape[1],
                'is_black': True,
                'confidence': black_result[y, x]
            })

        return keys

    def _create_white_key_template(self, height: int) -> np.ndarray:
        """Create a template for white piano keys."""
        key_width = 20  # Approximate white key width
        template = np.ones((height, key_width), dtype=np.uint8) * 200

        # Add borders
        template[:, 0] = 50   # Left border
        template[:, -1] = 50  # Right border
        template[0, :] = 50   # Top border

        return template

    def _create_black_key_template(self, height: int) -> np.ndarray:
        """Create a template for black piano keys."""
        key_height = height // 2
        key_width = 12  # Approximate black key width
        template = np.ones((key_height, key_width), dtype=np.uint8) * 30

        # Add slight borders
        template[:, 0] = 10
        template[:, -1] = 10
        template[0, :] = 10
        template[-1, :] = 10

        return template

    def _detect_keys_by_patterns(self, piano_region: np.ndarray) -> List[Dict]:
        """Detect keys by analyzing repeating patterns in the image."""
        gray = cv2.cvtColor(piano_region, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape

        # Analyze horizontal intensity patterns
        middle_row = gray[height//2, :]  # Sample from middle of piano region

        # Find repeating patterns using autocorrelation
        correlation = np.correlate(middle_row, middle_row, mode='full')
        correlation = correlation[correlation.size//2:]

        # Find peaks in autocorrelation (repeating intervals)
        peaks = []
        for i in range(10, len(correlation)//10):  # Reasonable key spacing
            if (correlation[i] > 0.7 * correlation[0] and  # High correlation
                correlation[i] > correlation[i-1] and
                correlation[i] > correlation[i+1]):
                peaks.append(i)

        keys = []
        if peaks:
            # Use the most prominent pattern
            pattern_interval = peaks[0]

            # Generate key positions based on pattern
            for i in range(0, width, pattern_interval):
                if i + pattern_interval <= width:
                    x_center = i + pattern_interval // 2

                    # Check if it's a black key
                    upper_sample = gray[:height//3, max(0, i):min(width, i+pattern_interval)]
                    avg_brightness = np.mean(upper_sample)
                    is_black = avg_brightness < 80

                    keys.append({
                        'x_center': x_center,
                        'x_left': i,
                        'x_right': i + pattern_interval,
                        'width': pattern_interval,
                        'is_black': is_black,
                        'confidence': 0.7  # Pattern-based confidence
                    })

        return keys

    def _combine_detections(self, edge_keys: List[Dict], template_keys: List[Dict],
                           pattern_keys: List[Dict]) -> List[Dict]:
        """Combine multiple detection methods and choose the best."""
        all_keys = []

        # Weight different detection methods
        for key in edge_keys:
            key['method'] = 'edge'
            key['weight'] = 0.4
            all_keys.append(key)

        for key in template_keys:
            key['method'] = 'template'
            key['weight'] = 0.3
            all_keys.append(key)

        for key in pattern_keys:
            key['method'] = 'pattern'
            key['weight'] = 0.3
            all_keys.append(key)

        # Cluster nearby detections
        clustered_keys = []
        used_keys = set()

        for i, key in enumerate(all_keys):
            if i in used_keys:
                continue

            cluster = [key]
            cluster_x = key['x_center']

            # Find nearby keys
            for j, other_key in enumerate(all_keys[i+1:], i+1):
                if j in used_keys:
                    continue

                if abs(other_key['x_center'] - cluster_x) <= 15:  # Cluster tolerance
                    cluster.append(other_key)
                    used_keys.add(j)

            # Combine cluster into single key
            if cluster:
                # Weighted average of positions
                total_weight = sum(k['confidence'] * k['weight'] for k in cluster)
                if total_weight > 0:
                    weighted_x = sum(k['x_center'] * k['confidence'] * k['weight'] for k in cluster) / total_weight

                    # Use properties from highest confidence detection
                    best_key = max(cluster, key=lambda k: k['confidence'] * k['weight'])

                    clustered_keys.append({
                        'x_center': int(weighted_x),
                        'x_left': best_key['x_left'],
                        'x_right': best_key['x_right'],
                        'width': best_key['width'],
                        'is_black': best_key['is_black'],
                        'confidence': min(1.0, total_weight)
                    })

            used_keys.add(i)

        # Sort by x position
        clustered_keys.sort(key=lambda k: k['x_center'])

        return clustered_keys

    def _intelligent_fallback_mapping(self, width: int) -> List[Dict]:
        """Create intelligent fallback mapping when detection fails."""
        keys = []

        # Assume 88-key piano spread across video width
        # Standard piano has 52 white keys and 36 black keys
        total_keys = 88
        white_keys = 52

        # Calculate approximate white key width
        white_key_width = width // white_keys

        # Generate white keys first
        white_key_positions = []
        for i in range(white_keys):
            x_center = int((i + 0.5) * white_key_width)
            white_key_positions.append(x_center)

            keys.append({
                'x_center': x_center,
                'x_left': i * white_key_width,
                'x_right': (i + 1) * white_key_width,
                'width': white_key_width,
                'is_black': False,
                'confidence': 0.5  # Fallback confidence
            })

        # Add black keys between white keys (standard piano pattern)
        black_key_pattern = [1, 1, 0, 1, 1, 1, 0]  # Pattern within an octave
        octaves = white_keys // 7

        for octave in range(octaves):
            for i, has_black in enumerate(black_key_pattern):
                if has_black and octave * 7 + i < len(white_key_positions) - 1:
                    # Position between white keys
                    left_white = white_key_positions[octave * 7 + i]
                    right_white = white_key_positions[octave * 7 + i + 1]
                    black_x = (left_white + right_white) // 2
                    black_width = white_key_width // 2

                    keys.append({
                        'x_center': black_x,
                        'x_left': black_x - black_width // 2,
                        'x_right': black_x + black_width // 2,
                        'width': black_width,
                        'is_black': True,
                        'confidence': 0.5
                    })

        keys.sort(key=lambda k: k['x_center'])
        return keys

    def _map_keys_to_midi(self, keys: List[Dict], width: int) -> List[ImprovedPianoKey]:
        """Map detected keys to MIDI note numbers."""
        if not keys:
            return []

        # Separate white and black keys
        white_keys = [k for k in keys if not k['is_black']]
        black_keys = [k for k in keys if k['is_black']]

        white_keys.sort(key=lambda k: k['x_center'])
        black_keys.sort(key=lambda k: k['x_center'])

        final_keys = []

        # Map white keys to MIDI (C, D, E, F, G, A, B pattern)
        white_note_names = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
        start_octave = 1  # Starting octave

        for i, key in enumerate(white_keys):
            note_in_octave = i % 7
            octave = start_octave + i // 7
            note_name = white_note_names[note_in_octave]
            midi_number = self._note_name_to_midi(note_name, octave)

            final_keys.append(ImprovedPianoKey(
                note_name=f"{note_name}{octave}",
                midi_number=midi_number,
                x_center=key['x_center'],
                x_left=key['x_left'],
                x_right=key['x_right'],
                width=key['width'],
                is_black=False,
                octave=octave,
                confidence=key['confidence']
            ))

        # Map black keys
        black_note_patterns = ['C#', 'D#', None, 'F#', 'G#', 'A#', None]  # Pattern within octave

        for black_key in black_keys:
            # Find the white keys this black key is between
            left_white = None
            right_white = None

            for white_key in final_keys:
                if white_key.x_center < black_key['x_center']:
                    left_white = white_key
                elif white_key.x_center > black_key['x_center'] and right_white is None:
                    right_white = white_key
                    break

            if left_white and right_white:
                # Determine which black note this should be
                left_note = left_white.note_name[:-1]  # Remove octave
                octave = left_white.octave

                # Map based on the white key to the left
                black_note_map = {
                    'C': 'C#', 'D': 'D#', 'F': 'F#', 'G': 'G#', 'A': 'A#'
                }

                if left_note in black_note_map:
                    note_name = black_note_map[left_note]
                    midi_number = self._note_name_to_midi(note_name, octave)

                    final_keys.append(ImprovedPianoKey(
                        note_name=f"{note_name}{octave}",
                        midi_number=midi_number,
                        x_center=black_key['x_center'],
                        x_left=black_key['x_left'],
                        x_right=black_key['x_right'],
                        width=black_key['width'],
                        is_black=True,
                        octave=octave,
                        confidence=black_key['confidence']
                    ))

        # Sort final keys by x position
        final_keys.sort(key=lambda k: k.x_center)

        return final_keys

    def _note_name_to_midi(self, note_name: str, octave: int) -> int:
        """Convert note name and octave to MIDI number."""
        note_offsets = {
            'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
            'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11
        }

        if note_name in note_offsets:
            return (octave + 1) * 12 + note_offsets[note_name]
        return 60  # Default to middle C

    def get_midi_number_at_position(self, x_position: int, tolerance: int = 15) -> Optional[int]:
        """Get MIDI note number at given x position with improved accuracy."""
        # First try exact key matching
        for key in self.keys:
            if key.x_left <= x_position <= key.x_right:
                return key.midi_number

        # Then try closest key within tolerance
        closest_key = None
        min_distance = float('inf')

        for key in self.keys:
            distance = abs(key.x_center - x_position)
            if distance <= tolerance and distance < min_distance:
                min_distance = distance
                closest_key = key

        if closest_key:
            return closest_key.midi_number

        # Fallback to linear mapping
        return self._fallback_position_to_midi(x_position)

    def _fallback_position_to_midi(self, x_position: int) -> int:
        """Improved fallback linear mapping."""
        # Use detected keys range if available
        if self.keys:
            min_x = min(key.x_center for key in self.keys)
            max_x = max(key.x_center for key in self.keys)
            min_midi = min(key.midi_number for key in self.keys)
            max_midi = max(key.midi_number for key in self.keys)

            # Linear interpolation within detected range
            if max_x > min_x:
                ratio = (x_position - min_x) / (max_x - min_x)
                midi_number = int(min_midi + ratio * (max_midi - min_midi))
                return max(21, min(108, midi_number))  # Clamp to piano range

        # Default linear mapping across full video width
        ratio = x_position / self.video_width
        midi_number = int(21 + ratio * (108 - 21))  # A0 to C8
        return max(21, min(108, midi_number))