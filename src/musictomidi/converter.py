"""
Main converter class that orchestrates the video-to-MIDI conversion process.
"""

import os
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from .video_processor import VideoProcessor
from .piano_detector import PianoDetector
from .note_detector import NoteDetector, Note
from .midi_generator import MidiGenerator
from .enhanced_midi_generator import EnhancedMidiGenerator
from .midi_validator import MidiValidator


class SynthesiaToMidiConverter:
    """Main converter class for Synthesia video to MIDI conversion."""

    def __init__(self, frame_step: float = 0.1):
        """
        Initialize the converter.

        Args:
            frame_step: Time step between processed frames in seconds
        """
        self.frame_step = frame_step
        self.video_processor = None
        self.piano_detector = PianoDetector()
        self.note_detector = NoteDetector()
        self.midi_generator = MidiGenerator()
        self.enhanced_midi_generator = EnhancedMidiGenerator()
        self.midi_validator = MidiValidator()

        # Processing state
        self.piano_region_bbox = None
        self.detected_notes = {}  # timestamp -> List[Note]

    def convert(self, video_path: str, output_path: str,
                start_time: float = 0, end_time: Optional[float] = None,
                separate_hands: bool = True, method: str = "enhanced") -> bool:
        """
        Convert Synthesia video to MIDI file.

        Args:
            video_path: Path to input video file
            output_path: Path for output MIDI file
            start_time: Start time in seconds
            end_time: End time in seconds (None for full video)
            separate_hands: Whether to create separate tracks for each hand
            method: MIDI generation method ("enhanced", "mido", "pretty_midi", "music21", "midiutil")

        Returns:
            True if conversion successful, False otherwise
        """
        try:
            print(f"Starting conversion of {video_path}")

            # Open video
            with VideoProcessor(video_path) as video_proc:
                self.video_processor = video_proc

                print(f"Video info: {video_proc.fps:.2f} FPS, {video_proc.duration:.2f}s duration")

                # Detect piano region from first frame
                first_frame = video_proc.get_frame_at_time(start_time)
                if first_frame is None:
                    print("Error: Could not read first frame")
                    return False

                self._detect_piano_region(first_frame, video_proc)
                print(f"Piano region detected: {self.piano_region_bbox}")

                # Process frames
                print("Processing frames...")
                self._process_frames(video_proc, start_time, end_time)

                print(f"Detected notes in {len(self.detected_notes)} frames")

                # Generate MIDI
                print("Generating MIDI file...")
                if method == "enhanced":
                    if separate_hands:
                        success = self._generate_enhanced_midi_with_separate_hands(output_path, video_proc.fps)
                    else:
                        success = self.enhanced_midi_generator.create_enhanced_midi(
                            self.detected_notes, self.piano_detector, video_proc.fps, output_path, "mido"
                        )
                else:
                    if separate_hands:
                        success = self._generate_midi_with_separate_hands(output_path, video_proc.fps)
                    else:
                        success = self.midi_generator.create_midi_from_notes(
                            self.detected_notes, self.piano_detector, video_proc.fps, output_path
                        )

                if success:
                    print(f"MIDI file created successfully: {output_path}")
                else:
                    print("Error creating MIDI file")

                return success

        except Exception as e:
            print(f"Error during conversion: {e}")
            return False

    def _detect_piano_region(self, frame: np.ndarray, video_proc: VideoProcessor):
        """Detect and store the piano region for consistent processing."""
        piano_region, bbox = video_proc.extract_piano_region(frame)
        self.piano_region_bbox = bbox

        # Detect piano keys
        keys = self.piano_detector.detect_keys(piano_region)
        print(f"Detected {len(keys)} piano keys")

        # Debug: print some key information
        if keys:
            print(f"First key: {keys[0].note_name} at position {keys[0].x_position}")
            print(f"Last key: {keys[-1].note_name} at position {keys[-1].x_position}")

    def _process_frames(self, video_proc: VideoProcessor, start_time: float,
                        end_time: Optional[float]):
        """Process video frames and detect notes."""
        total_frames = 0

        for timestamp, frame in video_proc.get_frames(start_time, end_time, self.frame_step):
            # Detect notes in current frame
            notes = self.note_detector.detect_notes(frame, self.piano_region_bbox, timestamp)

            # Refine hand separation
            notes = self.note_detector.refine_hand_separation(notes, frame.shape[1])

            # Filter notes (remove those too close to piano)
            notes = self.note_detector.filter_note_regions(
                notes, self.piano_region_bbox[1], min_distance_from_piano=30
            )

            # Map notes to MIDI numbers
            for note in notes:
                midi_number = self.piano_detector.get_midi_number_at_position(note.x_position)
                note.midi_note = midi_number

            # Store detected notes
            if notes:
                self.detected_notes[timestamp] = notes

            total_frames += 1
            if total_frames % 50 == 0:
                print(f"Processed {total_frames} frames (timestamp: {timestamp:.2f}s)")

    def _generate_midi_with_separate_hands(self, output_path: str, fps: float) -> bool:
        """Generate MIDI file with separate tracks for each hand."""
        # Create base filename
        base_name = os.path.splitext(output_path)[0]

        # Generate combined MIDI
        combined_success = self.midi_generator.create_midi_from_notes(
            self.detected_notes, self.piano_detector, fps, output_path
        )

        # Generate separate hand files
        left_path = f"{base_name}_left_hand.mid"
        right_path = f"{base_name}_right_hand.mid"

        left_success, right_success = self.midi_generator.export_separate_hands(
            self.detected_notes, self.piano_detector, fps, left_path, right_path
        )

        if left_success:
            print(f"Left hand MIDI: {left_path}")
        if right_success:
            print(f"Right hand MIDI: {right_path}")

        return combined_success

    def _generate_enhanced_midi_with_separate_hands(self, output_path: str, fps: float) -> bool:
        """Generate enhanced MIDI file with separate tracks for each hand."""
        # Create base filename
        base_name = os.path.splitext(output_path)[0]

        # Generate combined MIDI with enhanced method
        combined_success = self.enhanced_midi_generator.create_enhanced_midi(
            self.detected_notes, self.piano_detector, fps, output_path, "mido"
        )

        # Generate comparison files with all methods
        comparison_results = self.enhanced_midi_generator.create_comparison_files(
            self.detected_notes, self.piano_detector, fps, output_path
        )

        print(f"Enhanced MIDI generation results:")
        for method, success in comparison_results.items():
            if success:
                print(f"  ✓ {method}")
            else:
                print(f"  ✗ {method}")

        return combined_success

    def analyze_video(self, video_path: str, output_analysis: bool = True) -> Dict:
        """
        Analyze video without conversion to get information about detected elements.

        Args:
            video_path: Path to video file
            output_analysis: Whether to save analysis images

        Returns:
            Dictionary with analysis results
        """
        analysis = {
            'video_info': {},
            'piano_keys': [],
            'sample_notes': [],
            'frame_analysis': {}
        }

        try:
            with VideoProcessor(video_path) as video_proc:
                # Video info
                analysis['video_info'] = {
                    'fps': video_proc.fps,
                    'duration': video_proc.duration,
                    'frame_count': video_proc.frame_count
                }

                # Analyze a few sample frames
                sample_times = [video_proc.duration * 0.25, video_proc.duration * 0.5,
                                video_proc.duration * 0.75]

                for i, sample_time in enumerate(sample_times):
                    frame = video_proc.get_frame_at_time(sample_time)
                    if frame is not None:
                        # Detect piano region
                        if self.piano_region_bbox is None:
                            self._detect_piano_region(frame, video_proc)

                        # Detect notes
                        notes = self.note_detector.detect_notes(frame, self.piano_region_bbox, sample_time)
                        analysis['sample_notes'].append({
                            'timestamp': sample_time,
                            'note_count': len(notes),
                            'notes': [(n.x_position, n.hand.value, n.intensity) for n in notes]
                        })

                        # Save analysis frame if requested
                        if output_analysis:
                            analysis_frame = self._create_analysis_frame(frame, notes)
                            cv2.imwrite(f"analysis_frame_{i}.jpg", analysis_frame)

                # Piano keys info
                analysis['piano_keys'] = [
                    {
                        'note_name': key.note_name,
                        'midi_number': key.midi_number,
                        'x_position': key.x_position,
                        'is_black': key.is_black
                    }
                    for key in self.piano_detector.keys
                ]

        except Exception as e:
            analysis['error'] = str(e)

        return analysis

    def _create_analysis_frame(self, frame: np.ndarray, notes: List[Note]) -> np.ndarray:
        """Create an annotated frame for analysis."""
        analysis_frame = frame.copy()

        # Draw piano region
        if self.piano_region_bbox:
            x, y, w, h = self.piano_region_bbox
            cv2.rectangle(analysis_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Draw detected notes
        for note in notes:
            color = (255, 0, 0) if note.hand.value == 'left' else (0, 0, 255)
            cv2.circle(analysis_frame, (note.x_position, note.y_position), 5, color, -1)

            # Add text label
            label = f"{note.hand.value[0].upper()}"
            cv2.putText(analysis_frame, label, (note.x_position - 10, note.y_position - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return analysis_frame

    def set_color_ranges(self, cyan_lower: Tuple[int, int, int], cyan_upper: Tuple[int, int, int],
                         blue_lower: Tuple[int, int, int], blue_upper: Tuple[int, int, int]):
        """
        Set custom color ranges for note detection.

        Args:
            cyan_lower: Lower HSV range for cyan notes
            cyan_upper: Upper HSV range for cyan notes
            blue_lower: Lower HSV range for blue notes
            blue_upper: Upper HSV range for blue notes
        """
        self.note_detector.cyan_lower = np.array(cyan_lower)
        self.note_detector.cyan_upper = np.array(cyan_upper)
        self.note_detector.blue_lower = np.array(blue_lower)
        self.note_detector.blue_upper = np.array(blue_upper)

    def set_tempo(self, bpm: int):
        """Set the tempo for MIDI generation."""
        self.midi_generator.set_tempo(bpm)