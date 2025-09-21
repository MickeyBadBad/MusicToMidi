"""
Enhanced converter with audio-visual fusion and improved note detection.
"""

import os
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from .video_processor import VideoProcessor
from .improved_piano_detector import ImprovedPianoDetector
from .note_detector import NoteDetector, Note
from .advanced_detector import AdvancedNoteDetector, HybridNote
from .enhanced_midi_generator import EnhancedMidiGenerator
from .midi_validator import MidiValidator


class EnhancedSynthesiaConverter:
    """Enhanced converter with audio-visual fusion for accurate transcription."""

    def __init__(self, frame_step: float = 0.1):
        """
        Initialize the enhanced converter.

        Args:
            frame_step: Time step between processed frames in seconds
        """
        self.frame_step = frame_step
        self.video_processor = None
        self.piano_detector = ImprovedPianoDetector()
        self.note_detector = NoteDetector()
        self.advanced_detector = AdvancedNoteDetector()
        self.midi_generator = EnhancedMidiGenerator()
        self.midi_validator = MidiValidator()

        # Processing state
        self.piano_region_bbox = None
        self.detected_notes = {}  # timestamp -> List[Note]
        self.hybrid_notes = []    # Final processed notes

    def convert_advanced(self, video_path: str, output_path: str,
                        start_time: float = 0, end_time: Optional[float] = None,
                        use_audio: bool = True) -> bool:
        """
        Convert Synthesia video to MIDI using advanced audio-visual analysis.

        Args:
            video_path: Path to input video file
            output_path: Path for output MIDI file
            start_time: Start time in seconds
            end_time: End time in seconds (None for full video)
            use_audio: Whether to use audio analysis (recommended)

        Returns:
            True if conversion successful, False otherwise
        """
        try:
            print(f"🎵 Starting enhanced conversion of {video_path}")
            print(f"🔧 Audio analysis: {'enabled' if use_audio else 'disabled'}")

            # Open video
            with VideoProcessor(video_path) as video_proc:
                self.video_processor = video_proc

                print(f"📊 Video info: {video_proc.fps:.2f} FPS, {video_proc.duration:.2f}s duration")

                # Detect piano region from first frame
                first_frame = video_proc.get_frame_at_time(start_time)
                if first_frame is None:
                    print("❌ Error: Could not read first frame")
                    return False

                self._detect_piano_region_advanced(first_frame, video_proc)
                print(f"🎹 Piano region detected: {self.piano_region_bbox}")

                # Process frames for visual detection
                print("👁️  Processing frames for visual note detection...")
                self._process_frames_advanced(video_proc, start_time, end_time)

                print(f"📈 Detected visual notes in {len(self.detected_notes)} frames")

                # Advanced audio-visual processing
                if use_audio:
                    print("🎧 Starting advanced audio-visual fusion...")
                    self.hybrid_notes = self.advanced_detector.process_video_advanced(
                        video_path, self.detected_notes, self.piano_detector
                    )
                else:
                    print("🎼 Using visual-only processing...")
                    self.hybrid_notes = self._convert_visual_to_hybrid(self.detected_notes)

                print(f"✨ Final processing: {len(self.hybrid_notes)} notes for MIDI generation")

                # Generate enhanced MIDI
                print("🎵 Generating enhanced MIDI file...")
                success = self._generate_enhanced_midi(output_path, video_proc.fps)

                if success:
                    print(f"✅ Enhanced MIDI file created: {output_path}")

                    # Validate the output
                    print("🔍 Validating output quality...")
                    self._validate_output(output_path, video_proc.duration)
                else:
                    print("❌ Error creating MIDI file")

                return success

        except Exception as e:
            print(f"❌ Error during enhanced conversion: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _detect_piano_region_advanced(self, frame: np.ndarray, video_proc: VideoProcessor):
        """Enhanced piano region detection."""
        # Get initial piano region
        piano_region, bbox = video_proc.extract_piano_region(frame)
        self.piano_region_bbox = bbox

        # Use improved piano detector
        height, width = frame.shape[:2]
        keys = self.piano_detector.detect_piano_layout_advanced(piano_region, width)

        print(f"🎹 Detected {len(keys)} piano keys")

        if keys:
            # Show key range information
            white_keys = [k for k in keys if not k.is_black]
            black_keys = [k for k in keys if k.is_black]

            if white_keys:
                first_white = min(white_keys, key=lambda k: k.x_center)
                last_white = max(white_keys, key=lambda k: k.x_center)
                print(f"🎼 Key range: {first_white.note_name} to {last_white.note_name}")
                print(f"📊 Keys: {len(white_keys)} white, {len(black_keys)} black")

                # Show confidence statistics
                avg_confidence = np.mean([k.confidence for k in keys])
                print(f"🎯 Average key detection confidence: {avg_confidence:.2f}")

    def _process_frames_advanced(self, video_proc: VideoProcessor, start_time: float,
                                end_time: Optional[float]):
        """Enhanced frame processing with better note tracking."""
        total_frames = 0
        note_counts = []

        for timestamp, frame in video_proc.get_frames(start_time, end_time, self.frame_step):
            # Detect notes in current frame
            notes = self.note_detector.detect_notes(frame, self.piano_region_bbox, timestamp)

            # Enhanced hand separation
            notes = self.note_detector.refine_hand_separation(notes, frame.shape[1])

            # Enhanced filtering
            notes = self._filter_notes_advanced(notes, frame.shape)

            # Map notes to MIDI numbers using improved detector
            valid_notes = []
            for note in notes:
                midi_number = self.piano_detector.get_midi_number_at_position(note.x_position)
                if midi_number is not None:
                    note.midi_note = midi_number
                    valid_notes.append(note)

            # Store detected notes
            if valid_notes:
                self.detected_notes[timestamp] = valid_notes
                note_counts.append(len(valid_notes))

            total_frames += 1
            if total_frames % 50 == 0:
                avg_notes = np.mean(note_counts[-50:]) if note_counts else 0
                print(f"📊 Processed {total_frames} frames (timestamp: {timestamp:.2f}s, avg notes: {avg_notes:.1f})")

        if note_counts:
            print(f"📈 Note detection statistics:")
            print(f"   Average notes per frame: {np.mean(note_counts):.1f}")
            print(f"   Max notes in frame: {max(note_counts)}")
            print(f"   Frames with notes: {len(note_counts)}/{total_frames}")

    def _filter_notes_advanced(self, notes: List[Note], frame_shape: Tuple[int, int, int]) -> List[Note]:
        """Enhanced note filtering to remove noise and artifacts."""
        if not notes:
            return notes

        height, width = frame_shape[:2]
        filtered_notes = []

        for note in notes:
            # Size filtering
            note_area = note.width * note.height
            if note_area < 50 or note_area > 5000:  # Reasonable size bounds
                continue

            # Position filtering
            if note.x_position < 0 or note.x_position >= width:
                continue
            if note.y_position < 0 or note.y_position >= height:
                continue

            # Intensity filtering
            if note.intensity < 0.1:  # Too dim
                continue

            # Aspect ratio filtering (notes shouldn't be too elongated)
            if note.width > 0 and note.height > 0:
                aspect_ratio = max(note.width, note.height) / min(note.width, note.height)
                if aspect_ratio > 10:  # Too elongated
                    continue

            filtered_notes.append(note)

        return filtered_notes

    def _convert_visual_to_hybrid(self, visual_notes: Dict[float, List[Note]]) -> List[HybridNote]:
        """Convert visual notes to hybrid format when audio is disabled."""
        hybrid_notes = []

        # Use advanced detector's visual processing
        visual_sustained = self.advanced_detector.detect_sustained_visual_notes(visual_notes)

        for visual_note in visual_sustained:
            midi_number = self.piano_detector.get_midi_number_at_position(visual_note.x_position)
            if midi_number is not None:
                duration = visual_note.end_time - visual_note.start_time
                velocity = int(visual_note.intensity * 100) + 20

                hybrid_notes.append(HybridNote(
                    midi_number=midi_number,
                    start_time=visual_note.start_time,
                    end_time=visual_note.end_time,
                    duration=duration,
                    velocity=velocity,
                    hand=visual_note.hand,
                    confidence=visual_note.intensity,
                    audio_confidence=0.0,
                    visual_confidence=visual_note.intensity
                ))

        return hybrid_notes

    def _generate_enhanced_midi(self, output_path: str, fps: float) -> bool:
        """Generate enhanced MIDI from hybrid notes."""
        if not self.hybrid_notes:
            print("⚠️  No notes to convert to MIDI")
            return False

        try:
            # Convert hybrid notes to enhanced MIDI format
            detected_notes_for_midi = self._convert_hybrid_to_midi_format()

            # Use enhanced MIDI generator
            success = self.midi_generator.create_enhanced_midi(
                detected_notes_for_midi, self.piano_detector, fps, output_path, "mido"
            )

            if success:
                # Also create comparison files
                base_name = os.path.splitext(output_path)[0]
                comparison_results = self.midi_generator.create_comparison_files(
                    detected_notes_for_midi, self.piano_detector, fps, output_path
                )

                print(f"📁 Generated MIDI variants:")
                for method, success in comparison_results.items():
                    status = "✅" if success else "❌"
                    print(f"   {status} {method}")

            return success

        except Exception as e:
            print(f"❌ Error generating MIDI: {e}")
            return False

    def _convert_hybrid_to_midi_format(self) -> Dict[float, List[Note]]:
        """Convert hybrid notes back to the format expected by MIDI generator."""
        # Group notes by their start time (approximate frame times)
        frame_times = {}

        for hybrid_note in self.hybrid_notes:
            # Quantize to frame times
            frame_time = round(hybrid_note.start_time / self.frame_step) * self.frame_step

            if frame_time not in frame_times:
                frame_times[frame_time] = []

            # Convert back to Note format
            note = Note(
                x_position=0,  # Will be calculated from MIDI number
                y_position=100,  # Placeholder
                width=20,
                height=50,
                color=(255, 255, 255),
                hand=hybrid_note.hand,
                intensity=hybrid_note.confidence,
                timestamp=hybrid_note.start_time
            )

            # Calculate x_position from MIDI number for consistency
            for piano_key in self.piano_detector.keys:
                if piano_key.midi_number == hybrid_note.midi_number:
                    note.x_position = piano_key.x_center
                    break
            else:
                # Fallback calculation
                note.x_position = int((hybrid_note.midi_number - 21) / 87 * 1920)

            note.midi_note = hybrid_note.midi_number
            frame_times[frame_time].append(note)

        return frame_times

    def _validate_output(self, output_path: str, video_duration: float):
        """Validate the generated MIDI output."""
        analysis = self.midi_validator.validate_midi_file(output_path)
        quality = self.midi_validator.validate_conversion_quality(video_duration, analysis)

        print(f"📊 Output validation:")
        print(f"   ✅ Valid MIDI: {analysis.is_valid}")
        print(f"   🎼 Notes: {analysis.note_count}")
        print(f"   ⏱️  Duration: {analysis.duration:.1f}s")
        print(f"   🎯 Quality score: {quality['overall_score']:.2f}/1.0")

        if analysis.errors:
            print(f"   ❌ Errors: {', '.join(analysis.errors)}")

        if quality['recommendations']:
            print(f"   💡 Recommendations:")
            for rec in quality['recommendations'][:3]:  # Show top 3
                print(f"      • {rec}")

    def analyze_video_advanced(self, video_path: str) -> Dict:
        """Advanced video analysis with detailed reporting."""
        analysis = {
            'video_info': {},
            'piano_analysis': {},
            'note_analysis': {},
            'quality_assessment': {}
        }

        try:
            with VideoProcessor(video_path) as video_proc:
                # Video info
                analysis['video_info'] = {
                    'fps': video_proc.fps,
                    'duration': video_proc.duration,
                    'frame_count': video_proc.frame_count
                }

                # Analyze first frame for piano detection
                first_frame = video_proc.get_frame_at_time(0)
                if first_frame is not None:
                    self._detect_piano_region_advanced(first_frame, video_proc)

                    analysis['piano_analysis'] = {
                        'keys_detected': len(self.piano_detector.keys),
                        'white_keys': len([k for k in self.piano_detector.keys if not k.is_black]),
                        'black_keys': len([k for k in self.piano_detector.keys if k.is_black]),
                        'avg_confidence': np.mean([k.confidence for k in self.piano_detector.keys]) if self.piano_detector.keys else 0,
                        'key_range': self._get_key_range()
                    }

                # Sample note detection
                sample_times = [video_proc.duration * 0.2, video_proc.duration * 0.5, video_proc.duration * 0.8]
                note_samples = []

                for sample_time in sample_times:
                    frame = video_proc.get_frame_at_time(sample_time)
                    if frame is not None:
                        notes = self.note_detector.detect_notes(frame, self.piano_region_bbox, sample_time)
                        notes = self._filter_notes_advanced(notes, frame.shape)

                        note_samples.append({
                            'timestamp': sample_time,
                            'note_count': len(notes),
                            'avg_intensity': np.mean([n.intensity for n in notes]) if notes else 0,
                            'hand_distribution': {
                                'left': len([n for n in notes if n.hand.value == 'left']),
                                'right': len([n for n in notes if n.hand.value == 'right'])
                            }
                        })

                analysis['note_analysis'] = {
                    'samples': note_samples,
                    'avg_notes_per_frame': np.mean([s['note_count'] for s in note_samples]),
                    'detection_success_rate': len([s for s in note_samples if s['note_count'] > 0]) / len(note_samples) if note_samples else 0
                }

                # Quality assessment
                analysis['quality_assessment'] = self._assess_detection_quality(analysis)

        except Exception as e:
            analysis['error'] = str(e)

        return analysis

    def _get_key_range(self) -> Dict:
        """Get the range of detected piano keys."""
        if not self.piano_detector.keys:
            return {}

        first_key = min(self.piano_detector.keys, key=lambda k: k.midi_number)
        last_key = max(self.piano_detector.keys, key=lambda k: k.midi_number)

        return {
            'first_note': first_key.note_name,
            'last_note': last_key.note_name,
            'midi_range': f"{first_key.midi_number}-{last_key.midi_number}",
            'span_octaves': (last_key.midi_number - first_key.midi_number) / 12
        }

    def _assess_detection_quality(self, analysis: Dict) -> Dict:
        """Assess the quality of detection for the video."""
        quality = {
            'piano_detection_quality': 'unknown',
            'note_detection_quality': 'unknown',
            'overall_suitability': 'unknown',
            'recommendations': []
        }

        # Piano detection quality
        piano_data = analysis.get('piano_analysis', {})
        keys_detected = piano_data.get('keys_detected', 0)
        avg_confidence = piano_data.get('avg_confidence', 0)

        if keys_detected >= 50 and avg_confidence >= 0.7:
            quality['piano_detection_quality'] = 'excellent'
        elif keys_detected >= 30 and avg_confidence >= 0.5:
            quality['piano_detection_quality'] = 'good'
        elif keys_detected >= 20:
            quality['piano_detection_quality'] = 'fair'
        else:
            quality['piano_detection_quality'] = 'poor'
            quality['recommendations'].append("Piano key detection is low - consider improving video quality")

        # Note detection quality
        note_data = analysis.get('note_analysis', {})
        avg_notes = note_data.get('avg_notes_per_frame', 0)
        success_rate = note_data.get('detection_success_rate', 0)

        if avg_notes >= 5 and success_rate >= 0.8:
            quality['note_detection_quality'] = 'excellent'
        elif avg_notes >= 2 and success_rate >= 0.6:
            quality['note_detection_quality'] = 'good'
        elif avg_notes >= 1:
            quality['note_detection_quality'] = 'fair'
        else:
            quality['note_detection_quality'] = 'poor'
            quality['recommendations'].append("Low note detection - check if video contains visible falling notes")

        # Overall suitability
        if (quality['piano_detection_quality'] in ['excellent', 'good'] and
            quality['note_detection_quality'] in ['excellent', 'good']):
            quality['overall_suitability'] = 'excellent'
        elif (quality['piano_detection_quality'] in ['good', 'fair'] and
              quality['note_detection_quality'] in ['good', 'fair']):
            quality['overall_suitability'] = 'good'
        else:
            quality['overall_suitability'] = 'challenging'
            quality['recommendations'].append("This video may be challenging to convert accurately")

        return quality