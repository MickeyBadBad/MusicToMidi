"""
Advanced audio-visual hybrid note detection system for Synthesia videos.
Combines computer vision with audio analysis for accurate music transcription.
"""

import cv2
import numpy as np
import librosa
import soundfile as sf
from typing import List, Dict, Tuple, Optional, NamedTuple
from dataclasses import dataclass
import os
import tempfile
from .note_detector import Hand, Note
from .piano_detector import PianoDetector


@dataclass
class AudioNote:
    """Represents a note detected from audio analysis."""
    pitch_hz: float
    midi_number: int
    confidence: float
    onset_time: float
    duration: float
    velocity: int


@dataclass
class VisualNote:
    """Enhanced visual note with sustained duration tracking."""
    x_position: int
    y_position: int
    width: int
    height: int
    color: Tuple[int, int, int]
    hand: Hand
    intensity: float
    start_time: float
    end_time: float
    is_sustained: bool
    sustain_length: int  # Number of consecutive frames


@dataclass
class HybridNote:
    """Final note combining audio and visual information."""
    midi_number: int
    start_time: float
    end_time: float
    duration: float
    velocity: int
    hand: Hand
    confidence: float
    audio_confidence: float
    visual_confidence: float
    pitch_hz: Optional[float] = None


class AdvancedNoteDetector:
    """Advanced note detector using audio-visual fusion."""

    def __init__(self):
        # Visual detection parameters
        self.min_sustain_frames = 3  # Minimum frames to consider sustained
        self.sustain_overlap_threshold = 0.8  # Overlap ratio for sustained notes

        # Audio analysis parameters
        self.hop_length = 512
        self.frame_rate = 22050  # Sample rate for analysis
        self.fmin = 27.5  # Lowest piano note (A0)
        self.fmax = 4186  # Highest piano note (C8)

        # Fusion parameters
        self.audio_weight = 0.6
        self.visual_weight = 0.4
        self.pitch_tolerance_cents = 50  # Cent tolerance for matching

    def extract_audio_from_video(self, video_path: str) -> Tuple[np.ndarray, int]:
        """Extract audio track from video file."""
        # Create temporary audio file
        temp_audio = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        temp_audio.close()

        try:
            # Use ffmpeg via cv2 to extract audio
            # Note: This requires ffmpeg to be installed
            import subprocess
            cmd = [
                'ffmpeg', '-i', video_path, '-vn', '-acodec', 'pcm_s16le',
                '-ar', str(self.frame_rate), '-ac', '1', temp_audio.name, '-y'
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"Warning: Could not extract audio with ffmpeg: {result.stderr}")
                return np.array([]), self.frame_rate

            # Load the extracted audio
            audio, sr = librosa.load(temp_audio.name, sr=self.frame_rate)
            return audio, sr

        except Exception as e:
            print(f"Warning: Audio extraction failed: {e}")
            return np.array([]), self.frame_rate
        finally:
            try:
                os.unlink(temp_audio.name)
            except:
                pass

    def analyze_audio_notes(self, audio: np.ndarray, sr: int) -> List[AudioNote]:
        """Analyze audio to detect notes using librosa."""
        if len(audio) == 0:
            return []

        audio_notes = []

        try:
            # Compute chromagram for pitch detection
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr, hop_length=self.hop_length)

            # Detect onsets
            onset_frames = librosa.onset.onset_detect(
                y=audio, sr=sr, hop_length=self.hop_length,
                backtrack=True, units='frames'
            )

            # Convert frames to time
            onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=self.hop_length)

            # Pitch tracking using harmonic analysis
            pitches, magnitudes = librosa.core.piptrack(
                y=audio, sr=sr, hop_length=self.hop_length,
                fmin=self.fmin, fmax=self.fmax, threshold=0.1
            )

            # Process each onset
            for i, onset_time in enumerate(onset_times):
                onset_frame = onset_frames[i]

                # Find the strongest pitch at this onset
                pitch_indices = np.where(magnitudes[:, onset_frame] > 0)[0]
                if len(pitch_indices) > 0:
                    # Get the strongest pitch
                    strongest_idx = pitch_indices[np.argmax(magnitudes[pitch_indices, onset_frame])]
                    pitch_hz = pitches[strongest_idx, onset_frame]

                    if pitch_hz > 0:
                        # Convert to MIDI number
                        midi_number = librosa.hz_to_midi(pitch_hz)
                        midi_number = int(np.round(midi_number))

                        # Estimate duration (until next onset or end)
                        if i < len(onset_times) - 1:
                            duration = onset_times[i + 1] - onset_time
                        else:
                            duration = (len(audio) / sr) - onset_time

                        # Clip duration to reasonable bounds
                        duration = max(0.1, min(duration, 10.0))

                        # Calculate confidence and velocity
                        confidence = min(magnitudes[strongest_idx, onset_frame] * 10, 1.0)
                        velocity = int(confidence * 127)
                        velocity = max(20, min(velocity, 127))

                        audio_notes.append(AudioNote(
                            pitch_hz=pitch_hz,
                            midi_number=midi_number,
                            confidence=confidence,
                            onset_time=onset_time,
                            duration=duration,
                            velocity=velocity
                        ))

            print(f"Detected {len(audio_notes)} audio notes")
            return audio_notes

        except Exception as e:
            print(f"Error in audio analysis: {e}")
            return []

    def detect_sustained_visual_notes(self, frames_data: Dict[float, List[Note]]) -> List[VisualNote]:
        """Detect sustained notes from visual tracking with proper duration."""
        visual_notes = []

        # Sort timestamps
        timestamps = sorted(frames_data.keys())
        if len(timestamps) < 2:
            return visual_notes

        # Track note positions across frames
        active_regions = {}  # (x_center, hand) -> VisualNote

        for i, timestamp in enumerate(timestamps):
            current_notes = frames_data[timestamp]
            current_regions = set()

            # Process each note in current frame
            for note in current_notes:
                region_key = (note.x_position, note.hand)
                current_regions.add(region_key)

                # Check if this continues an existing sustained note
                found_continuation = False
                for existing_key, visual_note in list(active_regions.items()):
                    if (abs(existing_key[0] - note.x_position) <= 30 and  # Position tolerance
                        existing_key[1] == note.hand):  # Same hand

                        # Update the sustained note
                        visual_note.end_time = timestamp
                        visual_note.sustain_length += 1
                        visual_note.intensity = max(visual_note.intensity, note.intensity)
                        found_continuation = True
                        break

                if not found_continuation:
                    # Start a new sustained note
                    visual_note = VisualNote(
                        x_position=note.x_position,
                        y_position=note.y_position,
                        width=note.width,
                        height=note.height,
                        color=note.color,
                        hand=note.hand,
                        intensity=note.intensity,
                        start_time=timestamp,
                        end_time=timestamp,
                        is_sustained=False,
                        sustain_length=1
                    )
                    active_regions[region_key] = visual_note

            # Check for notes that ended (not in current frame)
            ended_regions = []
            for region_key, visual_note in active_regions.items():
                if region_key not in current_regions:
                    # Note ended, determine if it was sustained
                    visual_note.is_sustained = visual_note.sustain_length >= self.min_sustain_frames

                    # Only keep notes with reasonable duration
                    duration = visual_note.end_time - visual_note.start_time
                    if duration >= 0.1:  # At least 0.1 seconds
                        visual_notes.append(visual_note)

                    ended_regions.append(region_key)

            # Remove ended regions
            for region_key in ended_regions:
                del active_regions[region_key]

        # Handle remaining active regions at the end
        for visual_note in active_regions.values():
            visual_note.is_sustained = visual_note.sustain_length >= self.min_sustain_frames
            duration = visual_note.end_time - visual_note.start_time
            if duration >= 0.1:
                visual_notes.append(visual_note)

        print(f"Detected {len(visual_notes)} sustained visual notes")
        print(f"Sustained notes: {sum(1 for vn in visual_notes if vn.is_sustained)}")

        return visual_notes

    def fuse_audio_visual_notes(self, audio_notes: List[AudioNote],
                               visual_notes: List[VisualNote],
                               piano_detector: PianoDetector) -> List[HybridNote]:
        """Fuse audio and visual detections into final note list."""
        hybrid_notes = []

        # Match visual notes with audio notes
        used_audio_indices = set()

        for visual_note in visual_notes:
            # Get MIDI number from piano detector
            midi_number = piano_detector.get_midi_number_at_position(visual_note.x_position)
            if midi_number is None:
                continue

            # Find matching audio notes
            best_audio_match = None
            best_match_score = 0
            best_audio_idx = -1

            for i, audio_note in enumerate(audio_notes):
                if i in used_audio_indices:
                    continue

                # Check pitch similarity
                pitch_diff_cents = abs(librosa.midi_to_hz(midi_number) - audio_note.pitch_hz)
                pitch_diff_cents = abs(librosa.hz_to_midi(audio_note.pitch_hz) - midi_number) * 100

                # Check timing overlap
                time_overlap = min(visual_note.end_time, audio_note.onset_time + audio_note.duration) - \
                              max(visual_note.start_time, audio_note.onset_time)
                time_overlap = max(0, time_overlap)

                # Calculate match score
                pitch_score = max(0, 1 - pitch_diff_cents / self.pitch_tolerance_cents)
                time_score = time_overlap / max(visual_note.end_time - visual_note.start_time,
                                              audio_note.duration)

                match_score = (pitch_score * 0.7 + time_score * 0.3)

                if match_score > best_match_score and match_score > 0.3:  # Minimum threshold
                    best_match_score = match_score
                    best_audio_match = audio_note
                    best_audio_idx = i

            # Create hybrid note
            if best_audio_match:
                used_audio_indices.add(best_audio_idx)

                # Use audio timing as primary, visual as backup
                start_time = best_audio_match.onset_time
                end_time = start_time + best_audio_match.duration

                # Extend duration if visual note is longer (sustained note)
                if visual_note.is_sustained:
                    visual_duration = visual_note.end_time - visual_note.start_time
                    if visual_duration > best_audio_match.duration:
                        end_time = start_time + visual_duration

                # Calculate weighted velocity
                audio_velocity = best_audio_match.velocity
                visual_velocity = int(visual_note.intensity * 127)
                velocity = int(audio_velocity * self.audio_weight + visual_velocity * self.visual_weight)
                velocity = max(20, min(velocity, 127))

                # Calculate combined confidence
                audio_conf = best_audio_match.confidence
                visual_conf = visual_note.intensity
                combined_conf = audio_conf * self.audio_weight + visual_conf * self.visual_weight

                hybrid_notes.append(HybridNote(
                    midi_number=midi_number,
                    start_time=start_time,
                    end_time=end_time,
                    duration=end_time - start_time,
                    velocity=velocity,
                    hand=visual_note.hand,
                    confidence=combined_conf,
                    audio_confidence=audio_conf,
                    visual_confidence=visual_conf,
                    pitch_hz=best_audio_match.pitch_hz
                ))
            else:
                # Visual-only note (fallback)
                duration = visual_note.end_time - visual_note.start_time
                velocity = int(visual_note.intensity * 100) + 20  # Slightly lower confidence

                hybrid_notes.append(HybridNote(
                    midi_number=midi_number,
                    start_time=visual_note.start_time,
                    end_time=visual_note.end_time,
                    duration=duration,
                    velocity=velocity,
                    hand=visual_note.hand,
                    confidence=visual_note.intensity * 0.7,  # Lower confidence for visual-only
                    audio_confidence=0.0,
                    visual_confidence=visual_note.intensity
                ))

        # Add unmatched audio notes (audio-only detections)
        for i, audio_note in enumerate(audio_notes):
            if i not in used_audio_indices:
                # Estimate hand based on pitch (higher = right, lower = left)
                hand = Hand.RIGHT if audio_note.midi_number >= 60 else Hand.LEFT

                hybrid_notes.append(HybridNote(
                    midi_number=audio_note.midi_number,
                    start_time=audio_note.onset_time,
                    end_time=audio_note.onset_time + audio_note.duration,
                    duration=audio_note.duration,
                    velocity=audio_note.velocity,
                    hand=hand,
                    confidence=audio_note.confidence * 0.8,  # Lower confidence for audio-only
                    audio_confidence=audio_note.confidence,
                    visual_confidence=0.0,
                    pitch_hz=audio_note.pitch_hz
                ))

        # Sort by start time
        hybrid_notes.sort(key=lambda x: x.start_time)

        print(f"Created {len(hybrid_notes)} hybrid notes")
        print(f"Audio-visual matches: {sum(1 for hn in hybrid_notes if hn.audio_confidence > 0 and hn.visual_confidence > 0)}")
        print(f"Visual-only: {sum(1 for hn in hybrid_notes if hn.audio_confidence == 0)}")
        print(f"Audio-only: {sum(1 for hn in hybrid_notes if hn.visual_confidence == 0)}")

        return hybrid_notes

    def process_video_advanced(self, video_path: str, frames_data: Dict[float, List[Note]],
                              piano_detector: PianoDetector) -> List[HybridNote]:
        """Main processing function for advanced audio-visual detection."""
        print("🎵 Starting advanced audio-visual note detection...")

        # Step 1: Extract and analyze audio
        print("🎧 Extracting audio from video...")
        audio, sr = self.extract_audio_from_video(video_path)

        audio_notes = []
        if len(audio) > 0:
            print("🎼 Analyzing audio for pitch and timing...")
            audio_notes = self.analyze_audio_notes(audio, sr)
        else:
            print("⚠️  No audio detected, using visual-only detection")

        # Step 2: Process visual notes with sustained detection
        print("👁️  Processing visual notes with sustained detection...")
        visual_notes = self.detect_sustained_visual_notes(frames_data)

        # Step 3: Fuse audio and visual information
        print("🔄 Fusing audio and visual detections...")
        hybrid_notes = self.fuse_audio_visual_notes(audio_notes, visual_notes, piano_detector)

        # Step 4: Post-processing and cleanup
        print("✨ Post-processing notes...")
        hybrid_notes = self._post_process_notes(hybrid_notes)

        print(f"✅ Advanced detection complete: {len(hybrid_notes)} final notes")
        return hybrid_notes

    def _post_process_notes(self, notes: List[HybridNote]) -> List[HybridNote]:
        """Post-process notes to remove duplicates and improve timing."""
        if not notes:
            return notes

        # Remove very short notes (likely noise)
        filtered_notes = [note for note in notes if note.duration >= 0.05]

        # Merge overlapping notes with same pitch
        merged_notes = []
        for note in filtered_notes:
            # Check if this note overlaps with existing notes
            merged = False
            for existing in merged_notes:
                if (existing.midi_number == note.midi_number and
                    existing.hand == note.hand and
                    max(existing.start_time, note.start_time) < min(existing.end_time, note.end_time)):

                    # Merge the notes
                    existing.start_time = min(existing.start_time, note.start_time)
                    existing.end_time = max(existing.end_time, note.end_time)
                    existing.duration = existing.end_time - existing.start_time
                    existing.velocity = max(existing.velocity, note.velocity)
                    existing.confidence = max(existing.confidence, note.confidence)
                    merged = True
                    break

            if not merged:
                merged_notes.append(note)

        return merged_notes