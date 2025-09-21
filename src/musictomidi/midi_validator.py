"""
MIDI validation and testing module for ensuring output quality.
"""

import mido
import pretty_midi
import music21
import os
import warnings
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import numpy as np


@dataclass
class MidiAnalysis:
    """Results of MIDI file analysis."""
    file_path: str
    is_valid: bool
    duration: float
    note_count: int
    track_count: int
    tempo_bpm: float
    key_signature: Optional[str]
    time_signature: Optional[str]
    instruments: List[str]
    note_range: Tuple[int, int]  # (lowest, highest)
    errors: List[str]
    warnings: List[str]
    library_used: str


class MidiValidator:
    """Comprehensive MIDI file validator and analyzer."""

    def __init__(self):
        self.supported_libraries = ["mido", "pretty_midi", "music21"]

    def validate_midi_file(self, file_path: str, library: str = "auto") -> MidiAnalysis:
        """
        Comprehensive validation of a MIDI file.

        Args:
            file_path: Path to MIDI file
            library: Library to use for validation ("mido", "pretty_midi", "music21", "auto")

        Returns:
            MidiAnalysis object with validation results
        """
        if not os.path.exists(file_path):
            return MidiAnalysis(
                file_path=file_path,
                is_valid=False,
                duration=0,
                note_count=0,
                track_count=0,
                tempo_bpm=0,
                key_signature=None,
                time_signature=None,
                instruments=[],
                note_range=(0, 0),
                errors=["File not found"],
                warnings=[],
                library_used="none"
            )

        if library == "auto":
            # Try libraries in order of preference
            for lib in self.supported_libraries:
                try:
                    return self._validate_with_library(file_path, lib)
                except Exception as e:
                    continue

            # If all fail, return error analysis
            return MidiAnalysis(
                file_path=file_path,
                is_valid=False,
                duration=0,
                note_count=0,
                track_count=0,
                tempo_bpm=0,
                key_signature=None,
                time_signature=None,
                instruments=[],
                note_range=(0, 0),
                errors=["Could not parse with any library"],
                warnings=[],
                library_used="none"
            )
        else:
            return self._validate_with_library(file_path, library)

    def _validate_with_library(self, file_path: str, library: str) -> MidiAnalysis:
        """Validate MIDI file with specific library."""
        if library == "mido":
            return self._validate_with_mido(file_path)
        elif library == "pretty_midi":
            return self._validate_with_pretty_midi(file_path)
        elif library == "music21":
            return self._validate_with_music21(file_path)
        else:
            raise ValueError(f"Unsupported library: {library}")

    def _validate_with_mido(self, file_path: str) -> MidiAnalysis:
        """Validate using mido library."""
        errors = []
        warnings_list = []

        try:
            mid = mido.MidiFile(file_path)

            # Basic file info
            duration = mid.length
            track_count = len(mid.tracks)

            # Count notes and analyze
            note_count = 0
            notes = []
            tempo_bpm = 120  # Default
            instruments = []

            for i, track in enumerate(mid.tracks):
                for msg in track:
                    if msg.type == 'note_on' and msg.velocity > 0:
                        note_count += 1
                        notes.append(msg.note)
                    elif msg.type == 'set_tempo':
                        tempo_bpm = int(60000000 / msg.tempo)
                    elif msg.type == 'program_change':
                        instruments.append(f"Program {msg.program}")

            # Note range
            note_range = (min(notes), max(notes)) if notes else (0, 0)

            # Validation checks
            if track_count == 0:
                errors.append("No tracks found")
            if note_count == 0:
                warnings_list.append("No notes found")
            if duration == 0:
                warnings_list.append("Zero duration")

            return MidiAnalysis(
                file_path=file_path,
                is_valid=len(errors) == 0,
                duration=duration,
                note_count=note_count,
                track_count=track_count,
                tempo_bpm=tempo_bpm,
                key_signature=None,  # mido doesn't easily parse this
                time_signature=None,  # mido doesn't easily parse this
                instruments=instruments or ["Piano"],
                note_range=note_range,
                errors=errors,
                warnings=warnings_list,
                library_used="mido"
            )

        except Exception as e:
            return MidiAnalysis(
                file_path=file_path,
                is_valid=False,
                duration=0,
                note_count=0,
                track_count=0,
                tempo_bpm=0,
                key_signature=None,
                time_signature=None,
                instruments=[],
                note_range=(0, 0),
                errors=[f"mido parsing error: {str(e)}"],
                warnings=[],
                library_used="mido"
            )

    def _validate_with_pretty_midi(self, file_path: str) -> MidiAnalysis:
        """Validate using pretty_midi library."""
        errors = []
        warnings_list = []

        try:
            pm = pretty_midi.PrettyMIDI(file_path)

            # Basic info
            duration = pm.get_end_time()
            track_count = len(pm.instruments)
            note_count = sum(len(inst.notes) for inst in pm.instruments)

            # Get all notes for range analysis
            all_notes = []
            instruments = []
            for inst in pm.instruments:
                instruments.append(inst.name or f"Program {inst.program}")
                all_notes.extend([note.pitch for note in inst.notes])

            note_range = (min(all_notes), max(all_notes)) if all_notes else (0, 0)

            # Estimate tempo (pretty_midi doesn't store tempo directly)
            tempo_bpm = 120  # Default, could be estimated from tempo changes

            # Validation checks
            if track_count == 0:
                errors.append("No instruments found")
            if note_count == 0:
                warnings_list.append("No notes found")
            if duration == 0:
                warnings_list.append("Zero duration")

            return MidiAnalysis(
                file_path=file_path,
                is_valid=len(errors) == 0,
                duration=duration,
                note_count=note_count,
                track_count=track_count,
                tempo_bpm=tempo_bpm,
                key_signature=None,
                time_signature=None,
                instruments=instruments,
                note_range=note_range,
                errors=errors,
                warnings=warnings_list,
                library_used="pretty_midi"
            )

        except Exception as e:
            return MidiAnalysis(
                file_path=file_path,
                is_valid=False,
                duration=0,
                note_count=0,
                track_count=0,
                tempo_bpm=0,
                key_signature=None,
                time_signature=None,
                instruments=[],
                note_range=(0, 0),
                errors=[f"pretty_midi parsing error: {str(e)}"],
                warnings=[],
                library_used="pretty_midi"
            )

    def _validate_with_music21(self, file_path: str) -> MidiAnalysis:
        """Validate using music21 library."""
        errors = []
        warnings_list = []

        try:
            # Suppress music21 warnings
            warnings.filterwarnings('ignore', category=UserWarning, module='music21')

            score = music21.converter.parse(file_path)

            # Basic info
            duration = float(score.duration.quarterLength)
            parts = score.parts
            track_count = len(parts)

            # Count notes and get instruments
            note_count = 0
            all_notes = []
            instruments = []

            for part in parts:
                instruments.append(part.partName or "Piano")
                for element in part.flat.notes:
                    if hasattr(element, 'pitch'):  # Single note
                        note_count += 1
                        all_notes.append(element.pitch.midi)
                    elif hasattr(element, 'pitches'):  # Chord
                        note_count += len(element.pitches)
                        all_notes.extend([p.midi for p in element.pitches])

            note_range = (min(all_notes), max(all_notes)) if all_notes else (0, 0)

            # Get tempo
            tempo_bpm = 120  # Default
            tempo_markings = score.flat.getElementsByClass(music21.tempo.TempoIndication)
            if tempo_markings:
                tempo_bpm = int(tempo_markings[0].number)

            # Get key signature
            key_signature = None
            key_sigs = score.flat.getElementsByClass(music21.key.KeySignature)
            if key_sigs:
                key_signature = str(key_sigs[0])

            # Get time signature
            time_signature = None
            time_sigs = score.flat.getElementsByClass(music21.meter.TimeSignature)
            if time_sigs:
                time_signature = str(time_sigs[0])

            # Validation checks
            if track_count == 0:
                errors.append("No parts found")
            if note_count == 0:
                warnings_list.append("No notes found")
            if duration == 0:
                warnings_list.append("Zero duration")

            return MidiAnalysis(
                file_path=file_path,
                is_valid=len(errors) == 0,
                duration=duration,
                note_count=note_count,
                track_count=track_count,
                tempo_bpm=tempo_bpm,
                key_signature=key_signature,
                time_signature=time_signature,
                instruments=instruments,
                note_range=note_range,
                errors=errors,
                warnings=warnings_list,
                library_used="music21"
            )

        except Exception as e:
            return MidiAnalysis(
                file_path=file_path,
                is_valid=False,
                duration=0,
                note_count=0,
                track_count=0,
                tempo_bpm=0,
                key_signature=None,
                time_signature=None,
                instruments=[],
                note_range=(0, 0),
                errors=[f"music21 parsing error: {str(e)}"],
                warnings=[],
                library_used="music21"
            )

    def compare_midi_files(self, file_paths: List[str]) -> Dict[str, MidiAnalysis]:
        """Compare multiple MIDI files and return analysis for each."""
        results = {}

        for file_path in file_paths:
            results[file_path] = self.validate_midi_file(file_path)

        return results

    def print_analysis_report(self, analysis: MidiAnalysis):
        """Print a detailed analysis report."""
        print(f"\n{'='*60}")
        print(f"MIDI FILE ANALYSIS: {os.path.basename(analysis.file_path)}")
        print(f"{'='*60}")
        print(f"Library used: {analysis.library_used}")
        print(f"Valid: {'✓' if analysis.is_valid else '✗'}")
        print(f"Duration: {analysis.duration:.2f} seconds")
        print(f"Tracks/Parts: {analysis.track_count}")
        print(f"Total notes: {analysis.note_count}")
        print(f"Tempo: {analysis.tempo_bpm} BPM")
        print(f"Note range: {analysis.note_range[0]}-{analysis.note_range[1]} (MIDI)")

        if analysis.key_signature:
            print(f"Key signature: {analysis.key_signature}")
        if analysis.time_signature:
            print(f"Time signature: {analysis.time_signature}")

        print(f"Instruments: {', '.join(analysis.instruments)}")

        if analysis.errors:
            print(f"\nERRORS:")
            for error in analysis.errors:
                print(f"  ✗ {error}")

        if analysis.warnings:
            print(f"\nWARNINGS:")
            for warning in analysis.warnings:
                print(f"  ⚠ {warning}")

    def validate_conversion_quality(self, original_video_duration: float,
                                  midi_analysis: MidiAnalysis) -> Dict[str, Any]:
        """Validate the quality of video-to-MIDI conversion."""
        quality_report = {
            "overall_score": 0,
            "duration_accuracy": 0,
            "note_density": 0,
            "recommendations": []
        }

        # Duration accuracy (should be close to video duration)
        if original_video_duration > 0:
            duration_ratio = midi_analysis.duration / original_video_duration
            if 0.8 <= duration_ratio <= 1.2:  # Within 20%
                quality_report["duration_accuracy"] = 1.0
            else:
                quality_report["duration_accuracy"] = max(0, 1 - abs(1 - duration_ratio))

        # Note density (reasonable number of notes for piano music)
        if midi_analysis.duration > 0:
            notes_per_second = midi_analysis.note_count / midi_analysis.duration
            if 1 <= notes_per_second <= 10:  # Reasonable range
                quality_report["note_density"] = 1.0
            elif notes_per_second < 1:
                quality_report["note_density"] = notes_per_second
                quality_report["recommendations"].append("Very few notes detected - check note detection sensitivity")
            else:
                quality_report["note_density"] = max(0, 1 - (notes_per_second - 10) / 10)
                quality_report["recommendations"].append("Many notes detected - may include noise")

        # Overall score
        quality_report["overall_score"] = (
            quality_report["duration_accuracy"] * 0.4 +
            quality_report["note_density"] * 0.4 +
            (1.0 if midi_analysis.is_valid else 0.0) * 0.2
        )

        # Additional recommendations
        if midi_analysis.note_count == 0:
            quality_report["recommendations"].append("No notes detected - check video processing parameters")

        if midi_analysis.track_count < 2:
            quality_report["recommendations"].append("Only one track - hand separation may not be working")

        return quality_report