"""
Enhanced MIDI file generation with multiple library support and validation.
"""

import mido
from mido import MidiFile, MidiTrack, Message, MetaMessage

# Optional imports with fallbacks
try:
    import pretty_midi
    PRETTY_MIDI_AVAILABLE = True
except ImportError:
    PRETTY_MIDI_AVAILABLE = False
    print("Warning: pretty_midi not available")

try:
    import music21
    MUSIC21_AVAILABLE = True
except ImportError:
    MUSIC21_AVAILABLE = False
    print("Warning: music21 not available")

try:
    from midiutil import MIDIFile
    MIDIUTIL_AVAILABLE = True
except ImportError:
    MIDIUTIL_AVAILABLE = False
    print("Warning: midiutil not available")
import numpy as np
import os
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass, field
from .note_detector import Note, Hand
import tempfile
import warnings


@dataclass
class EnhancedMidiNote:
    """Enhanced MIDI note with more detailed information."""
    midi_number: int
    velocity: int
    start_time: float
    end_time: float
    duration: float
    hand: Hand
    channel: int = 0
    pitch_bend: int = 0
    note_name: Optional[str] = None


class EnhancedMidiGenerator:
    """Enhanced MIDI generator with multiple library support and validation."""

    def __init__(self, ticks_per_beat: int = 480, tempo_bpm: int = 120):
        self.ticks_per_beat = ticks_per_beat
        self.tempo_bpm = tempo_bpm
        self.tempo_microseconds = int(60000000 / tempo_bpm)

    def create_enhanced_midi(self, detected_notes: Dict[float, List[Note]],
                           piano_detector, fps: float, output_path: str,
                           method: str = "mido") -> bool:
        """
        Create enhanced MIDI file using specified method.

        Args:
            detected_notes: Dictionary mapping timestamps to detected notes
            piano_detector: Piano detector instance
            fps: Video frames per second
            output_path: Output MIDI file path
            method: Generation method ("mido", "pretty_midi", "music21", "midiutil")

        Returns:
            True if successful, False otherwise
        """
        try:
            # Convert to enhanced MIDI notes
            enhanced_notes = self._process_to_enhanced_notes(detected_notes, piano_detector, fps)

            if method == "mido":
                return self._create_with_mido(enhanced_notes, output_path)
            elif method == "pretty_midi":
                if PRETTY_MIDI_AVAILABLE:
                    return self._create_with_pretty_midi(enhanced_notes, output_path)
                else:
                    print("pretty_midi not available, falling back to mido")
                    return self._create_with_mido(enhanced_notes, output_path)
            elif method == "music21":
                if MUSIC21_AVAILABLE:
                    return self._create_with_music21(enhanced_notes, output_path)
                else:
                    print("music21 not available, falling back to mido")
                    return self._create_with_mido(enhanced_notes, output_path)
            elif method == "midiutil":
                if MIDIUTIL_AVAILABLE:
                    return self._create_with_midiutil(enhanced_notes, output_path)
                else:
                    print("midiutil not available, falling back to mido")
                    return self._create_with_mido(enhanced_notes, output_path)
            else:
                print(f"Unknown method: {method}")
                return False

        except Exception as e:
            print(f"Error creating enhanced MIDI: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _process_to_enhanced_notes(self, detected_notes: Dict[float, List[Note]],
                                 piano_detector, fps: float) -> List[EnhancedMidiNote]:
        """Process detected notes into enhanced MIDI notes."""
        enhanced_notes = []
        active_notes = {}  # Track active notes
        note_id_counter = 0

        # Sort timestamps
        sorted_timestamps = sorted(detected_notes.keys())

        for i, timestamp in enumerate(sorted_timestamps):
            current_notes = detected_notes[timestamp]
            current_note_positions = set()

            # Process current frame notes
            for note in current_notes:
                midi_number = piano_detector.get_midi_number_at_position(note.x_position)
                if midi_number is None:
                    continue

                note_key = (note.x_position, note.hand, midi_number)
                current_note_positions.add(note_key)

                # If this is a new note, start tracking it
                if note_key not in active_notes:
                    active_notes[note_key] = {
                        'start_time': timestamp,
                        'velocity': self._calculate_enhanced_velocity(note),
                        'midi_number': midi_number,
                        'hand': note.hand,
                        'note_name': self._midi_to_note_name(midi_number)
                    }

            # Check for notes that ended
            ended_notes = []
            for note_key, note_info in active_notes.items():
                if note_key not in current_note_positions:
                    duration = timestamp - note_info['start_time']
                    if duration > 0.05:  # Minimum note duration
                        enhanced_note = EnhancedMidiNote(
                            midi_number=note_info['midi_number'],
                            velocity=note_info['velocity'],
                            start_time=note_info['start_time'],
                            end_time=timestamp,
                            duration=duration,
                            hand=note_info['hand'],
                            channel=0 if note_info['hand'] == Hand.LEFT else 1,
                            note_name=note_info['note_name']
                        )
                        enhanced_notes.append(enhanced_note)
                    ended_notes.append(note_key)

            # Remove ended notes
            for note_key in ended_notes:
                del active_notes[note_key]

        # Handle remaining active notes
        if sorted_timestamps:
            final_timestamp = sorted_timestamps[-1]
            for note_key, note_info in active_notes.items():
                duration = final_timestamp - note_info['start_time']
                if duration > 0.05:
                    enhanced_note = EnhancedMidiNote(
                        midi_number=note_info['midi_number'],
                        velocity=note_info['velocity'],
                        start_time=note_info['start_time'],
                        end_time=final_timestamp,
                        duration=duration,
                        hand=note_info['hand'],
                        channel=0 if note_info['hand'] == Hand.LEFT else 1,
                        note_name=note_info['note_name']
                    )
                    enhanced_notes.append(enhanced_note)

        return enhanced_notes

    def _create_with_mido(self, notes: List[EnhancedMidiNote], output_path: str) -> bool:
        """Create MIDI file using mido with enhanced features."""
        try:
            mid = MidiFile(ticks_per_beat=self.ticks_per_beat)

            # Add tempo track
            tempo_track = MidiTrack()
            tempo_track.append(MetaMessage('set_tempo', tempo=self.tempo_microseconds, time=0))
            tempo_track.append(MetaMessage('track_name', name='Tempo Track', time=0))
            mid.tracks.append(tempo_track)

            # Separate by hand
            left_notes = [n for n in notes if n.hand == Hand.LEFT]
            right_notes = [n for n in notes if n.hand == Hand.RIGHT]

            # Create left hand track
            if left_notes:
                left_track = self._create_mido_track("Left Hand", left_notes, 0)
                mid.tracks.append(left_track)

            # Create right hand track
            if right_notes:
                right_track = self._create_mido_track("Right Hand", right_notes, 1)
                mid.tracks.append(right_track)

            # Add metadata
            mid.tracks[0].append(MetaMessage('text', text=f'Generated from Synthesia video', time=0))
            mid.tracks[0].append(MetaMessage('text', text=f'Tempo: {self.tempo_bpm} BPM', time=0))

            mid.save(output_path)
            return True

        except Exception as e:
            print(f"Error with mido: {e}")
            return False

    def _create_mido_track(self, track_name: str, notes: List[EnhancedMidiNote], channel: int) -> MidiTrack:
        """Create a mido track with enhanced features."""
        track = MidiTrack()

        # Add track metadata
        track.append(MetaMessage('track_name', name=track_name, time=0))
        track.append(MetaMessage('instrument_name', name='Piano', time=0))
        track.append(Message('program_change', channel=channel, program=0, time=0))

        # Convert notes to events
        events = []
        for note in notes:
            start_tick = self._time_to_ticks(note.start_time)
            end_tick = self._time_to_ticks(note.end_time)

            events.append((start_tick, 'note_on', note.midi_number, note.velocity, channel))
            events.append((end_tick, 'note_off', note.midi_number, 0, channel))

        # Sort by time
        events.sort(key=lambda x: x[0])

        # Convert to messages
        current_tick = 0
        for tick, msg_type, note_num, velocity, ch in events:
            delta_time = tick - current_tick
            current_tick = tick

            if msg_type == 'note_on':
                track.append(Message('note_on', channel=ch, note=note_num,
                                   velocity=velocity, time=delta_time))
            elif msg_type == 'note_off':
                track.append(Message('note_off', channel=ch, note=note_num,
                                   velocity=velocity, time=delta_time))

        return track

    def _create_with_pretty_midi(self, notes: List[EnhancedMidiNote], output_path: str) -> bool:
        """Create MIDI file using pretty_midi."""
        try:
            # Create PrettyMIDI object
            pm = pretty_midi.PrettyMIDI(initial_tempo=self.tempo_bpm)

            # Create instruments for each hand
            left_instrument = pretty_midi.Instrument(program=0, name='Left Hand')
            right_instrument = pretty_midi.Instrument(program=0, name='Right Hand')

            for note in notes:
                # Create pretty_midi Note
                pm_note = pretty_midi.Note(
                    velocity=note.velocity,
                    pitch=note.midi_number,
                    start=note.start_time,
                    end=note.end_time
                )

                if note.hand == Hand.LEFT:
                    left_instrument.notes.append(pm_note)
                else:
                    right_instrument.notes.append(pm_note)

            # Add instruments to MIDI
            if left_instrument.notes:
                pm.instruments.append(left_instrument)
            if right_instrument.notes:
                pm.instruments.append(right_instrument)

            # Write MIDI file
            pm.write(output_path)
            return True

        except Exception as e:
            print(f"Error with pretty_midi: {e}")
            return False

    def _create_with_music21(self, notes: List[EnhancedMidiNote], output_path: str) -> bool:
        """Create MIDI file using music21."""
        try:
            # Suppress music21 warnings about environment
            warnings.filterwarnings('ignore', category=UserWarning, module='music21')

            # Create score
            score = music21.stream.Score()

            # Set tempo
            metronome = music21.tempo.TempoIndication(number=self.tempo_bpm)
            score.append(metronome)

            # Create parts for each hand
            left_part = music21.stream.Part()
            left_part.append(music21.instrument.Piano())
            left_part.partName = 'Left Hand'

            right_part = music21.stream.Part()
            right_part.append(music21.instrument.Piano())
            right_part.partName = 'Right Hand'

            for note in notes:
                # Create music21 note
                m21_note = music21.note.Note(
                    pitch=note.midi_number,
                    quarterLength=note.duration * (self.tempo_bpm / 60)  # Convert to quarter note length
                )
                m21_note.volume.velocity = note.velocity

                # Set offset (start time)
                m21_note.offset = note.start_time * (self.tempo_bpm / 60)

                if note.hand == Hand.LEFT:
                    left_part.append(m21_note)
                else:
                    right_part.append(m21_note)

            # Add parts to score
            if left_part.notes:
                score.append(left_part)
            if right_part.notes:
                score.append(right_part)

            # Write MIDI file
            score.write('midi', fp=output_path)
            return True

        except Exception as e:
            print(f"Error with music21: {e}")
            return False

    def _create_with_midiutil(self, notes: List[EnhancedMidiNote], output_path: str) -> bool:
        """Create MIDI file using MIDIUtil."""
        try:
            # Create MIDI file with 2 tracks (left and right hand)
            midi_file = MIDIFile(2, deinterleave=False)

            # Set track names and tempo
            midi_file.addTrackName(0, 0, "Left Hand")
            midi_file.addTrackName(1, 0, "Right Hand")
            midi_file.addTempo(0, 0, self.tempo_bpm)
            midi_file.addTempo(1, 0, self.tempo_bpm)

            # Set program (instrument) to piano
            midi_file.addProgramChange(0, 0, 0, 0)  # Track 0, Channel 0, Time 0, Piano
            midi_file.addProgramChange(1, 1, 0, 0)  # Track 1, Channel 1, Time 0, Piano

            for note in notes:
                track = 0 if note.hand == Hand.LEFT else 1
                channel = 0 if note.hand == Hand.LEFT else 1

                midi_file.addNote(
                    track=track,
                    channel=channel,
                    pitch=note.midi_number,
                    time=note.start_time,
                    duration=note.duration,
                    volume=note.velocity
                )

            # Write MIDI file
            with open(output_path, 'wb') as output_file:
                midi_file.writeFile(output_file)

            return True

        except Exception as e:
            print(f"Error with MIDIUtil: {e}")
            return False

    def _calculate_enhanced_velocity(self, note: Note) -> int:
        """Calculate enhanced MIDI velocity with better dynamics."""
        # Base velocity on multiple factors
        intensity_factor = note.intensity
        size_factor = min((note.width * note.height) / 2000.0, 1.0)

        # Add some randomness for more natural feel
        randomness = np.random.normal(0, 0.1)

        # Combine factors with weights
        velocity = (intensity_factor * 0.6 + size_factor * 0.3 + randomness * 0.1) * 127

        # Ensure reasonable velocity range
        velocity = max(20, min(127, int(velocity)))
        return velocity

    def _time_to_ticks(self, time_seconds: float) -> int:
        """Convert time in seconds to MIDI ticks."""
        beats_per_second = self.tempo_bpm / 60.0
        return int(time_seconds * beats_per_second * self.ticks_per_beat)

    def _midi_to_note_name(self, midi_number: int) -> str:
        """Convert MIDI number to note name."""
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        octave = (midi_number // 12) - 1
        note_name = note_names[midi_number % 12]
        return f"{note_name}{octave}"

    def create_comparison_files(self, detected_notes: Dict[float, List[Note]],
                              piano_detector, fps: float, base_output_path: str) -> Dict[str, bool]:
        """Create MIDI files with all methods for comparison."""
        results = {}
        base_name = os.path.splitext(base_output_path)[0]

        available_methods = ["mido"]
        if PRETTY_MIDI_AVAILABLE:
            available_methods.append("pretty_midi")
        if MUSIC21_AVAILABLE:
            available_methods.append("music21")
        if MIDIUTIL_AVAILABLE:
            available_methods.append("midiutil")

        for method in available_methods:
            output_path = f"{base_name}_{method}.mid"
            success = self.create_enhanced_midi(detected_notes, piano_detector, fps, output_path, method)
            results[method] = success
            if success:
                print(f"Created {method} MIDI: {output_path}")
            else:
                print(f"Failed to create {method} MIDI")

        return results