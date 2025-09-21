"""
MIDI file generation module.
"""

import mido
from mido import MidiFile, MidiTrack, Message
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from .note_detector import Note, Hand
import os


@dataclass
class MidiNote:
    """Represents a MIDI note with timing information."""
    midi_number: int
    velocity: int
    start_time: float
    end_time: float
    hand: Hand
    channel: int = 0


@dataclass
class MidiTrackInfo:
    """Information about a MIDI track."""
    name: str
    channel: int
    notes: List[MidiNote] = field(default_factory=list)


class MidiGenerator:
    """Generates MIDI files from detected notes."""

    def __init__(self, ticks_per_beat: int = 480):
        self.ticks_per_beat = ticks_per_beat
        self.tempo = 500000  # Default tempo (120 BPM)

    def create_midi_from_notes(self, detected_notes: Dict[float, List[Note]],
                               piano_detector, fps: float,
                               output_path: str) -> bool:
        """
        Create MIDI file from detected notes.

        Args:
            detected_notes: Dictionary mapping timestamps to detected notes
            piano_detector: Piano detector instance for MIDI mapping
            fps: Video frames per second
            output_path: Output MIDI file path

        Returns:
            True if successful, False otherwise
        """
        try:
            # Convert detected notes to MIDI notes
            midi_notes = self._process_detected_notes(detected_notes, piano_detector, fps)

            # Separate by hand
            left_hand_notes = [n for n in midi_notes if n.hand == Hand.LEFT]
            right_hand_notes = [n for n in midi_notes if n.hand == Hand.RIGHT]

            # Create MIDI file
            mid = MidiFile(ticks_per_beat=self.ticks_per_beat)

            # Create tracks
            if left_hand_notes:
                left_track = self._create_track("Left Hand", left_hand_notes, channel=0)
                mid.tracks.append(left_track)

            if right_hand_notes:
                right_track = self._create_track("Right Hand", right_hand_notes, channel=1)
                mid.tracks.append(right_track)

            # Save MIDI file
            mid.save(output_path)
            return True

        except Exception as e:
            print(f"Error creating MIDI file: {e}")
            return False

    def _process_detected_notes(self, detected_notes: Dict[float, List[Note]],
                                piano_detector, fps: float) -> List[MidiNote]:
        """Process detected notes and create MIDI notes with proper timing."""
        midi_notes = []
        active_notes = {}  # Track active notes {(x_pos, hand): start_time}
        note_id_counter = 0

        # Sort timestamps
        sorted_timestamps = sorted(detected_notes.keys())

        for i, timestamp in enumerate(sorted_timestamps):
            current_notes = detected_notes[timestamp]
            current_note_positions = set()

            # Process current frame notes
            for note in current_notes:
                # Get MIDI number from piano detector
                midi_number = piano_detector.get_midi_number_at_position(note.x_position)
                if midi_number is None:
                    continue

                note_key = (note.x_position, note.hand, midi_number)
                current_note_positions.add(note_key)

                # If this is a new note, start tracking it
                if note_key not in active_notes:
                    active_notes[note_key] = {
                        'start_time': timestamp,
                        'velocity': self._calculate_velocity(note),
                        'midi_number': midi_number,
                        'hand': note.hand
                    }

            # Check for notes that ended (not present in current frame)
            ended_notes = []
            for note_key, note_info in active_notes.items():
                if note_key not in current_note_positions:
                    # Note ended
                    midi_note = MidiNote(
                        midi_number=note_info['midi_number'],
                        velocity=note_info['velocity'],
                        start_time=note_info['start_time'],
                        end_time=timestamp,
                        hand=note_info['hand'],
                        channel=0 if note_info['hand'] == Hand.LEFT else 1
                    )
                    midi_notes.append(midi_note)
                    ended_notes.append(note_key)

            # Remove ended notes from active tracking
            for note_key in ended_notes:
                del active_notes[note_key]

        # Handle any remaining active notes (end them at the last timestamp)
        if sorted_timestamps:
            final_timestamp = sorted_timestamps[-1]
            for note_key, note_info in active_notes.items():
                midi_note = MidiNote(
                    midi_number=note_info['midi_number'],
                    velocity=note_info['velocity'],
                    start_time=note_info['start_time'],
                    end_time=final_timestamp,
                    hand=note_info['hand'],
                    channel=0 if note_info['hand'] == Hand.LEFT else 1
                )
                midi_notes.append(midi_note)

        return midi_notes

    def _create_track(self, track_name: str, notes: List[MidiNote], channel: int = 0) -> MidiTrack:
        """Create a MIDI track from a list of MIDI notes."""
        track = MidiTrack()

        # Add track name
        track.append(Message('track_name', name=track_name, time=0))

        # Convert notes to MIDI events
        events = []

        for note in notes:
            # Note on event
            start_tick = self._time_to_ticks(note.start_time)
            events.append((start_tick, 'note_on', note.midi_number, note.velocity, channel))

            # Note off event
            end_tick = self._time_to_ticks(note.end_time)
            events.append((end_tick, 'note_off', note.midi_number, 0, channel))

        # Sort events by time
        events.sort(key=lambda x: x[0])

        # Convert to MIDI messages with delta times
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

    def _time_to_ticks(self, time_seconds: float) -> int:
        """Convert time in seconds to MIDI ticks."""
        # Assuming 120 BPM (default tempo)
        beats_per_second = 2.0  # 120 BPM / 60 seconds
        return int(time_seconds * beats_per_second * self.ticks_per_beat)

    def _calculate_velocity(self, note: Note) -> int:
        """Calculate MIDI velocity from note properties."""
        # Base velocity on note intensity and size
        size_factor = min((note.width * note.height) / 1000.0, 1.0)
        intensity_factor = note.intensity

        # Combine factors
        velocity = int((intensity_factor * 0.7 + size_factor * 0.3) * 127)
        return max(1, min(127, velocity))  # Clamp to valid MIDI range

    def set_tempo(self, bpm: int):
        """Set the tempo for MIDI generation."""
        self.tempo = int(60000000 / bpm)  # Convert BPM to microseconds per beat

    def add_tempo_track(self, mid: MidiFile):
        """Add a tempo track to the MIDI file."""
        tempo_track = MidiTrack()
        tempo_track.append(Message('set_tempo', tempo=self.tempo, time=0))
        mid.tracks.insert(0, tempo_track)

    def export_separate_hands(self, detected_notes: Dict[float, List[Note]],
                              piano_detector, fps: float,
                              left_hand_path: str, right_hand_path: str) -> Tuple[bool, bool]:
        """
        Export separate MIDI files for each hand.

        Args:
            detected_notes: Dictionary mapping timestamps to detected notes
            piano_detector: Piano detector instance
            fps: Video frames per second
            left_hand_path: Output path for left hand MIDI
            right_hand_path: Output path for right hand MIDI

        Returns:
            Tuple of (left_success, right_success)
        """
        try:
            # Process all notes
            midi_notes = self._process_detected_notes(detected_notes, piano_detector, fps)

            # Separate by hand
            left_hand_notes = [n for n in midi_notes if n.hand == Hand.LEFT]
            right_hand_notes = [n for n in midi_notes if n.hand == Hand.RIGHT]

            left_success = False
            right_success = False

            # Create left hand MIDI
            if left_hand_notes:
                left_mid = MidiFile(ticks_per_beat=self.ticks_per_beat)
                self.add_tempo_track(left_mid)
                left_track = self._create_track("Left Hand", left_hand_notes, channel=0)
                left_mid.tracks.append(left_track)
                left_mid.save(left_hand_path)
                left_success = True

            # Create right hand MIDI
            if right_hand_notes:
                right_mid = MidiFile(ticks_per_beat=self.ticks_per_beat)
                self.add_tempo_track(right_mid)
                right_track = self._create_track("Right Hand", right_hand_notes, channel=0)
                right_mid.tracks.append(right_track)
                right_mid.save(right_hand_path)
                right_success = True

            return left_success, right_success

        except Exception as e:
            print(f"Error creating separate hand MIDI files: {e}")
            return False, False