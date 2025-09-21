# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MusicToMIDI is a Python project that converts Synthesia piano learning videos to MIDI files using computer vision and machine learning techniques. It detects falling notes, separates left and right hand parts, and generates accurate MIDI output with proper timing.

## Development Commands

### Environment Setup
```bash
# Activate virtual environment
source .venv/bin/activate

# Install dependencies (already done via uv)
uv add opencv-python numpy mido pillow scikit-image matplotlib
```

### Running the Converter
```bash
# Basic enhanced conversion (recommended)
python -m src.musictomidi.cli video.mp4 output.mid

# Convert specific time range with enhanced generation
python -m src.musictomidi.cli video.mp4 output.mid --start 30 --end 120

# Analyze video without conversion
python -m src.musictomidi.cli video.mp4 --analyze

# Custom processing parameters with enhanced quality
python -m src.musictomidi.cli video.mp4 output.mid --step 0.05 --tempo 140

# Run comprehensive testing and validation
python test_enhanced_converter.py
```

### Testing and Development
```bash
# Run video analysis for debugging
python debug_video.py

# Test with sample files
python -m src.musictomidi.cli call_of_silence.mp4 test_output.mid --start 30 --end 60
```

## Architecture

### Core Modules

1. **video_processor.py** - Handles video file reading, frame extraction, and piano region detection
2. **piano_detector.py** - Detects piano keys and maps them to MIDI note numbers using computer vision
3. **note_detector.py** - Identifies falling notes and determines hand separation based on color analysis
4. **midi_generator.py** - Converts detected notes to MIDI format with proper timing and velocity
5. **converter.py** - Main orchestrator that coordinates all components
6. **cli.py** - Command-line interface with argument parsing and user interaction

### Processing Pipeline

1. **Video Analysis**: Extract frames at specified intervals (default 0.1s)
2. **Piano Detection**: Locate piano keyboard region and map keys to MIDI notes
3. **Note Detection**: Identify falling notes using HSV color space analysis
4. **Hand Separation**: Separate notes by color (cyan = right hand, blue = left hand)
5. **MIDI Generation**: Create MIDI files with proper timing, velocity, and hand separation

### Key Features

- **Hand Separation**: Automatically detects left and right hand parts using color analysis
- **Flexible Piano Mapping**: Adapts to different piano layouts and key ranges
- **Timing Accuracy**: Preserves precise timing from video timestamps
- **Multiple Output Formats**: Combined MIDI or separate files for each hand
- **Customizable Parameters**: Adjustable color ranges, processing steps, and tempo

### Configuration

The converter supports customization through CLI arguments:
- Color ranges for note detection (HSV values)
- Processing time step (frame sampling rate)
- Tempo settings
- Time range selection
- Analysis vs conversion modes

### File Structure

```
src/musictomidi/
├── __init__.py
├── __main__.py          # Module entry point
├── cli.py              # Command-line interface
├── converter.py        # Main converter class
├── video_processor.py  # Video handling and frame extraction
├── piano_detector.py   # Piano key detection and mapping
├── note_detector.py    # Note detection and hand separation
└── midi_generator.py   # MIDI file generation
```

### Dependencies

- **opencv-python**: Video processing and computer vision
- **numpy**: Numerical operations and array handling
- **mido**: MIDI file creation and manipulation
- **pillow**: Image processing utilities
- **scikit-image**: Advanced image analysis
- **matplotlib**: Visualization and debugging support

### Known Limitations

- Piano key detection accuracy depends on video quality and lighting
- Color-based hand separation may need tuning for different Synthesia themes
- Processing speed scales with video resolution and frame rate
- MIDI note mapping assumes standard piano layout