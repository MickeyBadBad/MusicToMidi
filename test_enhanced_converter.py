#!/usr/bin/env python3
"""
Comprehensive testing script for the enhanced Synthesia to MIDI converter.
"""

import os
import sys
import time
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, 'src')

from musictomidi.converter import SynthesiaToMidiConverter
from musictomidi.enhanced_midi_generator import EnhancedMidiGenerator
from musictomidi.midi_validator import MidiValidator


def test_enhanced_conversion():
    """Test the enhanced MIDI conversion with comprehensive validation."""
    print("🎵 Enhanced Synthesia to MIDI Converter Test")
    print("=" * 60)

    # Test parameters
    video_file = "call_of_silence.mp4"
    test_output_dir = "test_outputs"
    start_time = 30
    end_time = 60  # Test with a 30-second segment

    # Create output directory
    os.makedirs(test_output_dir, exist_ok=True)

    # Check if video file exists
    if not os.path.exists(video_file):
        print(f"❌ Video file not found: {video_file}")
        return False

    print(f"📹 Testing with video: {video_file}")
    print(f"⏰ Time range: {start_time}s - {end_time}s")
    print(f"📁 Output directory: {test_output_dir}")
    print()

    # Initialize converter
    converter = SynthesiaToMidiConverter(frame_step=0.2)  # Faster processing for testing
    validator = MidiValidator()

    # Test 1: Enhanced conversion
    print("🔧 Test 1: Enhanced MIDI Generation")
    print("-" * 40)

    enhanced_output = os.path.join(test_output_dir, "enhanced_test.mid")
    start_time_test = time.time()

    success = converter.convert(
        video_path=video_file,
        output_path=enhanced_output,
        start_time=start_time,
        end_time=end_time,
        method="enhanced"
    )

    conversion_time = time.time() - start_time_test
    print(f"⏱️  Conversion time: {conversion_time:.2f} seconds")

    if success:
        print("✅ Enhanced conversion completed")
    else:
        print("❌ Enhanced conversion failed")
        return False

    # Test 2: Validate generated MIDI files
    print("\n🔍 Test 2: MIDI File Validation")
    print("-" * 40)

    # Find all generated MIDI files
    midi_files = []
    for file in os.listdir(test_output_dir):
        if file.endswith('.mid'):
            midi_files.append(os.path.join(test_output_dir, file))

    print(f"Found {len(midi_files)} MIDI files:")
    for midi_file in midi_files:
        print(f"  📄 {os.path.basename(midi_file)}")

    # Validate each MIDI file
    validation_results = {}
    for midi_file in midi_files:
        print(f"\n🎼 Validating: {os.path.basename(midi_file)}")
        analysis = validator.validate_midi_file(midi_file)
        validation_results[midi_file] = analysis

        # Print brief validation result
        status = "✅" if analysis.is_valid else "❌"
        print(f"{status} Valid: {analysis.is_valid}")
        print(f"   📏 Duration: {analysis.duration:.2f}s")
        print(f"   🎹 Notes: {analysis.note_count}")
        print(f"   🎵 Tracks: {analysis.track_count}")
        print(f"   🎼 Library: {analysis.library_used}")

        if analysis.errors:
            print(f"   ❌ Errors: {', '.join(analysis.errors)}")
        if analysis.warnings:
            print(f"   ⚠️  Warnings: {', '.join(analysis.warnings)}")

    # Test 3: Quality Assessment
    print("\n📊 Test 3: Quality Assessment")
    print("-" * 40)

    video_duration = end_time - start_time
    best_analysis = None
    best_score = 0

    for midi_file, analysis in validation_results.items():
        if analysis.is_valid:
            quality = validator.validate_conversion_quality(video_duration, analysis)
            print(f"\n🎯 Quality for {os.path.basename(midi_file)}:")
            print(f"   Overall Score: {quality['overall_score']:.2f}/1.0")
            print(f"   Duration Accuracy: {quality['duration_accuracy']:.2f}/1.0")
            print(f"   Note Density: {quality['note_density']:.2f}/1.0")

            if quality['recommendations']:
                print(f"   📝 Recommendations:")
                for rec in quality['recommendations']:
                    print(f"      • {rec}")

            if quality['overall_score'] > best_score:
                best_score = quality['overall_score']
                best_analysis = analysis

    # Test 4: Detailed Analysis of Best File
    if best_analysis:
        print(f"\n🏆 Test 4: Detailed Analysis of Best File")
        print("-" * 40)
        validator.print_analysis_report(best_analysis)

    # Test 5: Cross-Library Comparison
    print(f"\n🔄 Test 5: Cross-Library Comparison")
    print("-" * 40)

    comparison_data = []
    for midi_file, analysis in validation_results.items():
        if analysis.is_valid:
            comparison_data.append({
                'file': os.path.basename(midi_file),
                'library': analysis.library_used,
                'duration': analysis.duration,
                'notes': analysis.note_count,
                'tracks': analysis.track_count
            })

    if comparison_data:
        print("📋 Comparison Table:")
        print(f"{'File':<25} {'Library':<12} {'Duration':<10} {'Notes':<8} {'Tracks':<8}")
        print("-" * 70)
        for data in comparison_data:
            print(f"{data['file']:<25} {data['library']:<12} {data['duration']:<10.2f} {data['notes']:<8} {data['tracks']:<8}")

    # Test 6: File Size Analysis
    print(f"\n💾 Test 6: File Size Analysis")
    print("-" * 40)

    for midi_file in midi_files:
        if os.path.exists(midi_file):
            size_bytes = os.path.getsize(midi_file)
            size_kb = size_bytes / 1024
            print(f"📁 {os.path.basename(midi_file)}: {size_kb:.2f} KB ({size_bytes} bytes)")

    # Summary
    print(f"\n📋 Test Summary")
    print("=" * 60)

    valid_files = sum(1 for analysis in validation_results.values() if analysis.is_valid)
    total_files = len(validation_results)

    print(f"✅ Valid MIDI files: {valid_files}/{total_files}")
    print(f"⏱️  Total conversion time: {conversion_time:.2f} seconds")
    print(f"🏆 Best overall score: {best_score:.2f}/1.0")

    if best_analysis:
        print(f"🎯 Best file: {os.path.basename(best_analysis.file_path)}")
        print(f"📊 Best method: {best_analysis.library_used}")

    # Recommendations
    print(f"\n💡 Recommendations:")
    if valid_files == 0:
        print("❌ No valid MIDI files generated. Check video processing parameters.")
        return False
    elif valid_files < total_files:
        print("⚠️  Some MIDI generation methods failed. Check error messages above.")
    else:
        print("✅ All MIDI generation methods successful!")

    if best_score < 0.5:
        print("⚠️  Low quality scores. Consider adjusting detection parameters.")
    elif best_score < 0.8:
        print("✨ Good quality. Minor adjustments may improve results.")
    else:
        print("🌟 Excellent quality! The converter is working well.")

    return True


def test_individual_libraries():
    """Test individual library implementations."""
    print("\n🧪 Individual Library Testing")
    print("=" * 60)

    # Test data (mock detected notes)
    test_notes = {
        1.0: [],  # Empty frame
        2.0: [],  # We'll create mock notes
    }

    generator = EnhancedMidiGenerator()
    validator = MidiValidator()

    # Test each library individually
    libraries = ["mido", "pretty_midi", "music21", "midiutil"]

    for library in libraries:
        print(f"\n🔧 Testing {library} library...")
        output_file = f"test_outputs/library_test_{library}.mid"

        try:
            # This would need actual detected notes and piano detector
            # For now, just test the validation
            if os.path.exists(output_file):
                analysis = validator.validate_midi_file(output_file, library)
                print(f"✅ {library}: {analysis.is_valid}")
            else:
                print(f"⏭️  {library}: No test file found")
        except Exception as e:
            print(f"❌ {library}: Error - {e}")


if __name__ == "__main__":
    print("🚀 Starting Enhanced MIDI Converter Tests...")

    try:
        # Main conversion test
        success = test_enhanced_conversion()

        # Individual library tests
        test_individual_libraries()

        print("\n🎉 Testing completed!")

        if success:
            print("✅ Overall test result: PASSED")
            sys.exit(0)
        else:
            print("❌ Overall test result: FAILED")
            sys.exit(1)

    except KeyboardInterrupt:
        print("\n⏹️  Testing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Unexpected error during testing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)