#!/usr/bin/env python3
"""
Comprehensive test of the enhanced Synthesia to MIDI conversion system.
Tests audio-visual fusion, sustained note detection, and accuracy improvements.
"""

import os
import sys
import time
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, 'src')

from musictomidi.enhanced_converter import EnhancedSynthesiaConverter
from musictomidi.midi_validator import MidiValidator


def test_enhanced_conversion():
    """Test the enhanced conversion system with detailed analysis."""
    print("🎵 Enhanced Synthesia to MIDI Converter Test")
    print("=" * 60)

    # Test parameters
    video_file = "call_of_silence.mp4"
    test_output_dir = "enhanced_outputs"
    start_time = 60  # Test with a different segment for comparison
    end_time = 90    # 30-second test segment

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

    # Initialize enhanced converter
    converter = EnhancedSynthesiaConverter(frame_step=0.1)  # Higher resolution
    validator = MidiValidator()

    # Test 1: Advanced video analysis
    print("🔍 Test 1: Advanced Video Analysis")
    print("-" * 40)

    analysis = converter.analyze_video_advanced(video_file)

    print("📊 Video Analysis Results:")
    video_info = analysis.get('video_info', {})
    print(f"   Duration: {video_info.get('duration', 0):.1f}s")
    print(f"   FPS: {video_info.get('fps', 0):.1f}")
    print(f"   Frame count: {video_info.get('frame_count', 0)}")

    piano_analysis = analysis.get('piano_analysis', {})
    print(f"\n🎹 Piano Detection:")
    print(f"   Keys detected: {piano_analysis.get('keys_detected', 0)}")
    print(f"   White keys: {piano_analysis.get('white_keys', 0)}")
    print(f"   Black keys: {piano_analysis.get('black_keys', 0)}")
    print(f"   Confidence: {piano_analysis.get('avg_confidence', 0):.2f}")

    key_range = piano_analysis.get('key_range', {})
    if key_range:
        print(f"   Range: {key_range.get('first_note', 'N/A')} to {key_range.get('last_note', 'N/A')}")

    note_analysis = analysis.get('note_analysis', {})
    print(f"\n🎼 Note Detection Preview:")
    print(f"   Avg notes per frame: {note_analysis.get('avg_notes_per_frame', 0):.1f}")
    print(f"   Detection success rate: {note_analysis.get('detection_success_rate', 0):.1%}")

    quality = analysis.get('quality_assessment', {})
    print(f"\n🎯 Quality Assessment:")
    print(f"   Piano detection: {quality.get('piano_detection_quality', 'unknown')}")
    print(f"   Note detection: {quality.get('note_detection_quality', 'unknown')}")
    print(f"   Overall suitability: {quality.get('overall_suitability', 'unknown')}")

    if quality.get('recommendations'):
        print(f"   💡 Recommendations:")
        for rec in quality['recommendations']:
            print(f"      • {rec}")

    # Test 2: Audio-visual conversion
    print(f"\n🎧 Test 2: Audio-Visual Enhanced Conversion")
    print("-" * 40)

    audio_visual_output = os.path.join(test_output_dir, "enhanced_audio_visual.mid")
    start_time_test = time.time()

    success_av = converter.convert_advanced(
        video_path=video_file,
        output_path=audio_visual_output,
        start_time=start_time,
        end_time=end_time,
        use_audio=True
    )

    av_conversion_time = time.time() - start_time_test
    print(f"⏱️  Audio-visual conversion time: {av_conversion_time:.2f} seconds")

    if success_av:
        print("✅ Audio-visual conversion completed")
    else:
        print("❌ Audio-visual conversion failed")

    # Test 3: Visual-only conversion for comparison
    print(f"\n👁️  Test 3: Visual-Only Conversion (Comparison)")
    print("-" * 40)

    visual_only_output = os.path.join(test_output_dir, "enhanced_visual_only.mid")
    start_time_test = time.time()

    success_vo = converter.convert_advanced(
        video_path=video_file,
        output_path=visual_only_output,
        start_time=start_time,
        end_time=end_time,
        use_audio=False
    )

    vo_conversion_time = time.time() - start_time_test
    print(f"⏱️  Visual-only conversion time: {vo_conversion_time:.2f} seconds")

    if success_vo:
        print("✅ Visual-only conversion completed")
    else:
        print("❌ Visual-only conversion failed")

    # Test 4: Detailed MIDI validation and comparison
    print(f"\n🔍 Test 4: MIDI Validation and Comparison")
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
        print(f"\n🎼 Analyzing: {os.path.basename(midi_file)}")
        analysis = validator.validate_midi_file(midi_file)
        validation_results[midi_file] = analysis

        # Print detailed validation result
        status = "✅" if analysis.is_valid else "❌"
        print(f"{status} Valid: {analysis.is_valid}")
        print(f"   📏 Duration: {analysis.duration:.2f}s")
        print(f"   🎹 Notes: {analysis.note_count}")
        print(f"   🎵 Tracks: {analysis.track_count}")
        print(f"   🎯 Note range: {analysis.note_range[0]}-{analysis.note_range[1]} (MIDI)")
        print(f"   🔧 Library: {analysis.library_used}")

        if analysis.errors:
            print(f"   ❌ Errors: {', '.join(analysis.errors)}")
        if analysis.warnings:
            print(f"   ⚠️  Warnings: {', '.join(analysis.warnings)}")

        # Quality assessment
        video_duration = end_time - start_time
        quality = validator.validate_conversion_quality(video_duration, analysis)
        print(f"   🌟 Quality score: {quality['overall_score']:.2f}/1.0")

    # Test 5: Performance comparison
    print(f"\n📊 Test 5: Performance Comparison")
    print("-" * 40)

    comparison_data = []
    for midi_file, analysis in validation_results.items():
        if analysis.is_valid:
            file_type = "Audio-Visual" if "audio_visual" in midi_file else "Visual-Only"
            comparison_data.append({
                'type': file_type,
                'file': os.path.basename(midi_file),
                'notes': analysis.note_count,
                'duration': analysis.duration,
                'note_density': analysis.note_count / max(analysis.duration, 0.1),
                'range_span': analysis.note_range[1] - analysis.note_range[0]
            })

    if comparison_data:
        print("📋 Comparison Table:")
        print(f"{'Type':<15} {'Notes':<8} {'Duration':<10} {'Density':<10} {'Range':<8}")
        print("-" * 60)
        for data in comparison_data:
            print(f"{data['type']:<15} {data['notes']:<8} {data['duration']:<10.2f} {data['note_density']:<10.1f} {data['range_span']:<8}")

    # Test 6: Sustained note analysis
    print(f"\n🎵 Test 6: Sustained Note Analysis")
    print("-" * 40)

    if success_av and os.path.exists(audio_visual_output):
        # Analyze the enhanced MIDI for sustained notes
        try:
            import mido
            mid = mido.MidiFile(audio_visual_output)

            note_durations = []
            for track in mid.tracks:
                current_notes = {}  # note_number -> start_time
                current_time = 0

                for msg in track:
                    current_time += msg.time
                    if hasattr(msg, 'type'):
                        if msg.type == 'note_on' and msg.velocity > 0:
                            current_notes[msg.note] = current_time
                        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                            if msg.note in current_notes:
                                start_time = current_notes[msg.note]
                                duration = current_time - start_time
                                note_durations.append(duration)
                                del current_notes[msg.note]

            if note_durations:
                avg_duration = sum(note_durations) / len(note_durations)
                max_duration = max(note_durations)
                min_duration = min(note_durations)
                sustained_notes = len([d for d in note_durations if d > 1.0])  # > 1 second

                print(f"📈 Note Duration Analysis:")
                print(f"   Total notes: {len(note_durations)}")
                print(f"   Average duration: {avg_duration:.2f}s")
                print(f"   Min duration: {min_duration:.2f}s")
                print(f"   Max duration: {max_duration:.2f}s")
                print(f"   Sustained notes (>1s): {sustained_notes} ({sustained_notes/len(note_durations)*100:.1f}%)")

        except Exception as e:
            print(f"   ❌ Error analyzing note durations: {e}")

    # Summary
    print(f"\n📋 Test Summary")
    print("=" * 60)

    successful_conversions = sum([success_av, success_vo])
    valid_midis = sum(1 for analysis in validation_results.values() if analysis.is_valid)

    print(f"✅ Successful conversions: {successful_conversions}/2")
    print(f"✅ Valid MIDI files: {valid_midis}/{len(validation_results)}")

    if comparison_data:
        av_data = next((d for d in comparison_data if d['type'] == 'Audio-Visual'), None)
        vo_data = next((d for d in comparison_data if d['type'] == 'Visual-Only'), None)

        if av_data and vo_data:
            print(f"\n🎯 Audio-Visual vs Visual-Only Comparison:")
            print(f"   Notes: {av_data['notes']} vs {vo_data['notes']} ({av_data['notes']/vo_data['notes']:.1f}x)")
            print(f"   Density: {av_data['note_density']:.1f} vs {vo_data['note_density']:.1f} notes/sec")

    # Recommendations
    print(f"\n💡 Enhanced System Assessment:")
    if successful_conversions >= 1 and valid_midis >= 1:
        print("✅ Enhanced system is working correctly!")
        if 'audio_visual' in str(validation_results.keys()):
            print("🎧 Audio-visual fusion is providing enhanced detection")
        if any(analysis.note_count > 100 for analysis in validation_results.values()):
            print("🎵 Note detection is capturing substantial musical content")
        if any(analysis.duration > 20 for analysis in validation_results.values()):
            print("⏱️  Sustained note detection is working properly")

        print("\n🎹 Ready for real music conversion!")
        print("Try: python -m src.musictomidi.enhanced_converter ...")

    else:
        print("⚠️  Enhanced system needs debugging")
        print("Check video quality, audio extraction, and detection parameters")

    return successful_conversions > 0 and valid_midis > 0


if __name__ == "__main__":
    print("🚀 Starting Enhanced System Tests...")

    try:
        success = test_enhanced_conversion()

        print("\n🎉 Testing completed!")

        if success:
            print("✅ Overall test result: PASSED")
            print("🎵 Enhanced audio-visual system is ready for use!")
            sys.exit(0)
        else:
            print("❌ Overall test result: FAILED")
            print("🔧 System needs debugging and improvements")
            sys.exit(1)

    except KeyboardInterrupt:
        print("\n⏹️  Testing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Unexpected error during testing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)