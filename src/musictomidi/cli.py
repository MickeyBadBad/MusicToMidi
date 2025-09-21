"""
Command-line interface for the Synthesia to MIDI converter.
"""

import argparse
import sys
import os
from pathlib import Path

from .converter import SynthesiaToMidiConverter


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Convert Synthesia piano videos to MIDI files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert entire video
  python -m musictomidi.cli video.mp4 output.mid

  # Convert specific time range
  python -m musictomidi.cli video.mp4 output.mid --start 30 --end 120

  # Analyze video without conversion
  python -m musictomidi.cli video.mp4 --analyze

  # Custom frame processing rate
  python -m musictomidi.cli video.mp4 output.mid --step 0.05
        """
    )

    parser.add_argument("video_path", help="Path to input Synthesia video file")
    parser.add_argument("output_path", nargs="?", help="Path for output MIDI file")

    parser.add_argument("--start", "-s", type=float, default=0,
                        help="Start time in seconds (default: 0)")
    parser.add_argument("--end", "-e", type=float, default=None,
                        help="End time in seconds (default: entire video)")

    parser.add_argument("--step", type=float, default=0.1,
                        help="Time step between processed frames in seconds (default: 0.1)")

    parser.add_argument("--no-separate-hands", action="store_true",
                        help="Don't create separate MIDI files for each hand")

    parser.add_argument("--tempo", "-t", type=int, default=120,
                        help="MIDI tempo in BPM (default: 120)")

    parser.add_argument("--analyze", "-a", action="store_true",
                        help="Analyze video without conversion")

    parser.add_argument("--cyan-lower", nargs=3, type=int, metavar=("H", "S", "V"),
                        default=[85, 100, 100],
                        help="Lower HSV range for cyan notes (default: 85 100 100)")

    parser.add_argument("--cyan-upper", nargs=3, type=int, metavar=("H", "S", "V"),
                        default=[100, 255, 255],
                        help="Upper HSV range for cyan notes (default: 100 255 255)")

    parser.add_argument("--blue-lower", nargs=3, type=int, metavar=("H", "S", "V"),
                        default=[100, 100, 50],
                        help="Lower HSV range for blue notes (default: 100 100 50)")

    parser.add_argument("--blue-upper", nargs=3, type=int, metavar=("H", "S", "V"),
                        default=[130, 255, 200],
                        help="Upper HSV range for blue notes (default: 130 255 200)")

    args = parser.parse_args()

    # Validate arguments
    if not args.analyze and not args.output_path:
        parser.error("output_path is required unless using --analyze")

    if not os.path.exists(args.video_path):
        print(f"Error: Video file not found: {args.video_path}")
        sys.exit(1)

    # Create converter
    converter = SynthesiaToMidiConverter(frame_step=args.step)

    # Set custom color ranges if provided
    converter.set_color_ranges(
        cyan_lower=tuple(args.cyan_lower),
        cyan_upper=tuple(args.cyan_upper),
        blue_lower=tuple(args.blue_lower),
        blue_upper=tuple(args.blue_upper)
    )

    # Set tempo
    converter.set_tempo(args.tempo)

    try:
        if args.analyze:
            print("Analyzing video...")
            analysis = converter.analyze_video(args.video_path, output_analysis=True)

            print("\n=== VIDEO ANALYSIS ===")
            print(f"Duration: {analysis['video_info'].get('duration', 0):.2f} seconds")
            print(f"FPS: {analysis['video_info'].get('fps', 0):.2f}")
            print(f"Frame count: {analysis['video_info'].get('frame_count', 0)}")

            print(f"\nDetected {len(analysis['piano_keys'])} piano keys")
            if analysis['piano_keys']:
                first_key = analysis['piano_keys'][0]
                last_key = analysis['piano_keys'][-1]
                print(f"Key range: {first_key['note_name']} to {last_key['note_name']}")

            print(f"\nSample frame analysis:")
            for sample in analysis['sample_notes']:
                print(f"  Time {sample['timestamp']:.2f}s: {sample['note_count']} notes detected")

            if 'error' in analysis:
                print(f"Analysis error: {analysis['error']}")

        else:
            print("Starting conversion...")
            success = converter.convert(
                video_path=args.video_path,
                output_path=args.output_path,
                start_time=args.start,
                end_time=args.end,
                separate_hands=not args.no_separate_hands
            )

            if success:
                print("Conversion completed successfully!")
                sys.exit(0)
            else:
                print("Conversion failed!")
                sys.exit(1)

    except KeyboardInterrupt:
        print("\nConversion interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()