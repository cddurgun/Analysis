#!/usr/bin/env python3
"""
YOLO11 Video Understanding Engine
Detects cars with colors and humans with accessories/clothing

Usage:
    python main.py
"""

import argparse
import sys
from pathlib import Path
from video_downloader import VideoDownloader
from video_analyzer import VideoAnalyzer


def main():
    """Main entry point for the application"""

    parser = argparse.ArgumentParser(
        description='YOLO11 Video Understanding Engine - Detect cars with colors and people with accessories'
    )
    parser.add_argument(
        '--url',
        type=str,
        default='https://www.youtube.com/watch?v=57w2gYXjRic',
        help='YouTube video URL (default: traffic video)'
    )
    parser.add_argument(
        '--video',
        type=str,
        help='Path to local video file (skips download)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='yolo11n.pt',
        help='YOLO model to use (default: yolo11n.pt). Options: yolo11n.pt, yolo11s.pt, yolo11m.pt, yolo11l.pt, yolo11x.pt'
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.4,
        help='Confidence threshold for detections (default: 0.4)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='output/analyzed_video.mp4',
        help='Output video path (default: output/analyzed_video.mp4)'
    )
    parser.add_argument(
        '--max-frames',
        type=int,
        help='Maximum number of frames to process (default: all)'
    )
    parser.add_argument(
        '--display',
        action='store_true',
        help='Display video during processing'
    )
    parser.add_argument(
        '--skip-download',
        action='store_true',
        help='Skip downloading if video already exists'
    )

    args = parser.parse_args()

    print("="*70)
    print("YOLO11 VIDEO UNDERSTANDING ENGINE")
    print("Detecting cars with colors and people with accessories")
    print("="*70 + "\n")

    # Determine video path
    video_path = args.video

    if not video_path:
        # Download video from YouTube
        video_filename = 'traffic_video.mp4'
        expected_path = Path('downloads') / video_filename

        if args.skip_download and expected_path.exists():
            print(f"Using existing video: {expected_path}")
            video_path = str(expected_path)
        else:
            try:
                print("Step 1: Downloading video from YouTube...")
                downloader = VideoDownloader(output_dir='downloads')

                # Get video info
                info = downloader.get_video_info(args.url)
                print(f"\nVideo Information:")
                print(f"  Title: {info['title']}")
                print(f"  Duration: {info['duration']} seconds")
                print(f"  Uploader: {info['uploader']}")
                print()

                # Download video
                video_path = downloader.download(args.url, video_filename)
                print(f"✓ Video downloaded successfully\n")

            except Exception as e:
                print(f"Error downloading video: {e}")
                sys.exit(1)

    # Verify video exists
    if not Path(video_path).exists():
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)

    # Create output directory
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Initialize video analyzer
        print("Step 2: Initializing YOLO11 model...")
        analyzer = VideoAnalyzer(
            model_path=args.model,
            confidence=args.confidence
        )
        print("✓ Model initialized successfully\n")

        # Process video
        print("Step 3: Processing video...")
        stats = analyzer.process_video(
            video_path=video_path,
            output_path=args.output,
            display=args.display,
            max_frames=args.max_frames
        )
        print("✓ Video processed successfully\n")

        # Print statistics
        analyzer.print_statistics()

        # Print output information
        print(f"Output saved to: {args.output}")
        print(f"Total detections:")
        print(f"  - People: {stats['people_detected']}")
        print(f"  - Vehicles: {sum(stats['vehicles_detected'].values())}")
        print(f"  - Accessories: {sum(stats['accessories_detected'].values())}")

        print("\n" + "="*70)
        print("PROCESSING COMPLETE!")
        print("="*70)

    except KeyboardInterrupt:
        print("\n\nProcessing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nError during processing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
