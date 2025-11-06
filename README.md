# YOLO11 Video Understanding Engine

A powerful video analysis tool that detects cars with their colors and humans with their accessories (bags, jackets, etc.) using YOLO11.

## Features

- **Car Detection with Color Recognition**: Detects vehicles (cars, trucks, buses, motorcycles) and identifies their colors (Red, Blue, Green, Yellow, White, Black, Gray, Silver, Orange, Brown, Beige)
- **Person Detection with Accessories**: Detects people and their accessories (backpacks, handbags, suitcases, umbrellas, ties)
- **YouTube Video Support**: Download and process videos directly from YouTube
- **Real-time Processing**: Process videos with real-time visualization
- **Detailed Statistics**: Get comprehensive statistics about detections

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

The first time you run the application, YOLO11 will automatically download the required model weights.

## Usage

### Basic Usage

Process the default traffic video from YouTube:
```bash
python main.py
```

### Custom YouTube Video

```bash
python main.py --url "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
```

### Process Local Video

```bash
python main.py --video /path/to/your/video.mp4
```

### Advanced Options

```bash
python main.py \
    --url "https://www.youtube.com/watch?v=57w2gYXjRic" \
    --model yolo11m.pt \
    --confidence 0.5 \
    --output output/my_analysis.mp4 \
    --display
```

### Command Line Arguments

- `--url`: YouTube video URL (default: traffic video)
- `--video`: Path to local video file (skips download)
- `--model`: YOLO model to use (options: yolo11n.pt, yolo11s.pt, yolo11m.pt, yolo11l.pt, yolo11x.pt)
  - `yolo11n.pt`: Nano - Fastest, lowest accuracy
  - `yolo11s.pt`: Small - Good balance
  - `yolo11m.pt`: Medium - Better accuracy
  - `yolo11l.pt`: Large - High accuracy
  - `yolo11x.pt`: Extra Large - Best accuracy, slowest
- `--confidence`: Confidence threshold (0.0-1.0, default: 0.4)
- `--output`: Output video path (default: output/analyzed_video.mp4)
- `--max-frames`: Maximum frames to process (default: all)
- `--display`: Display video during processing
- `--skip-download`: Skip downloading if video exists

## How It Works

### 1. Video Download
The application uses `yt-dlp` to download videos from YouTube in the best available quality.

### 2. Object Detection
YOLO11 detects objects in each frame:
- **Vehicles**: cars, trucks, buses, motorcycles
- **People**: human figures
- **Accessories**: backpacks, handbags, suitcases, umbrellas, ties

### 3. Color Detection
For each detected vehicle:
- Extract the bounding box region
- Apply K-means clustering to find dominant colors
- Map RGB values to named colors
- Filter out shadows and highlights for accurate results

### 4. Accessory Association
The system associates detected accessories with nearby people by:
- Calculating distances between accessories and people
- Prioritizing accessories within person bounding boxes
- Drawing visual connections between people and their belongings

### 5. Output Generation
- Annotated video with bounding boxes and labels
- Color-coded detections:
  - Green boxes: Vehicles with color labels
  - Blue boxes: People
  - Yellow boxes: Accessories
- Frame statistics overlay
- Comprehensive statistics report

## Project Structure

```
Analysis/
├── main.py                 # Main application entry point
├── video_downloader.py     # YouTube video downloader
├── video_analyzer.py       # Core video analysis engine
├── color_detector.py       # Color detection and recognition
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── downloads/             # Downloaded videos
└── output/                # Processed output videos
```

## Output Statistics

After processing, the application provides:
- Total frames processed
- Processing time and FPS
- Number of people detected
- Vehicles by type and color
- Accessories detected

Example output:
```
VIDEO ANALYSIS STATISTICS
============================================================

Total frames processed: 1500
Processing time: 125.50 seconds
Average FPS: 11.95

Total people detected: 342

Vehicles detected by type and color:
  White car: 45
  Black car: 32
  Silver car: 28
  Red car: 15
  ...

Accessories detected:
  backpack: 23
  handbag: 18
  suitcase: 5
  umbrella: 3
```

## Performance Tips

1. **Model Selection**: Use smaller models (yolo11n.pt) for faster processing
2. **Confidence Threshold**: Increase confidence (e.g., 0.5-0.6) to reduce false positives
3. **Frame Limit**: Use `--max-frames` for testing on a subset of frames
4. **Hardware**: YOLO11 automatically uses GPU if CUDA is available

## Requirements

- Python 3.8+
- OpenCV
- PyTorch
- Ultralytics YOLO
- yt-dlp
- scikit-learn
- numpy

## License

MIT License

## Credits

- YOLO11 by Ultralytics
- Color detection using K-means clustering
- Video processing with OpenCV
