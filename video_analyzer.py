"""
Video Analyzer Module
Main module for video understanding using YOLO11
Detects cars with colors and humans with accessories/clothing
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import time
from collections import defaultdict
from color_detector import ColorDetector


class VideoAnalyzer:
    """Analyze videos for cars and people with attributes"""

    # COCO classes that represent vehicles
    VEHICLE_CLASSES = ['car', 'truck', 'bus', 'motorcycle']

    # COCO classes that represent person accessories
    ACCESSORY_CLASSES = ['backpack', 'handbag', 'suitcase', 'umbrella', 'tie']

    # Clothing-related items that might be detected
    CLOTHING_CLASSES = ['tie']

    def __init__(self, model_path='yolo11n.pt', confidence=0.5):
        """
        Initialize the video analyzer

        Args:
            model_path (str): Path to YOLO model or model name
            confidence (float): Confidence threshold for detections
        """
        print("Loading YOLO11 model...")
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.color_detector = ColorDetector(n_clusters=3)

        # Statistics
        self.stats = {
            'total_frames': 0,
            'vehicles_detected': defaultdict(int),
            'people_detected': 0,
            'accessories_detected': defaultdict(int),
        }

        print(f"Model loaded successfully: {model_path}")
        print(f"Confidence threshold: {confidence}")

    def process_video(self, video_path, output_path=None, display=False, max_frames=None):
        """
        Process a video file and detect cars with colors and people with accessories

        Args:
            video_path (str): Path to input video
            output_path (str, optional): Path to save output video
            display (bool): Whether to display video during processing
            max_frames (int, optional): Maximum number of frames to process

        Returns:
            dict: Processing statistics
        """
        print(f"\nProcessing video: {video_path}")

        # Open video
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video properties: {width}x{height} @ {fps} FPS, {total_frames} frames")

        # Initialize video writer if output path is provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"Output will be saved to: {output_path}")

        # Process frames
        frame_count = 0
        start_time = time.time()

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                if max_frames and frame_count >= max_frames:
                    print(f"Reached maximum frames limit: {max_frames}")
                    break

                # Process frame
                annotated_frame = self._process_frame(frame, frame_count)

                # Write frame
                if writer:
                    writer.write(annotated_frame)

                # Display frame
                if display:
                    cv2.imshow('Video Analysis', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("User stopped processing")
                        break

                frame_count += 1

                # Print progress
                if frame_count % 30 == 0:
                    elapsed = time.time() - start_time
                    fps_actual = frame_count / elapsed
                    progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                    print(f"Processed {frame_count}/{total_frames} frames "
                          f"({progress:.1f}%) @ {fps_actual:.1f} FPS")

        finally:
            # Cleanup
            cap.release()
            if writer:
                writer.release()
            if display:
                cv2.destroyAllWindows()

        # Calculate statistics
        elapsed = time.time() - start_time
        self.stats['total_frames'] = frame_count
        self.stats['processing_time'] = elapsed
        self.stats['avg_fps'] = frame_count / elapsed if elapsed > 0 else 0

        print(f"\nProcessing complete!")
        print(f"Processed {frame_count} frames in {elapsed:.2f} seconds")
        print(f"Average FPS: {self.stats['avg_fps']:.2f}")

        return self.stats

    def _process_frame(self, frame, frame_number):
        """
        Process a single frame

        Args:
            frame (np.array): Frame to process
            frame_number (int): Frame number

        Returns:
            np.array: Annotated frame
        """
        # Run YOLO detection
        results = self.model(frame, conf=self.confidence, verbose=False)[0]

        # Get detections
        boxes = results.boxes
        names = results.names

        # Track detections in this frame
        vehicles_in_frame = []
        people_in_frame = []
        accessories_in_frame = []

        # Process each detection
        for box in boxes:
            # Get box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Get class and confidence
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = names[cls]

            # Process vehicles
            if class_name in self.VEHICLE_CLASSES:
                # Extract vehicle region for color detection
                vehicle_region = frame[y1:y2, x1:x2]
                color = self.color_detector.get_dominant_color(vehicle_region)

                vehicles_in_frame.append({
                    'type': class_name,
                    'color': color,
                    'bbox': (x1, y1, x2, y2),
                    'confidence': conf
                })

                # Update statistics
                vehicle_key = f"{color} {class_name}"
                self.stats['vehicles_detected'][vehicle_key] += 1

                # Draw bounding box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                label = f"{color} {class_name} {conf:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # Process people
            elif class_name == 'person':
                people_in_frame.append({
                    'bbox': (x1, y1, x2, y2),
                    'confidence': conf
                })

                self.stats['people_detected'] += 1

                # Draw bounding box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                label = f"Person {conf:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), (255, 0, 0), -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Process accessories
            elif class_name in self.ACCESSORY_CLASSES:
                accessories_in_frame.append({
                    'type': class_name,
                    'bbox': (x1, y1, x2, y2),
                    'confidence': conf
                })

                self.stats['accessories_detected'][class_name] += 1

                # Draw bounding box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

                label = f"{class_name} {conf:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 8), (x1 + label_size[0], y1), (0, 255, 255), -1)
                cv2.putText(frame, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Associate accessories with nearby people
        self._associate_accessories_with_people(frame, people_in_frame, accessories_in_frame)

        # Add frame statistics
        info_text = [
            f"Frame: {frame_number}",
            f"Vehicles: {len(vehicles_in_frame)}",
            f"People: {len(people_in_frame)}",
            f"Accessories: {len(accessories_in_frame)}"
        ]

        y_offset = 30
        for i, text in enumerate(info_text):
            cv2.putText(frame, text, (10, y_offset + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return frame

    def _associate_accessories_with_people(self, frame, people, accessories):
        """
        Draw connections between people and nearby accessories

        Args:
            frame (np.array): Frame to draw on
            people (list): List of detected people
            accessories (list): List of detected accessories
        """
        for accessory in accessories:
            ax1, ay1, ax2, ay2 = accessory['bbox']
            a_center = ((ax1 + ax2) // 2, (ay1 + ay2) // 2)

            # Find closest person
            min_distance = float('inf')
            closest_person = None

            for person in people:
                px1, py1, px2, py2 = person['bbox']
                p_center = ((px1 + px2) // 2, (py1 + py2) // 2)

                # Calculate distance
                distance = np.sqrt((a_center[0] - p_center[0])**2 +
                                 (a_center[1] - p_center[1])**2)

                # Check if accessory is within or near person's bbox
                if (ax1 >= px1 - 50 and ax2 <= px2 + 50 and
                    ay1 >= py1 - 50 and ay2 <= py2 + 50):
                    distance = distance * 0.1  # Heavily favor accessories within bbox

                if distance < min_distance:
                    min_distance = distance
                    closest_person = person

            # Draw connection if person is close enough
            if closest_person and min_distance < 300:
                px1, py1, px2, py2 = closest_person['bbox']
                p_center = ((px1 + px2) // 2, (py1 + py2) // 2)

                # Draw line
                cv2.line(frame, a_center, p_center, (255, 255, 0), 2)

                # Draw circle at connection points
                cv2.circle(frame, a_center, 5, (0, 255, 255), -1)

    def print_statistics(self):
        """Print processing statistics"""
        print("\n" + "="*60)
        print("VIDEO ANALYSIS STATISTICS")
        print("="*60)

        print(f"\nTotal frames processed: {self.stats['total_frames']}")
        print(f"Processing time: {self.stats.get('processing_time', 0):.2f} seconds")
        print(f"Average FPS: {self.stats.get('avg_fps', 0):.2f}")

        print(f"\nTotal people detected: {self.stats['people_detected']}")

        print("\nVehicles detected by type and color:")
        if self.stats['vehicles_detected']:
            for vehicle_type, count in sorted(self.stats['vehicles_detected'].items(),
                                            key=lambda x: x[1], reverse=True):
                print(f"  {vehicle_type}: {count}")
        else:
            print("  None")

        print("\nAccessories detected:")
        if self.stats['accessories_detected']:
            for accessory_type, count in sorted(self.stats['accessories_detected'].items(),
                                               key=lambda x: x[1], reverse=True):
                print(f"  {accessory_type}: {count}")
        else:
            print("  None")

        print("="*60 + "\n")


if __name__ == '__main__':
    # Test the analyzer
    analyzer = VideoAnalyzer(model_path='yolo11n.pt', confidence=0.4)

    # Process a video
    video_path = 'downloads/traffic_video.mp4'
    output_path = 'output/analyzed_video.mp4'

    Path('output').mkdir(exist_ok=True)

    stats = analyzer.process_video(
        video_path=video_path,
        output_path=output_path,
        display=False,
        max_frames=None  # Process entire video
    )

    analyzer.print_statistics()
