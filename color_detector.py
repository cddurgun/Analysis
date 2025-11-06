"""
Color Detection Module
Detects the dominant color of vehicles in images
"""

import cv2
import numpy as np
from sklearn.cluster import KMeans
from collections import Counter


class ColorDetector:
    """Detect colors in image regions"""

    # Define common car colors with RGB ranges
    COLOR_RANGES = {
        'Red': ([0, 0, 100], [80, 80, 255]),
        'Blue': ([100, 0, 0], [255, 80, 80]),
        'Green': ([0, 100, 0], [80, 255, 80]),
        'Yellow': ([0, 200, 200], [80, 255, 255]),
        'White': ([200, 200, 200], [255, 255, 255]),
        'Black': ([0, 0, 0], [80, 80, 80]),
        'Gray': ([81, 81, 81], [199, 199, 199]),
        'Silver': ([150, 150, 150], [210, 210, 210]),
        'Orange': ([0, 100, 200], [80, 180, 255]),
        'Brown': ([0, 50, 100], [80, 120, 180]),
        'Beige': ([150, 180, 200], [220, 230, 240]),
    }

    def __init__(self, n_clusters=3):
        """
        Initialize the color detector

        Args:
            n_clusters (int): Number of color clusters for K-means
        """
        self.n_clusters = n_clusters

    def get_dominant_color(self, image_region):
        """
        Get the dominant color in an image region using K-means clustering

        Args:
            image_region (np.array): Image region (BGR format)

        Returns:
            str: Detected color name
        """
        if image_region is None or image_region.size == 0:
            return 'Unknown'

        # Resize for faster processing
        height, width = image_region.shape[:2]
        if height * width > 10000:
            scale = np.sqrt(10000 / (height * width))
            new_width = int(width * scale)
            new_height = int(height * scale)
            image_region = cv2.resize(image_region, (new_width, new_height))

        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image_region, cv2.COLOR_BGR2RGB)

        # Reshape image to be a list of pixels
        pixels = image_rgb.reshape(-1, 3)

        # Remove very dark and very bright pixels (shadows and highlights)
        mask = np.logical_and(
            np.all(pixels > 20, axis=1),
            np.all(pixels < 235, axis=1)
        )
        filtered_pixels = pixels[mask]

        if len(filtered_pixels) < 10:
            filtered_pixels = pixels

        # Apply K-means clustering
        try:
            kmeans = KMeans(n_clusters=min(self.n_clusters, len(filtered_pixels)),
                          random_state=42, n_init=10)
            kmeans.fit(filtered_pixels)

            # Get the cluster centers (dominant colors)
            colors = kmeans.cluster_centers_

            # Count the frequency of each cluster
            labels = kmeans.labels_
            label_counts = Counter(labels)

            # Get the most frequent color
            most_common_label = label_counts.most_common(1)[0][0]
            dominant_color_rgb = colors[most_common_label]

            # Convert to color name
            color_name = self._rgb_to_color_name(dominant_color_rgb)

            return color_name

        except Exception as e:
            print(f"Error in color detection: {e}")
            return 'Unknown'

    def _rgb_to_color_name(self, rgb):
        """
        Convert RGB values to nearest color name

        Args:
            rgb (np.array): RGB color values

        Returns:
            str: Color name
        """
        min_distance = float('inf')
        closest_color = 'Unknown'

        for color_name, (lower, upper) in self.COLOR_RANGES.items():
            lower = np.array(lower)
            upper = np.array(upper)

            # Check if RGB is within range
            if np.all(rgb >= lower) and np.all(rgb <= upper):
                # Calculate Euclidean distance to center of range
                center = (lower + upper) / 2
                distance = np.linalg.norm(rgb - center)

                if distance < min_distance:
                    min_distance = distance
                    closest_color = color_name

        # If no range matched, find closest by Euclidean distance
        if closest_color == 'Unknown':
            for color_name, (lower, upper) in self.COLOR_RANGES.items():
                center = (np.array(lower) + np.array(upper)) / 2
                distance = np.linalg.norm(rgb - center)

                if distance < min_distance:
                    min_distance = distance
                    closest_color = color_name

        return closest_color

    def visualize_color(self, rgb, size=(100, 100)):
        """
        Create a visualization of a color

        Args:
            rgb (np.array): RGB color values
            size (tuple): Size of the color swatch

        Returns:
            np.array: Color swatch image
        """
        color_img = np.ones((size[1], size[0], 3), dtype=np.uint8)
        color_img[:, :] = rgb.astype(np.uint8)
        return color_img


if __name__ == '__main__':
    # Test the color detector
    detector = ColorDetector()

    # Create test images with different colors
    test_colors = [
        ([0, 0, 255], 'Red'),
        ([255, 0, 0], 'Blue'),
        ([0, 255, 0], 'Green'),
        ([255, 255, 255], 'White'),
        ([0, 0, 0], 'Black'),
    ]

    for bgr, expected in test_colors:
        test_img = np.ones((100, 100, 3), dtype=np.uint8)
        test_img[:, :] = bgr
        detected = detector.get_dominant_color(test_img)
        print(f"Expected: {expected}, Detected: {detected}")
