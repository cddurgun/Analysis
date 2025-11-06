"""
YouTube Video Downloader Module
Downloads videos from YouTube using yt-dlp
"""

import yt_dlp
import os
from pathlib import Path


class VideoDownloader:
    """Download videos from YouTube"""

    def __init__(self, output_dir='downloads'):
        """
        Initialize the video downloader

        Args:
            output_dir (str): Directory to save downloaded videos
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def download(self, url, filename=None):
        """
        Download a video from YouTube

        Args:
            url (str): YouTube video URL
            filename (str, optional): Custom filename for the video

        Returns:
            str: Path to the downloaded video file
        """
        if filename is None:
            filename = 'video.mp4'

        output_path = self.output_dir / filename

        ydl_opts = {
            'format': 'best[ext=mp4]/best',
            'outtmpl': str(output_path),
            'quiet': False,
            'no_warnings': False,
        }

        print(f"Downloading video from: {url}")

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])

            print(f"Video downloaded successfully to: {output_path}")
            return str(output_path)

        except Exception as e:
            print(f"Error downloading video: {e}")
            raise

    def get_video_info(self, url):
        """
        Get information about a YouTube video

        Args:
            url (str): YouTube video URL

        Returns:
            dict: Video information
        """
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            return {
                'title': info.get('title', 'Unknown'),
                'duration': info.get('duration', 0),
                'uploader': info.get('uploader', 'Unknown'),
                'view_count': info.get('view_count', 0),
            }


if __name__ == '__main__':
    # Test the downloader
    downloader = VideoDownloader()
    video_url = 'https://www.youtube.com/watch?v=57w2gYXjRic'

    info = downloader.get_video_info(video_url)
    print(f"Video Info: {info}")

    video_path = downloader.download(video_url, 'traffic_video.mp4')
    print(f"Downloaded to: {video_path}")
