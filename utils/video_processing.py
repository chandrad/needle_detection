# video_processing.py
"""
Video processing utilities for foreign body detection project.
"""

import cv2
import os
import subprocess
from pathlib import Path


def download_youtube_video(video_url, output_dir="data/raw", filename=None):
    """
    Download YouTube video using yt-dlp.
    
    Args:
        video_url (str): YouTube video URL
        output_dir (str): Directory to save the video
        filename (str): Optional custom filename
    
    Returns:
        str: Path to downloaded video file
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Use yt-dlp to download the video
    cmd = [
        "yt-dlp",
        video_url,
        "--output", str(output_path / "%(title)s.%(ext)s"),
        "--no-playlist",
        "--cookies-from-browser", "chrome"  # Try with browser cookies to handle age restriction
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("Video downloaded successfully!")
        # Find the downloaded file
        video_files = list(output_path.glob("*"))
        if video_files:
            return str(video_files[0])
    except subprocess.CalledProcessError as e:
        print(f"Error downloading video: {e}")
        print(f"stderr: {e.stderr}")
        return None
    
    return None


def extract_frames_from_time_range(video_path, start_time, end_time, output_dir="data/frames", fps=2):
    """
    Extract frames from a specific time range of a video.
    
    Args:
        video_path (str): Path to the video file
        start_time (str): Start time in format "MM:SS" or "HH:MM:SS"
        end_time (str): End time in format "MM:SS" or "HH:MM:SS"
        output_dir (str): Directory to save extracted frames
        fps (float): Frames per second to extract
    
    Returns:
        list: List of extracted frame file paths
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Parse time strings to seconds
    start_seconds = time_to_seconds(start_time)
    end_seconds = time_to_seconds(end_time)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return []
    
    # Get video properties
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / video_fps
    
    print(f"Video duration: {duration:.2f} seconds")
    print(f"Extracting frames from {start_time} to {end_time}")
    
    # Set start and end frame numbers
    start_frame = int(start_seconds * video_fps)
    end_frame = int(end_seconds * video_fps)
    
    # Calculate frame interval based on desired fps
    frame_interval = max(1, int(video_fps / fps))
    
    # Extract filename without extension for naming frames
    video_name = Path(video_path).stem
    
    extracted_frames = []
    frame_count = 0
    
    for frame_num in range(start_frame, end_frame, frame_interval):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if ret:
            # Calculate timestamp for this frame
            timestamp = frame_num / video_fps
            timestamp_str = seconds_to_time(timestamp)
            
            # Save frame
            frame_filename = f"{video_name}_frame_{frame_count:04d}_{timestamp_str.replace(':', '-')}.jpg"
            frame_path = output_path / frame_filename
            
            cv2.imwrite(str(frame_path), frame)
            extracted_frames.append(str(frame_path))
            frame_count += 1
            
            print(f"Extracted frame {frame_count}: {frame_filename}")
    
    cap.release()
    print(f"Extracted {len(extracted_frames)} frames to {output_dir}")
    return extracted_frames


def time_to_seconds(time_str):
    """Convert time string (MM:SS or HH:MM:SS) to seconds."""
    parts = time_str.split(':')
    if len(parts) == 2:  # MM:SS format
        minutes, seconds = map(int, parts)
        return minutes * 60 + seconds
    elif len(parts) == 3:  # HH:MM:SS format
        hours, minutes, seconds = map(int, parts)
        return hours * 3600 + minutes * 60 + seconds
    else:
        raise ValueError("Time format should be MM:SS or HH:MM:SS")


def seconds_to_time(seconds):
    """Convert seconds to HH:MM:SS format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


if __name__ == "__main__":
    # Example usage for the specific video
    video_url = "https://youtu.be/D2CgcuRK_D4?si=87Q9VCgfjcrRTw44"
    
    # Try to download the video first
    print("Attempting to download video...")
    video_path = download_youtube_video(video_url)
    
    if video_path:
        print(f"Video downloaded to: {video_path}")
        
        # Extract frames from 32:50 to 41:52 (stitching action)
        print("Extracting frames for stitching action...")
        frames = extract_frames_from_time_range(
            video_path=video_path,
            start_time="32:50",
            end_time="41:52", 
            output_dir="data/frames",
            fps=2  # Extract 2 frames per second
        )
        print(f"Extracted {len(frames)} frames")
    else:
        print("Video download failed. Please manually download the video or check authentication.")
        print("If you have the video file, you can use extract_frames_from_time_range() directly.")
