import os
import glob
import cv2
import pandas as pd
import numpy as np
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

def extract_visual_metrics(video_path):
    """
    Extracts Motion, Brightness, Contrast, and Saturation from a video.
    Returns a dictionary of scores (normalized 0-1 where possible).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    # Processing parameters
    frame_skip = 5  # Process every 5th frame to speed up
    count = 0
    
    # Store frame-by-frame stats
    motion_values = []
    brightness_values = []
    contrast_values = []
    saturation_values = []
    
    prev_gray = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if count % frame_skip == 0:
            # 1. Convert to HSV for Color/Brightness analysis
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            
            # --- BRIGHTNESS (V channel) ---
            avg_brightness = np.mean(v) / 255.0
            brightness_values.append(avg_brightness)
            
            # --- CONTRAST (Standard Deviation of V channel) ---
            # High std dev = High contrast (lots of darks and lights)
            contrast = np.std(v) / 128.0 # Normalize approx
            contrast_values.append(contrast)
            
            # --- SATURATION (S channel) ---
            avg_saturation = np.mean(s) / 255.0
            saturation_values.append(avg_saturation)

            # 2. Motion Calculation (Grayscale Difference)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)

            if prev_gray is not None:
                frame_delta = cv2.absdiff(prev_gray, gray)
                thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
                motion_score = np.count_nonzero(thresh) / thresh.size
                motion_values.append(motion_score)

            prev_gray = gray
            
        count += 1

    cap.release()

    if not brightness_values:
        return None

    # Aggregate results (Mean across the scene)
    return {
        'Motion': np.mean(motion_values) if motion_values else 0.0,
        'Brightness': np.mean(brightness_values),
        'Contrast': np.mean(contrast_values),
        'Saturation': np.mean(saturation_values)
    }

def process_visual_intensity(root_folder):
    print("Starting Visual Intensity Extraction...")
    
    for subdir, dirs, files in os.walk(root_folder):
        mp4_files = glob.glob(os.path.join(subdir, "*.mp4"))
        
        if not mp4_files:
            continue

        video_name = os.path.basename(subdir)
        print(f"Processing: {video_name}")

        mp4_files.sort()
        csv_data = []

        for file_path in mp4_files:
            file_name = os.path.basename(file_path)
            scene_name = os.path.splitext(file_name)[0]
            
            metrics = extract_visual_metrics(file_path)
            
            if metrics:
                # We create a composite "Visual Intensity" score
                # Formula: (Motion * 0.5) + (Contrast * 0.3) + (Saturation * 0.2)
                # You can adjust these weights based on what matters more to you.
                composite_intensity = (
                    (metrics['Motion'] * 100 * 0.5) + 
                    (metrics['Contrast'] * 100 * 0.3) + 
                    (metrics['Saturation'] * 100 * 0.2)
                )

                csv_data.append({
                    'Scenes': scene_name,
                    'Motion': round(metrics['Motion'], 4),
                    'Brightness': round(metrics['Brightness'], 4),
                    'Contrast': round(metrics['Contrast'], 4),
                    'Saturation': round(metrics['Saturation'], 4),
                    'Total_Visual_Intensity': round(composite_intensity, 2)
                })
            else:
                csv_data.append({
                    'Scenes': scene_name,
                    'Motion': 0, 'Brightness': 0, 'Contrast': 0, 'Saturation': 0, 'Total_Visual_Intensity': 0
                })

        if csv_data:
            df = pd.DataFrame(csv_data)
            output_path = os.path.join(subdir, f"{video_name}_visual_intensity.csv")
            df.to_csv(output_path, sep='|', index=False)
            print(f"  -> Saved: {output_path}")

if __name__ == "__main__":
    # UPDATE PATH
    ROOT_DIRECTORY = "/data/ghosh/root/Causality-research/Saved_scenes"
    
    if os.path.exists(ROOT_DIRECTORY):
        process_visual_intensity(ROOT_DIRECTORY)
    else:
        print("Directory not found.")