import os
import glob
import cv2
import pandas as pd
import warnings
from ultralytics import YOLO

# Suppress warnings
warnings.filterwarnings("ignore")

def count_people_yolo(model, image_path):
    """
    Runs YOLO inference on an image and counts the 'person' class.
    """
    try:
        # Run inference
        # conf=0.25 is the confidence threshold (25%)
        # classes=[0] tells YOLO to only look for class 0, which is 'person' in COCO dataset
        results = model.predict(image_path, conf=0.25, classes=[0], verbose=False)
        
        # The number of boxes detected is the number of people
        # results[0].boxes is the container for detections
        return len(results[0].boxes)
            
    except Exception as e:
        print(f"  Inference error: {e}")
        return "Error"

def extract_middle_frame(video_path, temp_image_path):
    """
    Extracts the middle frame from a video file.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    middle_index = frame_count // 2
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_index)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return False

    cv2.imwrite(temp_image_path, frame)
    return True

def process_people_counting(root_folder):
    print("Loading YOLOv8 model (this may take a moment first time)...")
    # Load the Nano model (fastest) or 'yolov8m.pt' (more accurate)
    # It will automatically download the weights file on first run.
    model = YOLO("yolov8n.pt") 
    print("Model loaded.")

    temp_frame_path = "temp_frame_yolo.jpg"
    
    for subdir, dirs, files in os.walk(root_folder):
        mp4_files = glob.glob(os.path.join(subdir, "*.mp4"))
        
        if not mp4_files:
            continue

        video_name = os.path.basename(subdir)
        print(f"Processing folder: {video_name}")

        mp4_files.sort()
        csv_data = []

        for file_path in mp4_files:
            file_name = os.path.basename(file_path)
            scene_name = os.path.splitext(file_name)[0]
            
            # 1. Extract Image
            success = extract_middle_frame(file_path, temp_frame_path)
            
            people_count = "Frame_Error"
            
            if success:
                # 2. Local YOLO Count
                people_count = count_people_yolo(model, temp_frame_path)
            
            csv_data.append({
                'Scenes': scene_name,
                'People_Count': people_count
            })

        # Save to CSV
        if csv_data:
            df = pd.DataFrame(csv_data)
            output_filename = f"{video_name}_people_count.csv"
            output_csv_path = os.path.join(subdir, output_filename)
            
            df.to_csv(output_csv_path, sep='|', index=False)
            print(f"Saved people counts to: {output_csv_path}")

    if os.path.exists(temp_frame_path):
        os.remove(temp_frame_path)

if __name__ == "__main__":
    # UPDATE THIS to your actual dataset location
    ROOT_DIRECTORY = "/data/ghosh/root/Causality-research/Saved_scenes"

    if os.path.exists(ROOT_DIRECTORY):
        process_people_counting(ROOT_DIRECTORY)
    else:
        print(f"The directory '{ROOT_DIRECTORY}' does not exist.")