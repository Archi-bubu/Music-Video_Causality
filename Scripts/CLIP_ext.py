import os
import glob
import cv2
import torch
import pandas as pd
import warnings
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# Suppress warnings
warnings.filterwarnings("ignore")

def initialize_clip():
    """
    Load the pre-trained CLIP model and processor.
    We use the standard 'openai/clip-vit-base-patch32' model.
    """
    print("Loading CLIP model...")
    model_name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    print("Model loaded successfully.")
    return model, processor

def extract_middle_frame(video_path):
    """
    Extracts the middle frame from a video file using OpenCV.
    Returns a PIL Image object.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    # Get total frame count to find the middle
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    middle_index = frame_count // 2
    
    # Jump to the middle frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_index)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return None

    # Convert BGR (OpenCV) to RGB (PIL)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb)

def get_clip_features(model, processor, image):
    """
    Passes the image through CLIP to get the pooled output embedding.
    Returns a list of floats (the feature vector).
    """
    try:
        inputs = processor(images=image, return_tensors="pt")
        
        # Disable gradient calculation for inference
        with torch.no_grad():
            image_features = model.get_image_features(**inputs)
        
        # Convert tensor to a flat list of floats
        # The default projection_dim is 512
        return image_features.squeeze().tolist()
    except Exception as e:
        print(f"Inference error: {e}")
        return None

def process_video_features(root_folder):
    # Initialize model once
    model, processor = initialize_clip()
    
    # Walk through the directory structure
    for subdir, dirs, files in os.walk(root_folder):
        mp4_files = glob.glob(os.path.join(subdir, "*.mp4"))
        
        if not mp4_files:
            continue

        video_name = os.path.basename(subdir)
        print(f"Processing folder: {video_name}")

        # Sort files (scene_001, scene_002, etc.)
        mp4_files.sort()
        csv_data = []

        for file_path in mp4_files:
            file_name = os.path.basename(file_path)
            scene_name = os.path.splitext(file_name)[0]
            
            # 1. Extract Image from Video
            pil_image = extract_middle_frame(file_path)
            
            feature_str = "Frame_Extraction_Failed"
            
            if pil_image:
                # 2. Get CLIP Embeddings
                features = get_clip_features(model, processor, pil_image)
                
                if features:
                    # Format vector as a string: "[0.123, -0.456, ...]"
                    # We truncate float precision to 4 decimal places to save space
                    feature_str = "[" + ", ".join([f"{x:.4f}" for x in features]) + "]"
                else:
                    feature_str = "Inference_Failed"

            csv_data.append({
                'Scenes': scene_name,
                'CLIP_Features': feature_str
            })

        # Save to CSV
        if csv_data:
            df = pd.DataFrame(csv_data)
            output_filename = f"{video_name}_clip_features.csv"
            output_csv_path = os.path.join(subdir, output_filename)
            
            # Using pipe '|' separator as per previous format
            df.to_csv(output_csv_path, sep='|', index=False)
            print(f"Saved features to: {output_csv_path}")

if __name__ == "__main__":
    # UPDATE THIS to your actual dataset location
    ROOT_DIRECTORY = "/data/ghosh/root/Causality-research/Saved_scenes"

    if os.path.exists(ROOT_DIRECTORY):
        process_video_features(ROOT_DIRECTORY)
    else:
        print(f"The directory '{ROOT_DIRECTORY}' does not exist.")