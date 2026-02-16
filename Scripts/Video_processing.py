import os
import csv
import subprocess
import sys
from multiprocessing import Pool, cpu_count
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector

# ================= CONFIGURATION =================
INPUT_VIDEO_DIR = '/data/ghosh/root/Causality-research/Saved_final'
OUTPUT_ROOT_DIR = '/data/ghosh/root/Causality-research/Processed_video'

# --- PERFORMANCE SETTINGS ---
USE_GPU = True  # Set to True if you have an NVIDIA GPU

# CRITICAL: If using GPU, set this to 4 or 5. 
# Consumer NVIDIA cards block more than 5 concurrent sessions.
# If using CPU only, we use half your cores.
if USE_GPU:
    NUM_WORKERS = 4 
else:
    NUM_WORKERS = max(1, cpu_count() // 2)

THRESHOLD = 27.0
MIN_SCENE_LEN = 15
PRECISE_CUTS = True 
# =================================================

def convert_to_h264(input_path):
    """
    Creates a temporary H.264 copy. 
    Switches between CPU (libx264) and GPU (h264_nvenc) automatically.
    """
    base, ext = os.path.splitext(input_path)
    output_path = f"{base}_temp_{os.getpid()}{ext}"
    
    cmd = ['ffmpeg', '-y', '-threads', '1', '-i', input_path]

    if USE_GPU:
        # GPU ACCELERATION (Fastest)
        # -preset p1 is the fastest NVENC preset
        cmd.extend(['-c:v', 'h264_nvenc', '-preset', 'fast', '-c:a', 'aac'])
    else:
        # CPU FALLBACK
        cmd.extend(['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-c:a', 'aac'])

    cmd.extend(['-loglevel', 'error', output_path])
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise Exception("FFmpeg conversion failed.")
    return output_path

def process_single_video(args):
    """
    Worker function. 
    """
    video_path, filename = args
    video_name_no_ext = os.path.splitext(filename)[0]
    target_folder = os.path.join(OUTPUT_ROOT_DIR, video_name_no_ext)
    
    os.makedirs(target_folder, exist_ok=True)

    log_prefix = f"[{filename}]" 
    working_video_path = video_path
    is_temp_file = False

    try:
        # --- 1. OPEN / FIX VIDEO ---
        try:
            video = open_video(working_video_path)
            if video.duration is None or video.duration.get_seconds() == 0:
                raise ValueError("Zero duration detected")
        except Exception:
            # Conversion Trigger
            try:
                working_video_path = convert_to_h264(video_path)
                is_temp_file = True
                video = open_video(working_video_path)
            except Exception as e:
                return f"{log_prefix} ❌ FAILED conversion: {e}"

        # --- 2. DETECT SCENES (CPU) ---
        # Note: We keep detection on CPU. Moving detection to GPU requires 
        # complex OpenCV compilation and rarely yields speed gains for this specific algorithm.
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=THRESHOLD, min_scene_len=MIN_SCENE_LEN))
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        # Double Check: If long video but 0 scenes, retry with conversion
        if len(scene_list) == 0:
             duration_sec = video.duration.get_seconds()
             if duration_sec > 10 and not is_temp_file:
                 working_video_path = convert_to_h264(video_path)
                 is_temp_file = True
                 video = open_video(working_video_path)
                 scene_manager = SceneManager()
                 scene_manager.add_detector(ContentDetector(threshold=THRESHOLD, min_scene_len=MIN_SCENE_LEN))
                 scene_manager.detect_scenes(video)
                 scene_list = scene_manager.get_scene_list()

        # --- 3. SPLIT & SAVE (GPU ACCELERATED) ---
        csv_data = []
        for i, scene in enumerate(scene_list):
            start, end = scene
            start_time = start.get_timecode()
            end_time = end.get_timecode()
            
            scene_filename = f"scene_{str(i+1).zfill(3)}.mp4"
            scene_full_path = os.path.join(target_folder, scene_filename)
            
            csv_data.append([
                i + 1, start_time, start.get_frames(), end_time, end.get_frames(),
                scene_filename, os.path.abspath(scene_full_path)
            ])

            cmd = ['ffmpeg', '-y', '-threads', '1'] 
            
            if PRECISE_CUTS:
                cmd.extend(['-i', working_video_path])
                cmd.extend(['-ss', start_time, '-to', end_time])
                
                if USE_GPU:
                    # GPU ENCODING (NVENC)
                    # -preset p1: High performance
                    cmd.extend(['-c:v', 'h264_nvenc', '-preset', 'fast', '-c:a', 'aac'])
                else:
                    # CPU ENCODING (x264)
                    cmd.extend(['-c:v', 'libx264', '-preset', 'fast', '-c:a', 'aac'])
                
                cmd.extend(['-loglevel', 'error'])
            else:
                cmd.extend(['-ss', start_time, '-to', end_time])
                cmd.extend(['-i', working_video_path])
                cmd.extend(['-c', 'copy', '-loglevel', 'error'])

            cmd.append(scene_full_path)
            subprocess.run(cmd)

        # Write CSV
        csv_path = os.path.join(target_folder, f"{video_name_no_ext}_scenes.csv")
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Scene Number", "Start Time", "Start Frame", "End Time", "End Frame", "Filename", "Absolute Path"])
            writer.writerows(csv_data)

        # Cleanup
        if is_temp_file and os.path.exists(working_video_path):
            os.remove(working_video_path)

        return f"{log_prefix} ✅ Done! {len(scene_list)} scenes extracted."

    except Exception as e:
        if is_temp_file and os.path.exists(working_video_path):
            os.remove(working_video_path)
        return f"{log_prefix} ❌ Error: {e}"

def main():
    if not os.path.exists(INPUT_VIDEO_DIR):
        print(f"Input directory '{INPUT_VIDEO_DIR}' does not exist.")
        return

    # Gather files
    video_files = [f for f in os.listdir(INPUT_VIDEO_DIR) if f.lower().endswith('.mp4')]
    if not video_files:
        print("No MP4 files found.")
        return

    tasks = []
    for f in video_files:
        tasks.append((os.path.join(INPUT_VIDEO_DIR, f), f))

    print(f"🚀 Starting Multiprocessing Pool with {NUM_WORKERS} workers.")
    print(f"⚡ GPU Acceleration: {'ENABLED' if USE_GPU else 'DISABLED'}")
    print(f"📝 Found {len(tasks)} videos to process.")
    print("---------------------------------------------------")

    with Pool(processes=NUM_WORKERS) as pool:
        for result in pool.imap_unordered(process_single_video, tasks):
            print(result)

    print("---------------------------------------------------")
    print("🏁 All tasks completed.")

if __name__ == "__main__":
    main()