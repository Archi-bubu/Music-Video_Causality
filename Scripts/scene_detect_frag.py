import os
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector

# ================= CONFIGURATION =================
INPUT_VIDEO_DIR = '/data/ghosh/root/Causality-research/Saved_final'
OUTPUT_ROOT_DIR = '/data/ghosh/root/Causality-research/Saved_scenes-2'
THRESHOLD = 27.0
MIN_SCENE_LEN = 15
PRECISE_CUTS = True 
MAX_WORKERS = min(os.cpu_count(), 4) # Limit parallel ffmpeg processes to avoid crashing
# =================================================

def convert_to_h264(input_path):
    """
    Creates a temporary H.264 copy of the video if OpenCV fails to read it.
    Returns the path to the compatible video.
    """
    base, ext = os.path.splitext(input_path)
    output_path = f"{base}_h264_temp{ext}"
    
    print(f"   ⚠️  Format issue detected. Converting to compatible H.264 format...")
    
    cmd = [
        'ffmpeg', '-y',
        '-i', input_path,
        '-c:v', 'libx264',
        '-preset', 'ultrafast', # <--- SPEED OPTIMIZATION
        '-crf', '23',
        '-c:a', 'aac',
        '-loglevel', 'error',
        output_path
    ]
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise Exception("FFmpeg conversion failed.")
        
    return output_path

def cut_scene_task(cmd):
    """Helper function to run ffmpeg command in a thread."""
    subprocess.run(cmd)

def process_single_video(video_path, filename):
    video_name_no_ext = os.path.splitext(filename)[0]
    target_folder = os.path.join(OUTPUT_ROOT_DIR, video_name_no_ext)
    os.makedirs(target_folder, exist_ok=True)

    print(f"🎬 Processing: {filename}")

    # Track if we are using a temporary converted file
    working_video_path = video_path
    is_temp_file = False

    try:
        # 1. Try to open the video. 
        try:
            video = open_video(working_video_path)
        except Exception:
            working_video_path = convert_to_h264(video_path)
            is_temp_file = True
            video = open_video(working_video_path)

        # 2. Detect Scenes
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=THRESHOLD, min_scene_len=MIN_SCENE_LEN))
        
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        # LOGIC CHECK: If video is long but 0 scenes detected (AV1 bug fallback)
        if len(scene_list) == 0:
             duration_sec = video.duration.get_seconds()
             if duration_sec > 10 and not is_temp_file:
                 print("   ⚠️  0 scenes detected in long video. Likely AV1 codec error. Retrying with conversion...")
                 working_video_path = convert_to_h264(video_path)
                 is_temp_file = True
                 video = open_video(working_video_path)
                 scene_manager = SceneManager()
                 scene_manager.add_detector(ContentDetector(threshold=THRESHOLD, min_scene_len=MIN_SCENE_LEN))
                 scene_manager.detect_scenes(video)
                 scene_list = scene_manager.get_scene_list()

        print(f"   > Detected {len(scene_list)} scenes. Splitting in parallel...")

        # 3. Save CSV & Split
        csv_data = []
        cut_commands = [] # Collect commands for parallel execution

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

            cmd = ['ffmpeg', '-y']
            if PRECISE_CUTS:
                cmd.extend(['-i', working_video_path])
                cmd.extend(['-ss', start_time, '-to', end_time])
                # SPEED OPTIMIZATION: preset ultrafast
                cmd.extend(['-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac']) 
                cmd.extend(['-loglevel', 'error'])
            else:
                cmd.extend(['-ss', start_time, '-to', end_time])
                cmd.extend(['-i', working_video_path])
                cmd.extend(['-c', 'copy', '-loglevel', 'error'])

            cmd.append(scene_full_path)
            cut_commands.append(cmd)

        # EXECUTE IN PARALLEL
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            executor.map(cut_scene_task, cut_commands)

        # Write CSV
        csv_path = os.path.join(target_folder, f"{video_name_no_ext}_scenes.csv")
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Scene Number", "Start Time", "Start Frame", "End Time", "End Frame", "Filename", "Absolute Path"])
            writer.writerows(csv_data)

        print(f"   ✅ Done! Output in {target_folder}\n")

    except Exception as e:
        print(f"   ❌ Error processing {filename}: {e}\n")
    
    finally:
        if is_temp_file and os.path.exists(working_video_path):
            os.remove(working_video_path)
            print("   🧹 Cleaned up temporary conversion file.")

def main():
    if not os.path.exists(INPUT_VIDEO_DIR):
        print(f"Input directory '{INPUT_VIDEO_DIR}' does not exist.")
        return

    video_files = [f for f in os.listdir(INPUT_VIDEO_DIR) if f.lower().endswith('.mp4')]
    print(f"Found {len(video_files)} videos in queue.\n")

    for video_file in video_files:
        full_path = os.path.join(INPUT_VIDEO_DIR, video_file)
        process_single_video(full_path, video_file)

if __name__ == "__main__":
    main()