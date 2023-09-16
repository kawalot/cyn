import os
import cv2
import numpy as np
import ffmpeg

from scipy.io import wavfile
from scipy.signal import find_peaks


def capture_stream(video_stream_url, output_filename, duration=30):
    try:
        input_stream = ffmpeg.input(video_stream_url)
        ffmpeg.output(input_stream, output_filename, t=duration).run()
    except ffmpeg.Error as e:
        print(e.stderr.decode())
        return False
    return True

def analyze_video(video_file):
    cap = cv2.VideoCapture(video_file)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_height, frame_width = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    region_start = (frame_width // 2 - 10, frame_height // 2 - 10)
    region_end = (frame_width // 2 + 10, frame_height // 2 + 10)
    frame_count = 0
    rectangles_timestamps = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        region = frame[region_start[1]:region_end[1], region_start[0]:region_end[0]]
        gray_region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        if np.mean(gray_region) > 200:
            timestamp_video = frame_count / fps
            rectangles_timestamps.append({"marker": frame_count, "timestamp": timestamp_video})

        frame_count += 1

    cap.release()
    return rectangles_timestamps

def detect_visual_markers(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_height, frame_width = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    # Define the region where the dot appears (you might need to adjust these based on your video)
    region_start = (frame_width//2 - 10, frame_height//2 - 10)
    region_end = (frame_width//2 + 10, frame_height//2 + 10)

    visual_markers = []

    ret, frame = cap.read()
    frame_count = 0

    while ret:
        region = frame[region_start[1]:region_end[1], region_start[0]:region_end[0]]
        gray_region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

        if np.mean(gray_region) > 200:
            timestamp = frame_count / fps
            # visual_markers.append(timestamp)
            visual_markers.append({"frame": frame_count, "timestamp": timestamp})
        
        frame_count += 1
        ret, frame = cap.read()

    cap.release()
    print("visual markers: ", visual_markers)
    print(len(visual_markers))
    return visual_markers

def detect_audio_markers(audio_path):
    sample_rate, data = wavfile.read(audio_path)
    print("sample rate: ", sample_rate)
    audio_duration = len(data) / sample_rate
    print("audio_duration ", audio_duration)
    data = np.mean(data, axis=1)
    peaks, _ = find_peaks(data, height=20000)

    audio_markers = [p/sample_rate for p in peaks]
    # print("audio markers: ", audio_markers)
    # print(len(audio_markers))

    return audio_markers

# def calculate_desynchronization(visual_markers, audio_markers):
#     desyncs = []
#
#     for v in visual_markers:
#         closest_audio_marker = min(audio_markers, key=lambda x:abs(x-v))
#         desync = closest_audio_marker - v
#         desyncs.append(desync)
#         audio_markers.remove(closest_audio_marker)
#
#     return desync

def calculate_desynchronization(visual_markers, audio_markers):
    desync_data = []

    for visual_marker in visual_markers:
        closest_audio_marker = min(audio_markers, key=lambda x: abs(x - visual_marker["timestamp"]))
        desync = closest_audio_marker - visual_marker["timestamp"]
        desync_data.append({"video_marker": visual_marker["timestamp"], "audio_marker": closest_audio_marker, "desync": desync})
        audio_markers.remove(closest_audio_marker)
    
    return desync_data

def clean_up_markers(markers, threshold=0.4):
    cleaned_markers = []
    previous_marker = 0.0

    for marker in markers:
        if marker - previous_marker > threshold:
            cleaned_markers.append(marker)
            previous_marker = marker
    rounded_audio_markers = [round(marker, 6) for marker in cleaned_markers]
    return rounded_audio_markers

def compress_markers(markers, gap_threshold=0.4):
    compressed_markers = [markers[0]]  # start with the first marker

    for i in range(1, len(markers)):
        if markers[i] - markers[i-1] > gap_threshold:
            compressed_markers.append(markers[i])
    rounded_audio_markers = [round(marker, 6) for marker in compressed_markers]
    print(rounded_audio_markers)
    print(len(rounded_audio_markers))
    return rounded_audio_markers

def main(video_stream_url):
    output_video_file = "output/output_video.mp4"
    output_audio_file = "output/output_audio.wav"

    if not capture_stream(video_stream_url, output_video_file):
        return

    ffmpeg.input(output_video_file).output(output_audio_file).run()
    visual_markers = detect_visual_markers(output_video_file)
    audio_markers = detect_audio_markers(output_audio_file)

    # cleaned_markers = clean_up_markers(audio_markers)
    compressed_markers = compress_markers(audio_markers)
    # print(cleaned_markers)
    # print(len(cleaned_markers))
    # desyncs = calculate_desynchronization(visual_markers, cleaned_markers)
    # for i, desync in enumerate(desyncs):
    #     print(f"Desynchronization at marker {i+1}: {desync:.4f} seconds.")
    desyncs = calculate_desynchronization(visual_markers, compressed_markers)
    for data in desyncs:
        print(f"Desynchronization at frame {data['video_marker']}: {data['desync']:.6f} seconds.")

if __name__ == "__main__":
    video_stream_url = "samples/blip.mp4"
    # video_stream_url = "tcp://23.20.90.14:4444"
    main(video_stream_url)

    if os.path.exists("output/output_video.mp4"):
        os.remove("output/output_video.mp4")
    else:
        print("The output video file does not exist")
    if os.path.exists("output/output_audio.wav"):
        os.remove("output/output_audio.wav")
    else:
        print("The output audio file does not exist")


