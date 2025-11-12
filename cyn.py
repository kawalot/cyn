import argparse
import os
import cv2
import numpy as np
import ffmpeg

from scipy.io import wavfile
from scipy.signal import find_peaks
from math import floor


def capture_stream(video_stream_url, output_filename, duration):
    try:
        input_stream = ffmpeg.input(video_stream_url)
        ffmpeg.output(input_stream, output_filename, t=duration).run()
    except ffmpeg.Error as e:
        print(e)
        return False
    return True

def detect_visual_markers(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_height, frame_width = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    region_start = (frame_width//2 - 10, frame_height//2 - 10)
    region_end = (frame_width//2 + 10, frame_height//2 + 10)

    visual_markers = []
    visual_markers_timestamps = []

    ret, frame = cap.read()
    frame_count = 0

    while ret:
        region = frame[region_start[1]:region_end[1], region_start[0]:region_end[0]]
        gray_region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

        if np.mean(gray_region) > 200:
            timestamp = frame_count / fps
            visual_markers_timestamps.append(timestamp)
            visual_markers.append({"frame": frame_count, "timestamp": timestamp})
        
        frame_count += 1
        ret, frame = cap.read()

    cap.release()
    # print("visual markers: ", visual_markers)
    # print(len(visual_markers))
    print("Video params:", frame_width, frame_height, fps)
    return visual_markers_timestamps

def detect_sound_markers(audio_path):
    sample_rate, data = wavfile.read(audio_path)
    # audio_duration = len(data) / sample_rate
    data = np.mean(data, axis=1)
    peaks, _ = find_peaks(data, height=20000)
    audio_markers = [p/sample_rate for p in peaks]
    if not audio_markers:
        raise Exception("No audio markers found") 
    return audio_markers

def compress_markers(markers, gap_threshold=0.4):
    compressed_markers = [markers[0]]  # start with the first marker

    for i in range(1, len(markers)):
        if markers[i] - markers[i-1] > gap_threshold:
            compressed_markers.append(markers[i])
    rounded_markers = [round(marker, 6) for marker in compressed_markers]
    return rounded_markers

def calculate_desync(visual_markers, sound_markers):
    desync_data = []
    for visual_marker in visual_markers:
        try:
            closest_sound_marker = min(sound_markers, key=lambda x: abs(x - visual_marker))
        except ValueError:
            closest_sound_marker = None
        if closest_sound_marker:
            desync = closest_sound_marker - visual_marker
            desync_data.append({"visual_marker": visual_marker, "sound_marker": closest_sound_marker, "desync": desync})
            sound_markers.remove(closest_sound_marker)
        else:
            continue
    return desync_data

def calculate_linear_regression_desynchronization(visual_markers, audio_markers):
    x = np.array(visual_markers)
    y = np.array(audio_markers)

    # Ensure that we have the same number of visual and audio markers
    if len(x) > len(y):
        x = x[:len(y)]
    elif len(x) < len(y):
        y = y[:len(x)]

    # Calculate the linear regression coefficients
    A = np.vstack([x, np.ones(len(x))]).T
    m, c = np.linalg.lstsq(A, y, rcond=None)[0]

    return m, c

def main(stream_url, duration):
    output_video_file = "output/output_video.mp4"
    output_audio_file = "output/output_audio.wav"

    if not capture_stream(stream_url, output_video_file, duration):
        return

    ffmpeg.input(output_video_file).output(output_audio_file).run()
    visual_markers = detect_visual_markers(output_video_file)
    sound_markers = detect_sound_markers(output_audio_file)

    compressed_sound_markers = compress_markers(sound_markers)
    compressed_visual_markers = compress_markers(visual_markers)
    print()
    print("Detected visual markers", compressed_visual_markers, "len", len(compressed_visual_markers))
    print("Detected sound markers", compressed_sound_markers, "len", len(compressed_sound_markers))

    print("------------------------------------------------------------------------------------------------------")
    print('''[ITU-R BT.1359] 
    The threshold of detectability is about 45 ms to –125 ms (audio leading video is indicated as a
    positive value; audio lagging behind video is indicated as a negative value).
    The threshold of acceptability is about 90 ms to –185 ms on the average, with respect to perfect
    lip-sync.''')
    print("------------------------------------------------------------------------------------------------------")
    # desyncs = calculate_desynchronization(compressed_visual_markers, compressed_audio_markers)
    # for data in desyncs:
    #     print(f"Desynchronization at frame {data['frame']}, video timestamp {data['video_marker']}, audio timestamp {data['sound_marker"]}: {data['desync']:.6f} seconds.")
        
    desyncs = calculate_desync(compressed_visual_markers, compressed_sound_markers)  
    print()
    for data in desyncs:
        miliseconds = floor(data['desync'] * 1000)
        print(f"Visual marker: {data['visual_marker']:>10}   Sound marker: {data['sound_marker']:>10}       Desync: {data['desync']:>.6f} seconds ({miliseconds} miliseconds)")

    # m, c = calculate_linear_regression_desynchronization(visual_markers, sound_markers)
    #
    print("------------------------------------------------------------------------------------------------------")
    # print(f"The slope (m) of the regression line is: {m}")
    # print(f"The intercept (c) of the regression line is: {c}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process video stream for desynchronization checks.')
    
    parser.add_argument('-i', '--input', dest='stream_url', required=True, 
                        help='Specify the video stream URL or file path (e.g. -i tcp://23.20.90.14:4444 or -i samples/1080_30.mp4)')
    
    parser.add_argument('-d', '--duration', dest='duration', type=int, default=30,
                        help='Specify the duration (in seconds) for processing.')

    args = parser.parse_args()
    
    main(args.stream_url, args.duration)

    # if os.path.exists("output/output_video.mp4"):
    #     os.remove("output/output_video.mp4")
    # else:
    #     print("Can't clean up, temp video file does not exist")
    # if os.path.exists("output/output_audio.wav"):
    #     os.remove("output/output_audio.wav")
    # else:
    #     print("Can't clean up, audio file does not exist")


