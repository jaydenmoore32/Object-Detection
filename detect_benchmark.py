import time
import numpy as np
import cv2
from ultralytics import YOLO

times = []
frames = []
class Benchmark:
    #Constuctor 
    def __init__(self, model, image, warmup = 3, runs = 50, log_file = "benchmark.txt", times = [], frames = []):
        self.model = model
        self.image = image
        self.warmup = warmup
        self.runs = runs
        self.log_file = log_file

    #run method
    def run(self):
        from object_detect import ObjectDetect
        detector= ObjectDetect()
        print("Starting Benchmark:")

        #warmup the device- mainly for CUDA
        for i in range(self.warmup):
            print(f"\nWarmup Run #{i+1}")
            detector.detect_frame()

        #collect speed and frame data
        prev_frame_time = 0
        for i in range(self.runs):
            print(f"\nRun #{(i+1)}")
            start = time.time()
            detector.detect_frame()
            end = time.time()
            total = end-start
            times.append(total)

            #get fps data
            new_frame_time = time.time()
            fps = int(1 / (new_frame_time - prev_frame_time))
            prev_frame_time = new_frame_time
            frames.append(fps)

    def output_data(self):
        #Calculations and ouptut
        avg_time = np.mean(times) * 1000 #convert to ms
        avg_fps = np.mean(frames)
        result_logs = (f"BENCHMARK:\nTotal runs: {self.runs}\nAverage run time: {avg_time:.1f} ms\nAverage FPS: {avg_fps} ")
        print (result_logs)

        with open(self.log_file, "w") as f:
            f.write(result_logs)