from object_detect import ObjectDetect
from detect_benchmark import Benchmark
import torch

print(torch.cuda.is_available())
setup = ObjectDetect()
setup.run_benchmark()
setup.detect()