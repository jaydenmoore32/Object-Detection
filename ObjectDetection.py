import cv2 as cv
import numpy as np
from ultralytics import YOLO
import time
import argparse

cap = cv.VideoCapture(0)
cap.set(cv.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 1080)
model = YOLO('yolov8s.pt')

prev_frame_time = 0
new_frame_time = 0

#ensure camera is opened
if not cap.isOpened():
    print("Cannot open selected camera")
    exit()

#for every frame:
while True:
    ret, frame = cap.read()
    #ensure frames are captured
    if not ret:
        print("Frames were not captured.")
        exit()

     #flip and onvert frame to prefered color
    flippedFrame = cv.flip(frame,1)
    showFrame = cv.cvtColor(flippedFrame, cv.COLOR_BGR2RGB)

    #predict and track results for each frame
    results = model.predict(showFrame)
    trackResults = model.track(showFrame, persist=True)

    #frame for default dispalay
    #trackFrame = trackResults[0].plot()

    result = results[0]
    boxes = result.boxes
    for box in boxes:
        clsID = int(box.cls[0])
        name = model.names[clsID]
        conf = round(box.conf[0].item(), 2)
        list = box.xyxy.tolist()
        coords = list[0]
        x1,y1,x2,y2 = map(int, coords[:4])

        #put rectangle around each object
        #label with name and confidence score 10 frames above rectangle
        cv.putText(showFrame, f"{name.capitalize()} | Confidence: {conf}", (x1, y1-10),cv.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv.LINE_AA )
        cv.rectangle(showFrame, (x1,y1),(x2,y2), (0,255,0),3)
    
    #get fps and put text in frame
    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time)
    prev_frame_time = new_frame_time
    fps_text = f"FPS: {int(fps)}"
    cv.putText(showFrame, fps_text, (10,30), cv.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv.LINE_4  )

    #display frame
    cv.imshow("Detector",showFrame)

    if cv.waitKey(1) == ord('q'):
        break
        
cap.release()
cv.destroyAllWindows()