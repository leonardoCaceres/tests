import cv2
from controll import *
import sys

from parallel.haar_cascade.controllWithHaarCascade import Parallel_haar_cascade
from parallel.ultra_lite_face_detection.inference_controll import (
    Parallel_ultra_lite_face_detection,
)

from serial_haar_cascade.controllWithHaarCascade import Serial_haar_cascade

cam = cv2.VideoCapture(0)

frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

center_x = frame_width / 2
center_y = frame_height / 2

print(frame_width)
print(frame_height)

movs = FetchMovements()
controll_instance = Controll(movs.load())

user_entry = None
if len(sys.argv) > 1:
    user_entry = sys.argv[1]

parallel_haar_cascade = Parallel_haar_cascade(
    controll=controll_instance
)

parallel_ultra_lite_face_detection = Parallel_ultra_lite_face_detection(
    controll=controll_instance
)

serial_haar_cascade = Serial_haar_cascade(
    controll=controll_instance
)

options = [parallel_haar_cascade, parallel_ultra_lite_face_detection, serial_haar_cascade]

used = None

for option in options:
    if option.name == user_entry:
        used = option
        
if used == None:
    used = parallel_ultra_lite_face_detection

used.loop(cam=cam, center_x=center_x, center_y=center_y)

controll_instance.go_to_neutral()

GPIO.cleanup()
cam.release()
cv2.destroyAllWindows()
