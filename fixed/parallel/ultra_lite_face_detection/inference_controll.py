import random
import cv2
import math
import multiprocessing
import time
from parallel.ultra_lite_face_detection.triton_inference import *
from parallel.ultra_lite_face_detection.recognition import *
from track import Interest_object, Point, Track


class Parallel_ultra_lite_face_detection:
    def __init__(self):
        self.name = "parallel_ultra_lite_face_detection"

    def _worker(self, func, type, steps, result_queue):
        if type != None:
            func(type, steps)
        else:
            func()
        result_queue.put(200)
        return

    def _get_middle(self, x, y, x1, y1):
        return int((x + x1) / 2), int((y + y1) / 2)

    def loop(self, cam, center_x, center_y):
        worker = self._worker
        inference = TritonInference()
        track = Track()
        has_moved = False
        result_queue = multiprocessing.Queue()
        amount_of_threads = 0
        _frame_width = 2 * center_x
        _frame_height = 2 * center_y
        color = (0, 255, 0) 
        tracked_objects = []
        frame_id = 0

        while True:
            _, frame = cam.read()
            start_time = time.time()

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            boxes, _ = inference.detect_faces([frame_rgb])

            detected_objects = []

            for box in boxes:
                x1 = int(box[0] * _frame_width)
                y1 = int(box[1] * _frame_height)
                x2 = int(box[2] * _frame_width)
                y2 = int(box[3] * _frame_height)

                point_min = Point(x1, y1)
                point_max = Point(x2, y2)
                larg = math.sqrt(pow(x1 - x2, 2))
                alt = math.sqrt(pow(y1 - y2, 2))
                detected_objects.append(Interest_object(
                        larg * alt, point_min, point_max, frame_id, random.randint(0, 100000)
                    )
                )
            
            tracked_objects = track.get_tracked_queue(detected_objects, tracked_objects, frame_id)

            first = True
            for tracked in tracked_objects:
                cv2.putText(frame, str(tracked.id), (tracked.point_min.x, tracked.point_min.y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0))
                if not tracked.was_centralized:
                    if first:
                        first = False
                        cv2.rectangle(frame, (tracked.point_min.x, tracked.point_min.y), (tracked.point_max.x, tracked.point_max.y), (255, 0, 0), 3)
                        continue
                cv2.rectangle(frame, (tracked.point_min.x, tracked.point_min.y), (tracked.point_max.x, tracked.point_max.y), color, 3)

            has_moved = amount_of_threads == result_queue.qsize()

            if has_moved:
                result_queue = multiprocessing.Queue()
                thread = multiprocessing.Process(
                                target=worker, args=(self.controll.go_to_neutral, None, None, result_queue)
                            )
                thread.run()

            fps = 1.0 / (time.time() - start_time)
            show_in_frame(frame, f"FPS: {fps:.1f}", (10, 30))
            show_in_frame(frame, f"X: {self.controll.step_count['hor']}", (10, 300))
            show_in_frame(frame, f"Y: {self.controll.step_count['ver']}", (10, 320))
            frame_id += 1

            cv2.imshow("Camera", frame)
            if cv2.waitKey(1) == ord("q"):
                break

def show_in_frame(frame, text, position):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)