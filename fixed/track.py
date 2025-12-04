import math
import cv2

class Point:
    x = 0
    y = 0

    def __init__(self, x, y):
        self.x = int(x)
        self.y = int(y)

    def dist(self, other) -> float:
        _pow = pow(self.x - other.x, 2) + pow(self.y - other.y, 2)
        _sqrt = math.sqrt(_pow)
        return _sqrt

class Interest_object:
    def __init__(self, size: float, point_min: Point, point_max: Point, frame_id: int, id: int):
        self.size = size
        self.point_min = point_min
        self.point_max = point_max
        self.threshold = size / 100
        self.center = Point(
            (point_min.x + point_max.x) / 2,
            (point_min.y + point_max.y) / 2
        )
        self.frame_id = frame_id
        self.track_count = 0
        self.was_centralized = False
        self.id = id

    def is_same(self, other: Point) -> bool:
        if self.center.dist(other.center) < self.threshold:
            return True
        return False
    
    def update(self, other):
        self.size = other.size
        self.point_min = other.point_min
        self.point_max = other.point_max
        self.threshold = other.threshold
        self.center = other.center
        self.frame_id = other.frame_id

class Track:
    def get_tracked_queue(self, detected_objects: list[Interest_object], tracked_objects: list[Interest_object], frame_id: int) -> list[Interest_object]:
        for tracked_index in range(len(tracked_objects)): 
            for detected in detected_objects:
                if detected.is_same(tracked_objects[tracked_index]) and tracked_objects[tracked_index].frame_id != frame_id:
                    tracked_objects[tracked_index].update(detected)
                    detected_objects.remove(detected)
                    break
        
        for tracked in tracked_objects:
            if tracked.frame_id != frame_id:
                tracked_objects.remove(tracked)

        tracked_objects.extend(detected_objects)
        return tracked_objects
