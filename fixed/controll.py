#!/usr/bin/python

import multiprocessing
import RPi.GPIO as GPIO
import time

class Controll:
    def __init__(self, movs: dict):
        last_move = {"hor": movs.get("hor", 0), "ver": movs.get("ver", 0)} 
        self.step_count = last_move
        self.x_step = 170/50
        self.y_step = 100/50
        self.setup()
        self.go_to_neutral()

    def setup(self):
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)

        ### Horizontal
        Hor_A_1_pin = 22 # 4  # 23  # white
        Hor_A_2_pin = 27 # 17  # 18  # black
        Hor_B_1_pin = 17 # 27  # 15  # brown
        Hor_B_2_pin = 4 # 22  # 14  # red

        ### Vertical
        Ver_A_1_pin = 19 # 5  # 22  # gray
        Ver_A_2_pin = 13 # 6  # 27  # purple
        Ver_B_1_pin = 6 # 13  # 17  # blue
        Ver_B_2_pin = 5 # 19  # 11  # green

        # adjust if different
        self.step_range = 8
        seq = [[0, 0, 0, 0] for _ in range(self.step_range)]
        seq[0] = [1, 0, 0, 0]
        seq[1] = [1, 1, 0, 0]
        seq[2] = [0, 1, 0, 0]
        seq[3] = [0, 1, 1, 0]
        seq[4] = [0, 0, 1, 0]
        seq[5] = [0, 0, 1, 1]
        seq[6] = [0, 0, 0, 1]
        seq[7] = [1, 0, 0, 1]
        self.seq = seq.copy()
        ratio = 25
        self.delay = 1 / 1000.0
        angle = 90

        GPIO.setup(Hor_A_1_pin, GPIO.OUT)
        GPIO.setup(Hor_A_2_pin, GPIO.OUT)
        GPIO.setup(Hor_B_1_pin, GPIO.OUT)
        GPIO.setup(Hor_B_2_pin, GPIO.OUT)

        self.hor = [Hor_A_1_pin, Hor_A_2_pin, Hor_B_1_pin, Hor_B_2_pin]

        GPIO.setup(Ver_A_1_pin, GPIO.OUT)
        GPIO.setup(Ver_A_2_pin, GPIO.OUT)
        GPIO.setup(Ver_B_1_pin, GPIO.OUT)
        GPIO.setup(Ver_B_2_pin, GPIO.OUT)

        self.ver = [Ver_A_1_pin, Ver_A_2_pin, Ver_B_1_pin, Ver_B_2_pin]

        self.steps = int(angle / (360 / ratio) * 8)

    def go_to_neutral(self):
        _hor_count = self.step_count.get("hor", 0)
        _ver_count = self.step_count.get("ver", 0)
        step_range = self.step_range
        seq = self.seq
        delay = self.delay
        if _hor_count != 0:
            pins = self.get_pins_from_string("hor")
            if _hor_count > 0:
                for _ in range(_hor_count):
                    for j in reversed(range(step_range)):
                        self.set_step(seq[j][0], seq[j][1], seq[j][2], seq[j][3], pins)
                        time.sleep(delay)
            else:
                for _ in range(_hor_count):
                    for j in range(range(step_range)):
                        self.set_step(seq[j][0], seq[j][1], seq[j][2], seq[j][3], pins)
                        time.sleep(delay)
        
        if _ver_count != 0:
            pins = self.get_pins_from_string("ver")
            if _ver_count < 0:
                for _ in range(_ver_count):
                    for j in reversed(range(step_range)):
                        self.set_step(seq[j][0], seq[j][1], seq[j][2], seq[j][3], pins)
                        time.sleep(delay)
            else:
                for _ in range(_ver_count):
                    for j in range(step_range):
                        self.set_step(seq[j][0], seq[j][1], seq[j][2], seq[j][3], pins)
                        time.sleep(delay)
        return
    
    def move(self, cx, cy, center_x, center_y, worker, center_min_dist_x, center_min_dist_y) -> int:
        steps_hor = self.step_count["hor"]
        steps_ver = self.step_count["ver"]
        amount_of_threads = 0
        result_queue = multiprocessing.Queue()
        
        x_dist = abs(cx - center_x)
        if x_dist > center_min_dist_x:
            steps_x = int(x_dist / self.x_step)
            steps_x = steps_x if steps_x <= 50 else 50
            if cx < center_x and steps_hor <= 300:
                fun_hor = self.forward
                self.step_count["hor"] += steps_x
                amount_of_threads += 1
                thread_hor = multiprocessing.Process(
                    target=worker, args=(fun_hor, "hor", steps_x, result_queue)
                )
                thread_hor.start()
            elif cx > center_x and steps_hor >= -300:
                fun_hor = self.backwards
                self.step_count["hor"] -= steps_x
                amount_of_threads += 1
                thread_hor = multiprocessing.Process(
                    target=worker, args=(fun_hor, "hor", steps_x, result_queue)
                )
                thread_hor.start()

        y_dist = abs(cy - center_y)
        if y_dist > center_min_dist_y:
            steps_y = int(y_dist / self.y_step)
            steps_y = steps_y if steps_y <= 50 else 50
            if cy < center_y and steps_ver <= 150:
                fun_ver = self.backwards
                self.step_count["ver"] += steps_y
                amount_of_threads += 1
                thread_ver = multiprocessing.Process(
                    target=worker, args=(fun_ver, "ver", steps_y, result_queue)
                )
                thread_ver.start()
            elif cy > center_y and steps_ver >= -100:
                fun_ver = self.forward
                self.step_count["ver"] -= steps_y
                amount_of_threads += 1
                thread_ver = multiprocessing.Process(
                    target=worker, args=(fun_ver, "ver", steps_y, result_queue)
                )
                thread_ver.start()
        return amount_of_threads, result_queue

    def set_step(self, w1, w2, w3, w4, pinout):
        GPIO.output(pinout[0], w1)
        GPIO.output(pinout[1], w2)
        GPIO.output(pinout[2], w3)
        GPIO.output(pinout[3], w4)

    def forward(self, mov: str, steps: int):
        step_range = self.step_range
        seq = self.seq
        delay = self.delay
        pins = self.get_pins_from_string(mov)

        for _ in range(steps):
            for j in range(step_range):
                self.set_step(seq[j][0], seq[j][1], seq[j][2], seq[j][3], pins)
                time.sleep(delay)


    def backwards(self, mov: str, steps: int):
        step_range = self.step_range
        seq = self.seq
        delay = self.delay
        pins = self.get_pins_from_string(mov)

        for _ in range(steps):
            for j in reversed(range(step_range)):
                self.set_step(seq[j][0], seq[j][1], seq[j][2], seq[j][3], pins)
                time.sleep(delay)

    def get_pins_from_string(self, string: str) -> list:
        if string == "hor":
            return self.hor
        return self.ver
    
class FetchMovements:
    def __init__(self) :
        self.file_name = "movs"
        return
    
    def save(self, movements: map):
        with open(self.file_name, "w") as file:
            file.write(f"horizontal: {movements['hor']}\n")
            file.write(f"vertical: {movements['ver']}")
            file.close()
    
    def load(self) -> map:
        try:
            with open(self.file_name, "r") as file:
                file.close()
        except:
            with open(self.file_name, "w") as file:
                file.close()
        with open(self.file_name, "r") as file:
            movs = {}
            for line in file:
                value = line.split(":")[1].strip()
                if "horizontal" in line:
                    movs["hor"] = int(value)
                elif "vertical" in line:
                    movs["ver"] = int(value)
            return movs