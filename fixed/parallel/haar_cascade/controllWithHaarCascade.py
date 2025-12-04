import time
import cv2
import multiprocessing


class Parallel_haar_cascade:
    def __init__(self, controll):
        self.forward = controll.forward
        self.backwards = controll.backwards
        self.name = "parallel_haar_cascade"

    def get_name(self) -> str:
        return self.name

    def _worker(self, func, arg, result_queue):
        func(arg)
        result_queue.put(200)
        return

    def _get_middle(self, x, y, x1, y1):
        return int((x + x1) / 2), int((y + y1) / 2)

    def loop(self, cam, center_x, center_y):
        worker = self._worker
        forward = self.forward
        backwards = self.backwards

        cx = 0
        cy = 0

        thread_hor = None
        thread_ver = None

        has_moved = False
        result_queue = multiprocessing.Queue()

        fun_hor = None
        fun_ver = None

        detec = cv2.CascadeClassifier("parallel/haar_cascade/haarcascade_frontalface_default.xml")
        amount_of_threads = 0

        while True:
            ret, frame = cam.read()
            start_time = time.time()

            cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            face = detec.detectMultiScale(cinza, 1.3, 3)

            for x, y, larg, alt in face:
                cv2.rectangle(frame, (x, y), (x + larg, y + alt), (0, 255, 0), 3)
                cx, cy = self._get_middle(x, y, x + larg, y + alt)

            has_moved = amount_of_threads == result_queue.qsize()
            if cx != None and cy != None and has_moved:
                amount_of_threads = 0
                result_queue = multiprocessing.Queue()

                if abs(cx - center_x) > 60:
                    ###ON THE RIGHT OF THE CENTER
                    if cx < center_x:
                        fun_hor = forward
                    ###ON THE LEFT OF THE CENTER
                    else:
                        fun_hor = backwards
                    amount_of_threads += 1
                    thread_hor = multiprocessing.Process(
                        target=worker, args=(fun_hor, "hor", result_queue)
                    )
                    thread_hor.start()

                if abs(cy - center_y) > 40:
                    ###ON THE TOP OF THE CENTER
                    if cy < center_y:
                        fun_ver = backwards
                    ###ON THE BELOW OF THE CENTER
                    else:
                        fun_ver = forward
                    amount_of_threads += 1
                    thread_ver = multiprocessing.Process(
                        target=worker, args=(fun_ver, "ver", result_queue)
                    )
                    thread_ver.start()

                if result_queue.qsize() > 1:
                    if thread_hor != None:
                        thread_hor.join()
                    if thread_ver != None:
                        thread_ver.join()
                    thread_hor = None
                    thread_ver = None

            # Display FPS
            fps = 1.0 / (time.time() - start_time)
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cx = None
            cy = None

            cv2.imshow("Camera", frame)
            if cv2.waitKey(1) == ord("q"):
                break
