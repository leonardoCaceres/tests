import time
import cv2


class Serial_haar_cascade:
    def __init__(self, controll):
        self.forward = controll.forward
        self.backwards = controll.backwards
        self.name = "serial_haar_cascade"

    def get_name(self) -> str:
        return self.name

    def _get_middle(self, x, y, x1, y1):
        return int((x + x1) / 2), int((y + y1) / 2)

    def loop(self, cam, center_x, center_y):
        forward = self.forward
        backwards = self.backwards

        detec = cv2.CascadeClassifier("serial_haar_cascade/haarcascade_frontalface_default.xml")
        odd = True
        cx = 0
        cy = 0
        while True:
            ret, frame = cam.read()
            start_time = time.time()

            if odd:
                cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                face = detec.detectMultiScale(cinza, 1.3, 3)
                i = 0
                for x, y, larg, alt in face:  # Desenhar o retângulo
                    cv2.rectangle(frame, (x, y), (x + larg, y + alt), (0, 255, 0), 3)
                    cx, cy = self._get_middle(x, y, x + larg, y + alt)

                if abs(cx - center_x) > 60:
                    ###ON THE RIGHT OF THE CENTER
                    if cx < center_x:
                        forward("hor")
                    ###ON THE LEFT OF THE CENTER
                    else:
                        backwards("hor")

                if abs(cy - center_y) > 40:
                    ###ON THE TOP OF THE CENTER
                    if cy < center_y:
                        backwards("ver")
                    ###ON THE BELOW OF THE CENTER
                    else:
                        forward("ver")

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
                cv2.imshow("Camera", frame)
                if cv2.waitKey(1) == ord("q"):
                    break
            odd = not odd