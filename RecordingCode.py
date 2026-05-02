import os
import cv2
import csv
import math
import time
import threading
import zmq          # pyzeromq library
from tobiiglassesctrl import TobiiGlassesController
import pandas as pd
from configparser import ConfigParser
import av
from typing import Optional, Dict, Any

# ================= USER PARAMETERS =================

ipv4_address = "192.168.71.50"


# ==================================================

tobiiglasses = TobiiGlassesController(ipv4_address, video_scene=True)

project_id = tobiiglasses.create_project("continuous_recording")
participant_id = tobiiglasses.create_participant(project_id, "participant_test")
calibration_id = tobiiglasses.create_calibration(project_id, participant_id)

input("Put calibration marker in front of the user, then press ENTER to calibrate")
tobiiglasses.start_calibration(calibration_id)
if not tobiiglasses.wait_until_calibration_is_done(calibration_id):
    print("Calibration failed")
    exit(1)
# ---------------- SOCKET SETUP ---------------

ctx_pub = zmq.Context()
pub = ctx_pub.socket(zmq.PUB)
pub.bind("tcp://127.0.0.1:8998")
print("Socket setup complete")

ctx_sub = zmq.Context()
sub = ctx_sub.socket(zmq.SUB)
sub.setsockopt(zmq.CONFLATE, 1)
sub.connect("tcp://127.0.0.1:8997")

expStatus = 0
expTime = math.nan


# ---------------- PYAV THREAD --------------------
class VideoReaderThread:
    def __init__(self, rtsp_url: str):
        self.rtsp_url = rtsp_url

        self._thread = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._latest_data: Optional[Dict[str, Any]] = None
        self._frame_index = 0
        self._exception = None

    def start(self):
        # start video reader
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        # stop video reader
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def get_latest(self) -> Optional[Dict[str, Any]]:
        # return frame
        with self._lock:
            if self._latest_data is None:
                return None

            # Copy metadata and image so caller doesn't mutate shared state
            return {
                "frame": self._latest_data["frame"].copy(),
                "system_time": self._latest_data["system_time"],
                "pts": self._latest_data["pts"],
                "frame_time": self._latest_data["frame_time"],
                "time_base": self._latest_data["time_base"],
                "frame_index": self._latest_data["frame_index"],
            }

    def get_exception(self):
        
        with self._lock:
            return self._exception

    def _run(self):
        container = None
        try:
            container = av.open(
                self.rtsp_url,
                options={
                    "rtsp_transport": "tcp",
                    "fflags": "nobuffer",
                    "flags": "low_delay",
                    "max_delay": "0",
                },
            )

            video_stream = container.streams.video[0]

            for frame in container.decode(video_stream):
                if self._stop_event.is_set():
                    break

                system_time = time.perf_counter()

                # Convert frame to numpy array in BGR format
                img = frame.to_ndarray(format="bgr24")

                data = {
                    "frame": img,
                    "system_time": system_time,
                    "pts": frame.pts,
                    "frame_time": frame.time,
                    "time_base": float(frame.time_base) if frame.time_base is not None else None,
                    "frame_index": self._frame_index,
                }

                with self._lock:
                    self._latest_data = data
                    self._frame_index += 1

        except Exception as e:
            with self._lock:
                self._exception = e

        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass

# ---------------- CONFIG SETUP ---------------

# ---------------- VIDEO SETUP ----------------
configini = ConfigParser()
configini.read("config.ini")

PARTICIPANT_NAME = configini.get('general', 'subject_name')
DAY = configini.get('general', 'day')

if not os.path.exists("data/" + PARTICIPANT_NAME + "/day" + DAY):
    os.mkdir("data/" + PARTICIPANT_NAME + "/day" + DAY)
OUTPUT_DIR = "data/" + PARTICIPANT_NAME + "/day" + DAY
TIMESTAMP = time.strftime('%Y%m%d%H%M%S', time.localtime())

cap = None
width, height = 1920, 1080
FPS = 25

rtsp_url = f"rtsp://{ipv4_address}:8554/live/scene"
video_thread = VideoReaderThread(rtsp_url)

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out_video = cv2.VideoWriter(
    f"{OUTPUT_DIR}/scene_raw_{TIMESTAMP}.avi",
    fourcc,
    FPS,
    (width, height)
)


csv_file = open(f"{OUTPUT_DIR}/gaze_data_{TIMESTAMP}.csv", "w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow([
        "frame_idx",
        "system_time",
        "gaze_ts",
        "gaze_x",
        "gaze_y",
        "trial_active",
        "systime_PYAV",
        "pts_PYAV",
        "frametime_PYAV",
        "tbase_PYAV",
        "frameidx2_PYAV"
])

tobiiglasses.start_streaming()
video_thread.start()
latest = None
start_time = time.perf_counter()
while latest == None:
    latest = video_thread.get_latest()
    print(latest)

    if time.perf_counter() - start_time > 5:
        raise RuntimeError("No video received within 5 seconds")
    
    time.sleep(0.01)
# ---------------- STATE ----------------

running = True

recording_started = False
trial_active = 0

frame_idx = 0
last_gaze_ts = None
# ---------------- INPUT THREAD ----------------

def input_thread():
    global running, recording_started, trial_active
    print("start = start recording | ENTER = toggle trial | quit = exit")
    while running:
        cmd = input().lower()   # DO NOT strip()
        if cmd == "start" and not recording_started:
            recording_started = True
            print("[RECORDING ON]")

        if cmd == "quit":
            if recording_started:
                print("[RECORDING OFF]")
            running = False
            print("Stopping...")

input_t = threading.Thread(target=input_thread, daemon=False)

input_t.start()

# ---------------- START STREAMING ----------------



# ---------------- MAIN LOOP ----------------
gaze_x = 0
gaze_y = 0
t_ns = time.perf_counter()
trial_data = [0]
stopTime = time.perf_counter()
while running:
    loopTime = time.perf_counter()
    latest = video_thread.get_latest()

    frame = latest["frame"]
    systime = latest["system_time"]
    pts = latest["pts"]
    frametime = latest["frame_time"]
    tbase = latest["time_base"]
    frameidx2 = latest["frame_index"]

    # print(msg)
    if not recording_started:
    #    cv2.imshow("Live Scene", frame)
        # cv2.waitKey(1)
        continue
    frame_idx += 1
    
    gaze_ts = None
    gaze_x = None
    gaze_y = None
    data_gp = tobiiglasses.get_data().get("gp")
    data_pts = tobiiglasses.get_data().get("pts")
    data_vts = tobiiglasses.get_data().get("vts")
    if data_gp:
        ts = data_gp.get("ts")
        gp = data_gp.get("gp")
        if ts != last_gaze_ts and isinstance(gp, (list, tuple)) and len(gp) == 2:
            gaze_ts = ts
            gaze_x = int(gp[0] * width)
            gaze_y = int(gp[1] * height)
            last_gaze_ts = ts
            
    out_video.write(frame)

    # if gaze_x is not None:
    #    cv2.circle(frame, (gaze_x, gaze_y), 40, (0, 0, 255), 4)
    # cv2.imshow("Live Scene", frame)
    
    system_time = time.perf_counter()
    msg = {"type": "CAM", "gazePos": [gaze_x, gaze_y], "t_ns": system_time, "t_glassesinternal": ts}
    pub.send_json(msg)
    csv_writer.writerow([
        frame_idx,
        system_time,
        gaze_ts,
        gaze_x,
        gaze_y,
        trial_active,
        systime,
        pts,
        frametime,
        tbase,
        frameidx2

    ])

    cv2.waitKey(1)
    while time.perf_counter() - loopTime <= 0.04:
        pass
# ---------------- CLEANUP ----------------


running = False
input_t.join()

if cap:
    cap.release()

out_video.release()
csv_file.close()
cv2.destroyAllWindows()

tobiiglasses.stop_streaming()
time.sleep(0.2)
tobiiglasses.close()

print("Recording finished. Files saved.")