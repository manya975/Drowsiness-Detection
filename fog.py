import cv2
import numpy as np
import mediapipe as mp
import pyttsx3
import time
import requests
import streamlit as st
from collections import deque
from plyer import notification
import threading
import warnings
warnings.filterwarnings("ignore")

ESP8266_IP = "192.168.137.233"
ESP8266_URL = f"http://{ESP8266_IP}"

def send_to_esp8266(status):
    """Send status to ESP8266 - non-blocking best effort"""
    try:
        if status == "SAFE":
            requests.get(f"{ESP8266_URL}/safe", timeout=1)
        elif status == "WARNING":
            requests.get(f"{ESP8266_URL}/warning", timeout=1)
        elif status == "ALERT":
            requests.get(f"{ESP8266_URL}/alert", timeout=1)
    except:
        pass

st.set_page_config(page_title="Driver Drowsiness Detection + Forecasting", layout="wide")
st.markdown("""
    <style>
    .status-safe { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); color: white; padding: 20px; border-radius: 10px; text-align: center; font-size: 20px; font-weight: bold; }
    .status-danger { background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); color: white; padding: 20px; border-radius: 10px; text-align: center; font-size: 20px; font-weight: bold; animation: pulse 1s infinite; }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.7; } }
    </style>
""", unsafe_allow_html=True)

st.title("🚗 Driver Drowsiness Detection + EAR Forecasting (Fog/Edge)")
st.markdown("Real-time EAR extraction at edge (camera) — lightweight forecasting at fog (PC).")

col1, col2 = st.columns(2)
with col1:
    st.info(f"🌐 ESP8266 IP: {ESP8266_IP}")
with col2:
    st.success("🔗 Hardware (UI) Connected")

engine = pyttsx3.init()
engine.setProperty('rate', 150)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def eye_aspect_ratio(landmarks, eye_indices):
    p1 = np.array([landmarks[eye_indices[0]].x, landmarks[eye_indices[0]].y])
    p2 = np.array([landmarks[eye_indices[1]].x, landmarks[eye_indices[1]].y])
    p3 = np.array([landmarks[eye_indices[2]].x, landmarks[eye_indices[2]].y])
    p4 = np.array([landmarks[eye_indices[3]].x, landmarks[eye_indices[3]].y])
    p5 = np.array([landmarks[eye_indices[4]].x, landmarks[eye_indices[4]].y])
    p6 = np.array([landmarks[eye_indices[5]].x, landmarks[eye_indices[5]].y])
    vertical1 = np.linalg.norm(p2 - p6)
    vertical2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return 0.3
    return (vertical1 + vertical2) / (2.0 * horizontal)

WINDOW_SIZE = 10  
EAR_BUFFER_MAXLEN = 200

video_placeholder = st.empty()
status_placeholder = st.empty()
metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
with metrics_col1:
    ear_metric = st.empty()
with metrics_col2:
    frames_metric = st.empty()
with metrics_col3:
    hardware_status = st.empty()

st.sidebar.header("⚙️ Settings & Forecasting")
ear_threshold = st.sidebar.slider("EAR Threshold (calibration may override)", 0.12, 0.35, 0.21, 0.01)
alert_frames = st.sidebar.slider("Alert Trigger (frames)", 3, 40, 12, 1)
enable_audio = st.sidebar.checkbox("🔊 Audio Alerts", value=True)

enable_forecasting = st.sidebar.checkbox("🔮 Enable Forecasting (fog)", value=True)
forecast_method = st.sidebar.selectbox("Method", ["Exponential Smoothing", "Moving Average"])
alpha = st.sidebar.slider("Smoothing alpha (for Exp. Smoothing)", 0.05, 0.95, 0.6, 0.05)
ma_window = st.sidebar.slider("Moving Average window (frames)", 3, 30, 10, 1)
st.sidebar.markdown("Forecast uses recent EARs from edge camera (fog computation).")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    st.error(" Cannot access webcam! Make sure camera is free and accessible.")
    st.stop()

CLOSED_FRAMES = 0           
ALERT_TRIGGERED = False
ear_data = deque(maxlen=EAR_BUFFER_MAXLEN)  
predicted_ear = None
pred_frames = 0             
def notify_and_speak():
    try:
        notification.notify(title=" Drowsiness Detected", message="Wake up! Drowsiness detected!", app_name="Eye State Detector", timeout=5)
    except:
        pass
    try:
        engine.say("Wake up! Drowsiness detected!")
        engine.runAndWait()
    except:
        pass

with st.spinner("🔵 Calibrating... Keep eyes OPEN for 5 seconds"):
    start_time = time.time()
    open_ear_samples = []
    progress_bar = st.progress(0)
    while time.time() - start_time < 5:
        ret, frame = cap.read()
        if not ret:
            continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(frame_rgb)
        if res.multi_face_landmarks:
            for fl in res.multi_face_landmarks:
                lm = fl.landmark
                left_ear = eye_aspect_ratio(lm, LEFT_EYE)
                right_ear = eye_aspect_ratio(lm, RIGHT_EYE)
                open_ear_samples.append((left_ear + right_ear) / 2.0)
        progress = min((time.time() - start_time) / 5.0, 1.0)
        progress_bar.progress(progress)
    progress_bar.empty()
    if len(open_ear_samples) > 8:
        calibrated_ear = float(np.mean(open_ear_samples))
        ear_threshold = calibrated_ear * 0.70
        st.success(f" Calibration complete. EAR threshold set to {ear_threshold:.3f}")
    else:
        st.warning(" Calibration insufficient. Using sidebar EAR threshold.")

send_to_esp8266("SAFE")
st.success(" System Active - Monitoring + Forecasting started")

frame_count = 0
last_status = "SAFE"

def exponential_smoothing(buffer_list, alpha_value=0.6):
    """Simple exponential smoothing forecast (returns smoothed value as next-step prediction)."""
    if not buffer_list:
        return None
    s = buffer_list[-1]
    seq = buffer_list[-WINDOW_SIZE:]
    for val in seq[::-1]: 
        s = alpha_value * val + (1 - alpha_value) * s
    return float(s)

def moving_average_forecast(buffer_list, window):
    """Simple moving average forecast (mean of last `window` items)."""
    if not buffer_list:
        return None
    seq = buffer_list[-window:]
    if len(seq) == 0:
        return None
    return float(np.mean(seq))

while True:
    ret, frame = cap.read()
    if not ret:
        st.error("❌ Webcam disconnected!")
        break

    frame_count += 1
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape

    result = face_mesh.process(frame_rgb)

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            landmarks = face_landmarks.landmark
            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
            ear = float((left_ear + right_ear) / 2.0)

            ear_data.append(ear)

            for eye_indices in [LEFT_EYE, RIGHT_EYE]:
                for idx in eye_indices:
                    x = int(landmarks[idx].x * w)
                    y = int(landmarks[idx].y * h)
                    cv2.circle(frame_rgb, (x, y), 2, (0, 255, 0), -1)

            predicted = None
            if enable_forecasting:
                buffer_list = list(ear_data)
                if forecast_method == "Exponential Smoothing":
                    predicted = exponential_smoothing(buffer_list, alpha_value=alpha)
                else:
                    win = max(1, min(ma_window, len(buffer_list)))
                    predicted = moving_average_forecast(buffer_list, win)

            predicted_ear = predicted  
            if predicted_ear is not None:
                st.sidebar.metric("Predicted EAR (next)", f"{predicted_ear:.3f}")
            else:
                st.sidebar.metric("Predicted EAR (next)", "---")

           
            predicted_close = (predicted_ear is not None and predicted_ear < ear_threshold)
            observed_close = (ear < ear_threshold)

            if predicted_close:
                pred_frames += 1
            else:
                pred_frames = 0

            if observed_close:
                CLOSED_FRAMES += 1
            else:
                CLOSED_FRAMES = 0

            display_closed = max(CLOSED_FRAMES, pred_frames)

            status_color = (0, 255, 0) if (ear >= ear_threshold) else (0, 0, 255)
            status_text = "EYES OPEN ✓" if (ear >= ear_threshold) else "EYES CLOSED ✗"

            cv2.rectangle(frame_rgb, (10, 10), (340, 140), (0, 0, 0), -1)
            cv2.rectangle(frame_rgb, (10, 10), (340, 140), status_color, 3)
            cv2.putText(frame_rgb, status_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(frame_rgb, f"EAR: {ear:.3f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.putText(frame_rgb, f"Pred EAR: {predicted_ear:.3f}" if predicted_ear is not None else "Pred EAR: ---", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.putText(frame_rgb, f"Frames: {display_closed}/{alert_frames}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            ear_metric.metric("👁️ EAR (observed)", f"{ear:.3f}")
            frames_metric.metric("⏱️ Closed Frames", f"{display_closed}/{alert_frames}")
            hardware_status.text(f"Forecasting: {'ON' if enable_forecasting else 'OFF'} | Method: {forecast_method}")

            current_status = "SAFE"
            if display_closed > alert_frames:
                current_status = "ALERT"
                threading.Thread(target=notify_and_speak, daemon=True).start()

                try:
                    import winsound
                    threading.Thread(target=lambda: winsound.Beep(1000, 700), daemon=True).start()
                except:
                    pass

                status_placeholder.markdown('<div class="status-danger">🚨 DROWSINESS ALERT! 🚨</div>', unsafe_allow_html=True)
                hardware_status.markdown("🔴 ESP8266: RED FLASHING")
                if not ALERT_TRIGGERED:
                    ALERT_TRIGGERED = True
            else:
                current_status = "SAFE"
                ALERT_TRIGGERED = False
                status_placeholder.markdown('<div class="status-safe">✅ SAFE - Eyes Open</div>', unsafe_allow_html=True)
                hardware_status.markdown("🟢 ESP8266: GREEN")

            if current_status != last_status:
                send_to_esp8266(current_status)
                last_status = current_status

    else:
        cv2.putText(frame_rgb, "NO FACE DETECTED", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
        status_placeholder.info("👤 No face detected")
        hardware_status.info("⚪ ESP8266: Waiting...")

    video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

cap.release()
