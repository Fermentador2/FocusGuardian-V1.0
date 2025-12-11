import time
from collections import deque, Counter
import os
from dotenv import load_dotenv
import cv2
import requests
from ultralytics import YOLO
load_dotenv()
# ===========================================
# CONFIGURACIÓN TELEGRAM
# ===========================================
# Pon aquí el token que te dio BotFather para FocusGuardian_bot
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = int(os.getenv("TELEGRAM_CHAT_ID", "0"))




def send_telegram(msg: str):
    """
    Envía un mensaje de texto a tu Telegram usando tu bot.
    """
    if not TELEGRAM_TOKEN or TELEGRAM_CHAT_ID == 0:
        print("[Telegram] Token o chat_id no configurados, no se envía:", msg)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    data = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": msg
    }
    try:
        r = requests.post(url, data=data, timeout=5)
        print("[Telegram] Enviado:", msg, "| HTTP", r.status_code)
    except Exception as e:
        print("[Telegram] Error al enviar:", e)


# ===========================================
# PITIDO LOCAL (PC)
# ===========================================
try:
    import winsound

    def beep_alert():
        winsound.Beep(1000, 700)  # 1000 Hz, 0.7 segundos

except ImportError:
    def beep_alert():
        print("[BEEP] (winsound no disponible en este sistema)")


# ===========================================
# CONFIGURACIÓN YOLO
# ===========================================
MODEL_PATH = "yolo11s.pt"   # ajusta si tu modelo está en otra ruta
CONF_THRESHOLD = 0.4        # confianza mínima de detección

model = YOLO(MODEL_PATH)

PERSON_CLASSES = {"person"}

PHONE_CLASSES = {
    "cell phone",
    "laptop",
    "remote",
    "tv",
    "keyboard",
    "mouse",
}


def label_is_person(label: str) -> bool:
    return label in PERSON_CLASSES


def label_is_phone(label: str) -> bool:
    return label in PHONE_CLASSES


# ===========================================
# ESTADOS DEL SISTEMA
# ===========================================
STATE_PRESENT = "present"   # persona en la mesa sin móvil
STATE_PHONE = "phone"       # persona con móvil / dispositivo
STATE_AWAY = "away"         # persona ausente

# Filtro temporal de estados (suaviza cambios)
STATE_HISTORY_LEN = 5


# ===========================================
# TIEMPOS OBJETIVO (prototipo)
# ===========================================
# Para pruebas rápidas, usa segundos pequeños.
# Cuando funcione, cambia a minutos: 5*60, 10*60, 20*60
PHONE_WARN = 5 * 60        # 20 s con móvil -> alerta (luego 5*60)
AWAY_WARN_1 = 10 * 60     # 30 s ausente    -> alerta 1 (luego 10*60)
AWAY_WARN_2 = 20 * 60       # 40 s ausente    -> alerta 2 (luego 20*60)

# ===========================================
# VARIABLES DE ESTADO Y TIEMPOS
# ===========================================
current_state = STATE_AWAY
last_state = STATE_AWAY

state_history = deque(maxlen=STATE_HISTORY_LEN)

phone_time = 0.0   # tiempo seguido con móvil
desk_time = 0.0    # tiempo seguido en la mesa sin móvil
away_time = 0.0    # tiempo seguido ausente

# Para resumen de sesión (acumulados totales)
total_phone_time = 0.0
total_desk_time = 0.0
total_away_time = 0.0

# Flags de alertas para no repetirlas
phone_alert_sent = False
away10_alert_sent = False
away20_alert_sent = False

last_time = time.time()


# ===========================================
# CÁMARA
# ===========================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error abriendo cámara")
    exit()

print("focus_monitor_alerts iniciado. Pulsa 'q' para salir.")


while True:
    ret, frame = cap.read()
    if not ret:
        print("Error leyendo frame de la cámara.")
        break

    now = time.time()
    dt = now - last_time
    last_time = now

    # ---------------------------------------
    # DETECCIÓN CON YOLO
    # ---------------------------------------
    results = model(frame, stream=True)

    person_detected = False
    phone_detected = False

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            if conf < CONF_THRESHOLD:
                continue

            # DEBUG opcional:
            # print(f"Veo: {label} ({conf:.2f})")

            if label_is_person(label):
                person_detected = True
            if label_is_phone(label):
                phone_detected = True

    # ---------------------------------------
    # ESTADO BRUTO (sin filtrar)
    # ---------------------------------------
    if person_detected and phone_detected:
        state_raw = STATE_PHONE
    elif person_detected and not phone_detected:
        state_raw = STATE_PRESENT
    else:
        state_raw = STATE_AWAY

    # Guardamos en historial y sacamos estado estable (modo votación)
    state_history.append(state_raw)
    stable_state = Counter(state_history).most_common(1)[0][0]
    current_state = stable_state

    # ---------------------------------------
    # ACTUALIZAR TIEMPOS
    # ---------------------------------------
    if current_state == STATE_PHONE:
        phone_time += dt
        total_phone_time += dt
        desk_time = 0
        away_time = 0
    elif current_state == STATE_PRESENT:
        desk_time += dt
        total_desk_time += dt
        phone_time = 0
        away_time = 0
    elif current_state == STATE_AWAY:
        away_time += dt
        total_away_time += dt
        phone_time = 0
        desk_time = 0

    # Si el estado cambia, reseteamos flags de ciertas alertas
    if current_state != last_state:
        print(f"[Estado] {last_state} -> {current_state}")
        last_state = current_state

        if current_state != STATE_PHONE:
            phone_alert_sent = False  # al dejar móvil, se puede volver a avisar
        if current_state != STATE_AWAY:
            away10_alert_sent = False
            away20_alert_sent = False

    # ---------------------------------------
    # ALERTAS
    # ---------------------------------------
    # 1) Uso prolongado del móvil
    if current_state == STATE_PHONE and phone_time >= PHONE_WARN and not phone_alert_sent:
        print(f"[ALERTA] Llevas {int(phone_time)} s con el móvil.")
        beep_alert()
        send_telegram("⚠️ FocusGuardian: se está usando el móvil durante demasiado tiempo.")
        phone_alert_sent = True

    # 2) Ausente 1 (10 min en versión real)
    if current_state == STATE_AWAY and away_time >= AWAY_WARN_1 and not away10_alert_sent:
        print(f"[ALERTA] Llevas {int(away_time)} s ausente (nivel 1).")
        beep_alert()
        send_telegram("⚠️ FocusGuardian: la persona lleva un tiempo ausente de la mesa de estudio.")
        away10_alert_sent = True

    # 3) Ausente 2 (20 min en versión real)
    if current_state == STATE_AWAY and away_time >= AWAY_WARN_2 and not away20_alert_sent:
        print(f"[ALERTA] Llevas {int(away_time)} s ausente (nivel 2).")
        beep_alert()
        send_telegram("🚨 FocusGuardian: ausencia prolongada detectada. Revisa la sesión.")
        away20_alert_sent = True

    # ---------------------------------------
    # VISUALIZACIÓN
    # ---------------------------------------
    for r in results:
        frame = r.plot()

    state_text = f"Estado: {current_state.upper()}"
    times_text = (
    f"Desk total: {int(total_desk_time)}s  "
    f"Phone total: {int(total_phone_time)}s  "
    f"Away total: {int(total_away_time)}s"
)

    

    cv2.putText(frame, state_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, times_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Focus Monitor Alerts", frame)

    # Salir con 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ===========================================
# FIN DE SESIÓN
# ===========================================
cap.release()
cv2.destroyAllWindows()

resumen = (
    "✅ Sesión FocusGuardian finalizada.\n"
    f"Tiempo total en mesa (sin móvil): {int(total_desk_time)} s\n"
    f"Tiempo total usando móvil:        {int(total_phone_time)} s\n"
    f"Tiempo total ausente:             {int(total_away_time)} s\n"
)

print(resumen)
send_telegram(resumen)
