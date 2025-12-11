import requests

TELEGRAM_TOKEN = "8489122458:AAEaQtlPjh22XciRN3z3kkxPYbcFoz66bi4"
TELEGRAM_CHAT_ID = 7888687690  # sin comillas, es un número

def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    data = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": msg
    }
    try:
        r = requests.post(url, data=data, timeout=5)
        print("Estado HTTP:", r.status_code)
        print("Respuesta:", r.text)
    except Exception as e:
        print("Error enviando Telegram:", e)

if __name__ == "__main__":
    send_telegram("Prueba de FocusGuardian: si lees esto, Telegram funciona.")
