# -*- coding: utf-8 -*-
"""
Telegram bot Pejo Avalanche ML:
- Previsione OGGI automatica dopo la pubblicazione del rilievo 1PEI
- Controllo MeteoTrentino ogni 5 minuti, solo tra le 07:00 e le 12:00
- Un solo avvio automatico al giorno
- Pulsante manuale per Simulazione DOMANI
"""

import os
import sys
import time
import json
import subprocess
import requests
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime, time as datetime_time
from dotenv import load_dotenv


# ======================================================
# PERCORSI E CONFIGURAZIONE
# ======================================================

SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(SCRIPT_DIR)

load_dotenv(SCRIPT_DIR / ".env")

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
CHAT_ID_2 = os.getenv("TELEGRAM_CHAT_ID_2")

ALLOWED_CHAT_IDS = {
    str(chat_id)
    for chat_id in (CHAT_ID, CHAT_ID_2)
    if chat_id
}

if not TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN mancante nel file .env")

if not ALLOWED_CHAT_IDS:
    raise RuntimeError("Nessun TELEGRAM_CHAT_ID configurato nel file .env")

METEO_URL = (
    "http://dati.meteotrentino.it/"
    "service.asmx/tuttiUltimiRilieviNeve"
)
MONITORED_STATION = "1PEI"

CHECK_INTERVAL_SECONDS = 300  # 5 minuti
AUTO_START = datetime_time(7, 0)
AUTO_END = datetime_time(12, 0)

STATE_FILE = SCRIPT_DIR / "auto_forecast_state.json"

# Processo di previsione automatica attualmente in esecuzione
AUTO_PROCESS = None
AUTO_PROCESS_DATE = None
LAST_METEO_CHECK = 0.0


# ======================================================
# TELEGRAM
# ======================================================

def send_telegram_message(message, chat_id):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    payload = {
        "chat_id": str(chat_id),
        "text": message,
        "parse_mode": "Markdown"
    }
    response = requests.post(url, data=payload, timeout=15)
    response.raise_for_status()
    result = response.json()
    if not result.get("ok"):
        raise RuntimeError(f"Telegram sendMessage: {result}")


def send_to_all_users(message):
    for recipient in ALLOWED_CHAT_IDS:
        try:
            send_telegram_message(message, recipient)
        except Exception as exc:
            print(f"[Telegram] Invio fallito a {recipient}: {exc}")


def send_forecast_button(chat_id):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    payload = {
        "chat_id": str(chat_id),
        "text": (
            "🤖 *Pejo Avalanche ML*\n\n"
            "La previsione OGGI viene elaborata automaticamente "
            "dopo la pubblicazione del nuovo rilievo MeteoTrentino "
            "della stazione 1PEI (controllo 07:00–12:00).\n\n"
            "Per avviare una simulazione manuale:"
        ),
        "reply_markup": {
            "inline_keyboard": [[
                {
                    "text": "🟢 Simulazione DOMANI",
                    "callback_data": "start_forecast"
                }
            ]]
        },
        "parse_mode": "Markdown"
    }
    response = requests.post(url, json=payload, timeout=15)
    response.raise_for_status()


def handle_updates(offset=None):
    url = f"https://api.telegram.org/bot{TOKEN}/getUpdates"
    params = {"timeout": 15}
    if offset is not None:
        params["offset"] = offset

    try:
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()
        result = response.json()
    except Exception as exc:
        print("[Telegram] Errore getUpdates:", exc)
        return []

    if not result.get("ok"):
        return []
    return result.get("result", [])


# ======================================================
# LETTURA RILIEVO METEOTRENTINO
# ======================================================

def parse_observation_datetime(data_mis, ora_db):
    """Combina dataMis e oraDB del servizio MeteoTrentino."""
    observation_date = datetime.strptime(
        data_mis.strip(), "%d/%m/%Y %H:%M:%S"
    ).date()

    raw_time = str(ora_db).strip()

    if ":" in raw_time:
        hour, minute = raw_time.split(":", 1)
    else:
        raw_time = raw_time.zfill(4)
        hour, minute = raw_time[:-2], raw_time[-2:]

    return datetime.combine(
        observation_date,
        datetime_time(int(hour), int(minute))
    )


def get_latest_1pei():
    response = requests.get(METEO_URL, timeout=30)
    response.raise_for_status()

    root = ET.fromstring(response.content)
    records = []

    for node in root.iter():
        if node.tag.split("}")[-1] != "rilievo_neve":
            continue

        values = {
            child.tag.split("}")[-1]: (child.text or "").strip()
            for child in node
        }

        if values.get("codStaz") != MONITORED_STATION:
            continue

        try:
            observation_dt = parse_observation_datetime(
                values["dataMis"],
                values["oraDB"]
            )
        except (KeyError, ValueError, TypeError) as exc:
            print("[MeteoTrentino] Rilievo ignorato: data/ora non valida:", exc)
            continue

        values["_datetime"] = observation_dt
        records.append(values)

    if not records:
        return None

    records.sort(key=lambda item: item["_datetime"], reverse=True)
    return records[0]


# ======================================================
# STATO: UNA SOLA PREVISIONE AUTOMATICA AL GIORNO
# ======================================================
def log_auto(message):
    timestamp = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    print(f"[AUTO] [{timestamp}] {message}")

def load_auto_state():
    if not STATE_FILE.exists():
        return {}

    try:
        with STATE_FILE.open("r", encoding="utf-8") as file:
            state = json.load(file)
        if not isinstance(state, dict):
            raise ValueError("Il file di stato non contiene un oggetto JSON.")
        return state
    except Exception as exc:
        # Non azzeriamo silenziosamente uno stato illeggibile:
        # potremmo avviare una previsione duplicata.
        raise RuntimeError(
            f"Impossibile leggere {STATE_FILE.name}: {exc}"
        ) from exc


def save_auto_state(state):
    temporary_file = STATE_FILE.with_suffix(".tmp")
    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(state, file, indent=2, ensure_ascii=False)
    os.replace(temporary_file, STATE_FILE)


# ======================================================
# AVVIO PREVISIONE AUTOMATICA OGGI
# ======================================================

def start_automatic_forecast(record):
    global AUTO_PROCESS, AUTO_PROCESS_DATE

    today = datetime.now().date()
    today_key = today.isoformat()

    if record["_datetime"].date() != today:
        return

    state = load_auto_state()
    if state.get("last_attempt_date") == today_key:
        return

    record_id = record["_datetime"].isoformat(timespec="minutes")

    send_to_all_users(
        "🟢 *Nuovo rilievo MeteoTrentino disponibile per 1PEI.*\n"
        f"Rilievo: {record['_datetime'].strftime('%d/%m/%Y %H:%M')}\n"
        "Avvio automatico della previsione OGGI."
    )

    env = os.environ.copy()

    # Il processo figlio userà telegrambot.py per inviare
    # messaggi e grafici a entrambi gli utenti.
    recipients = ",".join(sorted(ALLOWED_CHAT_IDS))
    env["TELEGRAM_CHAT_IDS"] = recipients
    env["TELEGRAM_CHAT_ID"] = next(iter(sorted(ALLOWED_CHAT_IDS)))

    try:
        process = subprocess.Popen(
            [
                sys.executable,
                str(SCRIPT_DIR / "main_forecast_2buttons_waterfall.py"),
                "today"
            ],
            cwd=str(SCRIPT_DIR),
            env=env
        )

        # Registriamo l'avvio per impedire duplicati nella stessa giornata.
        state["last_attempt_date"] = today_key
        state["last_record_id"] = record_id
        state["last_attempt_time"] = datetime.now().isoformat(timespec="seconds")
        save_auto_state(state)

        AUTO_PROCESS = process
        AUTO_PROCESS_DATE = today_key

        log_auto("Avviata previsione {today_key}; "
            f"rilievo {record_id}; PID {process.pid}")
        #print(
        #    f"[AUTO] Avviata previsione {today_key}; "
        #    f"rilievo {record_id}; PID {process.pid}"
        #)

    except Exception as exc:
        send_to_all_users(
            f"❌ *Errore nell'avvio della previsione automatica:*\n{exc}"
        )
        print("[AUTO] Errore avvio:", exc)
        log_auto("Errore avvio:", exc)


def check_automatic_forecast():
    global LAST_METEO_CHECK, AUTO_PROCESS, AUTO_PROCESS_DATE

    now = datetime.now()

    # Controlla l'esito del processo automatico se è ancora tracciato.
    if AUTO_PROCESS is not None:
        return_code = AUTO_PROCESS.poll()

        if return_code is not None:
            if return_code != 0:
                send_to_all_users(
                    "❌ La previsione automatica OGGI è terminata "
                    f"con errore (codice {return_code})."
                )
                #print(f"[AUTO] Processo terminato con codice {return_code}.")
                log_auto("Processo terminato con codice {return_code}.")
                
            else:
                #print("[AUTO] Processo previsione terminato correttamente.")
                log_auto("Processo previsione terminato correttamente.")

            AUTO_PROCESS = None
            AUTO_PROCESS_DATE = None

    # La ricerca dei nuovi rilievi è limitata alla fascia 07:00–11:00.
    if not (AUTO_START <= now.time() <= AUTO_END):
        return

    # Interrogazione ogni 5 minuti.
    if time.monotonic() - LAST_METEO_CHECK < CHECK_INTERVAL_SECONDS:
        return

    LAST_METEO_CHECK = time.monotonic()

    try:
        record = get_latest_1pei()

        if record is None:
            print("[MeteoTrentino] Nessun rilievo 1PEI trovato.")
            return

        record_dt = record["_datetime"]
        print(
            f"[MeteoTrentino] Ultimo rilievo 1PEI: "
            f"{record_dt.strftime('%d/%m/%Y %H:%M')}"
        )

        # Deve essere un rilievo pubblicato nella giornata corrente.
        if record_dt.date() != now.date():
            #print("[AUTO] Rilievo non ancora disponibile per oggi.")
            log_auto("Rilievo non ancora disponibile per oggi.")
            return

        state = load_auto_state()
        if state.get("last_attempt_date") == now.date().isoformat():
            #print("[AUTO] Previsione di oggi già avviata.")
            log_auto("Previsione di oggi già avviata.")
            return

        # Evita sovrapposizioni con un'altra previsione automatica.
        if AUTO_PROCESS is not None:
            #print("[AUTO] È già in corso una previsione automatica.")
            log_auto("È già in corso una previsione automatica.")
            return

        start_automatic_forecast(record)

    except Exception as exc:
        print("[MeteoTrentino] Errore durante il controllo:", exc)
        # Non inviamo un messaggio ogni 5 minuti per evitare spam.
        # L'errore resta visibile nella console.


# ======================================================
# SIMULAZIONE MANUALE DOMANI
# ======================================================

user_state = {}

PARAM_FLOW = [
    ("Ta_forecast", float, "🌡️ Inserisci la temperatura aria prevista(°C, es: 0)"),
    ("Tmin_forecast", float, "🌡️ Inserisci temperatura minima prevista (°C, es: -3)"),
    ("Tmax_forecast", float, "🌡️ Inserisci temperatura aria prevista (°C, es: 7)"),
    ("HN_forecast", float, "❄️ Inserisci la neve fresca prevista (cm, es: 20)"),
    (
        "nightclouds_forecast",
        str,
        "🌙 Inserisci la nuvolosità notturna "
        "(sereno / poco nuvoloso / nuvoloso)"
    ),
]

VALID_NIGHTCLOUDS = {"sereno", "poco nuvoloso", "nuvoloso"}


def run_main_forecast(forecast_params, chat_id):
    try:
        send_telegram_message(
            "🟢 Avvio simulazione DOMANI...",
            chat_id
        )

        env = os.environ.copy()
        for key, value in forecast_params.items():
            env[key] = str(value)

        # La simulazione manuale invia il risultato solo a chi l'ha richiesta.
        env["TELEGRAM_CHAT_ID"] = str(chat_id)
        env["TELEGRAM_CHAT_IDS"] = str(chat_id)

        subprocess.Popen(
            [
                sys.executable,
                str(SCRIPT_DIR / "main_forecast_2buttons_waterfall.py"),
                "full"
            ],
            cwd=str(SCRIPT_DIR),
            env=env
        )

    except Exception as exc:
        send_telegram_message(
            f"❌ Errore nell'avvio della simulazione: {exc}",
            chat_id
        )


# ======================================================
# GESTIONE MESSAGGI E LOOP PRINCIPALE
# ======================================================

def main():
    last_update_id = None

    for chat_id in ALLOWED_CHAT_IDS:
        try:
            send_forecast_button(chat_id)
        except Exception as exc:
            print(f"[Telegram] Impossibile inviare pulsante a {chat_id}: {exc}")

    print("[BOT] Bot avviato.")
    print("[BOT] Controllo automatico 1PEI ogni 5 minuti, fascia 07:00–12:00.")

    while True:
        check_automatic_forecast()

        updates = handle_updates(
            offset=(last_update_id + 1) if last_update_id is not None else None
        )

        for update in updates:
            last_update_id = update["update_id"]

            # ---------------- CALLBACK ----------------
            if "callback_query" in update:
                callback = update["callback_query"]
                chat_id = callback["message"]["chat"]["id"]
                callback_data = callback.get("data", "")

                if str(chat_id) not in ALLOWED_CHAT_IDS:
                    continue

                try:
                    requests.post(
                        f"https://api.telegram.org/bot{TOKEN}/answerCallbackQuery",
                        data={"callback_query_id": callback["id"]},
                        timeout=10
                    )
                except requests.RequestException:
                    pass

                if callback_data == "start_forecast":
                    user_state[chat_id] = {"step": 0, "values": {}}
                    send_telegram_message(PARAM_FLOW[0][2], chat_id)

                continue

            # ---------------- MESSAGGI ----------------
            if "message" not in update:
                continue

            message = update["message"]
            chat_id = message["chat"]["id"]
            message_text = message.get("text", "").strip()

            if str(chat_id) not in ALLOWED_CHAT_IDS:
                continue

            if message_text.lower() == "/cancel":
                user_state.pop(chat_id, None)
                send_telegram_message("❌ Operazione annullata.", chat_id)
                continue

            if chat_id not in user_state:
                continue

            state = user_state[chat_id]
            step = state["step"]
            key, cast, prompt = PARAM_FLOW[step]

            try:
                value = cast(message_text)

                Tmin = state["values"].get("Tmin_forecast")
                Tmax = state["values"].get("Tmax_forecast")
                Ta = state["values"].get("Ta_forecast")

                if key == "Ta_forecast":
                    if Tmin is not None and value < Tmin:
                        send_telegram_message(
                            f"⚠️ Ta_forecast ({value}) < Tmin_forecast ({Tmin}). Riprova.",
                            chat_id
                        )
                        continue
                    if Tmax is not None and value > Tmax:
                        send_telegram_message(
                            f"⚠️ Ta_forecast ({value}) > Tmax_forecast ({Tmax}). Riprova.",
                            chat_id
                        )
                        continue

                if key == "Tmin_forecast":
                    if Tmax is not None and value > Tmax:
                        send_telegram_message(
                            f"⚠️ Tmin_forecast ({value}) > Tmax_forecast ({Tmax}). Riprova.",
                            chat_id
                        )
                        continue
                    if Ta is not None and value > Ta:
                        send_telegram_message(
                            f"⚠️ Tmin_forecast ({value}) > Ta_forecast ({Ta}). Riprova.",
                            chat_id
                        )
                        continue

                if key == "Tmax_forecast":
                    if Tmin is not None and value < Tmin:
                        send_telegram_message(
                            f"⚠️ Tmax_forecast ({value}) < Tmin_forecast ({Tmin}). Riprova.",
                            chat_id
                        )
                        continue
                    if Ta is not None and value < Ta:
                        send_telegram_message(
                            f"⚠️ Tmax_forecast ({value}) < Ta_forecast ({Ta}). Riprova.",
                            chat_id
                        )
                        continue

                if key == "nightclouds_forecast":
                    value = value.replace("_", " ").lower()
                    if value not in VALID_NIGHTCLOUDS:
                        send_telegram_message(
                            "⚠️ Valore non valido. Scrivi: "
                            "sereno / poco nuvoloso / nuvoloso",
                            chat_id
                        )
                        continue

                state["values"][key] = value
                state["step"] += 1

                if state["step"] < len(PARAM_FLOW):
                    send_telegram_message(
                        PARAM_FLOW[state["step"]][2],
                        chat_id
                    )
                else:
                    summary = "*📋 Parametri simulazione inseriti:*\n"
                    for param, param_value in state["values"].items():
                        summary += f"- *{param}*: {param_value}\n"

                    send_telegram_message(summary, chat_id)
                    run_main_forecast(state["values"], chat_id)
                    del user_state[chat_id]

            except ValueError:
                send_telegram_message(
                    "⚠️ Valore non valido, riprova.",
                    chat_id
                )

        time.sleep(1)


if __name__ == "__main__":
    main()
