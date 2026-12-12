# -*- coding: utf-8 -*-
"""
Created on Sun Nov  9 17:23:40 2025

@author: Christian
"""
# -*- coding: utf-8 -*-
"""
Created on Sun Nov  9 17:16:27 2025

@author: Christian
"""

# ---user function----


# carica .env se presente (solo per sviluppo)


import streamlit as st
import pandas as pd
import requests
import xml.etree.ElementTree as ET
import csv
import os
import hashlib
from datetime import datetime
import numpy as np
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import zscore
import seaborn as sns
import joblib
import json
import shap
from pathlib import Path
from io import BytesIO
import matplotlib.pyplot as plt
import shap
import transform
import getxml
import convert
import subprocess
from dotenv import load_dotenv
load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Se TELEGRAM_CHAT_IDS è definito, usa tutti i destinatari.
# Altrimenti mantiene il comportamento precedente.
CHAT_IDS = [
    chat.strip()
    for chat in os.getenv("TELEGRAM_CHAT_IDS", CHAT_ID or "").split(",")
    if chat.strip()
]

if not TOKEN or not CHAT_IDS:
    raise RuntimeError(
        "TELEGRAM_BOT_TOKEN e TELEGRAM_CHAT_ID devono essere impostati"
    )


def send_telegram_message(message):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"

    for chat_id in CHAT_IDS:
        payload = {
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "Markdown"
        }

        response = requests.post(url, data=payload, timeout=15)
        response.raise_for_status()


def send_telegram_image(image_bytes):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"

    for chat_id in CHAT_IDS:
        image_bytes.seek(0)

        files = {"photo": image_bytes}
        data = {"chat_id": chat_id}

        response = requests.post(
            url,
            files=files,
            data=data,
            timeout=30
        )
        response.raise_for_status()



def handle_updates():
    url = f"https://api.telegram.org/bot{TOKEN}/getUpdates"
    response = requests.get(url).json()
    return response["result"]


def main_bot():
    updates = handle_updates()
    for update in updates:
        if "message" in update:
            chat_id = update["message"]["chat"]["id"]
            text = update["message"].get("text", "")

            # Quando ricevi il comando /run
            if text.lower() == "/run":
                send_telegram_message("🟢 Avvio script main.py...")

                # Lancia lo script
                try:
                    subprocess.run(["python", "main.py"], check=True)
                    send_telegram_message("✅ Script completato!")
                except subprocess.CalledProcessError as e:
                    send_telegram_message(
                        f"❌ Errore durante l'esecuzione:\n{e}")


if __name__ == "__main__":
    main_bot()
