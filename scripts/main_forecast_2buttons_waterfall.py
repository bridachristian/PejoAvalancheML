# -*- coding: utf-8 -*-
"""
Created on Fri Dec 26 20:48:49 2025

@author: Christian
"""

# # Imposta la cartella di lavoro sulla directory dello script
# try:
#     script_dir = Path(__file__).parent.resolve()
# except NameError:
#     script_dir = Path(os.getcwd()).resolve()

# os.chdir(script_dir)
# print(f"Directory corrente: {os.getcwd()}")

# ---user function----


# URL dei dati


import warnings
from transform import (calculate_day_of_season,
                       calculate_snow_height_differences,
                       calculate_new_snow, calculate_temperature,
                       calculate_swe, calculate_temperature_gradient,
                       calculate_snow_temperature, calcola_stagione)
from getxml import fetch_xml, xml_changed, parse_xml
from convert import convert_rilievo, convert_all_rilievi, converti_aineva
import requests
from io import BytesIO
import shap
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import pandas as pd
import os
import numpy as np
from pathlib import Path
import os
import sys
from telegrambot import send_telegram_message, send_telegram_image


# ==============================================
# Console pulita: ignoriamo warning sklearn e telegram
# ==============================================

# Ignora warning di sklearn su versioni diverse dei modelli
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# Ignora warning generici di rete/urllib3 (es. timeout Telegram)
warnings.filterwarnings("ignore", category=UserWarning, module="urllib3")
warnings.filterwarnings("ignore", category=UserWarning, module="requests")

# ==============================================
# INPUTS
# ==============================================

URL = "http://dati.meteotrentino.it/service.asmx/tuttiUltimiRilieviNeve"
HASH_FILE = "last_hash.txt"   # qui salvo l’hash dell’ultimo XML scaricato

CODICE_STAZIONE = os.getenv("CODICE_STAZIONE")
MODEL_PATH = Path(os.getenv("MODEL_PATH"))
PLOTS_PATH = Path(os.getenv("PLOTS_PATH"))

Ta_forecast = float(os.getenv("Ta_forecast", -1))
Tmin_forecast = float(os.getenv("Tmin_forecast", -5))
Tmax_forecast = float(os.getenv("Tmax_forecast", 5))
HN_forecast = float(os.getenv("HN_forecast", 10))
nightclouds_forecast = os.getenv("nightclouds_forecast", "sereno")

# Recupera modalità forecast
if len(sys.argv) > 1:
    mode = sys.argv[1]  # 'today' o 'full'
else:
    mode = "full"        # default


def estimate_density(Ta):
    """
    Ritorna densità stimata della neve fresca in kg/m³.
    Modello semplificato basato su temperatura.
    """
    if Ta <= -8:
        return 50
    elif Ta <= -4:
        return 70
    elif Ta <= -1:
        return 90
    elif Ta <= 1:
        return 110
    elif Ta <= 3:
        return 140
    else:
        return 170


def estimate_snow_temperatures(HS, nightclouds_forecast, TH10_last=None, TH30_last=None):
    """
    Stima le temperature della neve a 10 e 30 cm dalla superficie.
    - Se TH10_last e TH30_last sono disponibili → applica delta notturni
    - Altrimenti crea un profilo lineare tra suolo (0°C) e superficie

    HS = altezza neve totale (cm)
    nightclouds_forecast = 'sereno', 'poco_nuvoloso', 'nuvoloso'
    """
    # Definiamo i delta notturni (raffreddamento verso la superficie)
    if nightclouds_forecast == 'sereno':
        delta_TH10 = -4
        delta_TH30 = -2
    elif nightclouds_forecast == 'poco_nuvoloso':
        delta_TH10 = -2
        delta_TH30 = -1
    else:  # nuvoloso
        delta_TH10 = -0.5
        delta_TH30 = -0.2

    TH10 = TH10_last + delta_TH10

    # Se abbiamo dati precedenti, applico delta
    if TH30_last is not None and not np.isnan(TH30_last):
        # abbiamo dato storico → applica delta
        TH30 = TH30_last + delta_TH30
    else:
        # Se prima era NaN ma ora HS >= 30 → calcolo TH30 come interpolazione tra TH10 e suolo
        if HS >= 30:
            # distanza tra TH10 (10 cm sotto superficie) e suolo (0°C)
            # proporzione lineare: TH30 a 30 cm sotto superficie
            # TH10 si trova a HS - 10 cm dal suolo
            TH30 = TH10 * ((HS - 30) / (HS - 10))
        else:
            # ancora troppo poca neve → non c'è TH30
            TH30 = 0

    return TH10, TH30


def create_forecast_row(rilievi_num):
    # prendi l’ultima riga
    last = rilievi_num.iloc[0].copy()

    # nuova data = ultima + 1 giorno
    new_date = pd.to_datetime(last["DataRilievo"]) + pd.Timedelta(days=1)

    # --- Temperature dell'aria ---
    last["Ta"] = Ta_forecast
    last["Tmin"] = Tmin_forecast
    last["Tmax"] = Tmax_forecast

    # --- HN e HS ---
    last_HS = last["HS"]
    new_HS = last_HS + HN_forecast
    last["HN"] = HN_forecast
    last["HS"] = new_HS

    # --- Densità neve ---
    density = estimate_density(Ta_forecast)
    last["rho"] = density

    # --- PR (penetrazione) ---
    if HN_forecast > 0:
        last["PR"] = last["PR"] + HN_forecast
    # se HN = 0 mantieni la precedente

    # --- Temperature neve (TH10 / TH30) ---
    TH10, TH30 = estimate_snow_temperatures(HS=last['HS'],
                                            TH10_last=last['TH10'],
                                            TH30_last=last['TH30'],
                                            nightclouds_forecast=nightclouds_forecast
                                            )
    last["TH10"] = TH10
    last["TH30"] = TH30

    # nuova data
    last["DataRilievo"] = new_date

    return last


def plot_shap_oggi_domani_with_params_compact_OLD(shap_df, df_input, top_n=20):
    SHAP_NEG = "#258ae5"
    SHAP_POS = "#ff0e57"

    # --- Seleziona SHAP ---
    shap_only = shap_df[["Oggi", "Domani"]].copy()
    shap_only["max_abs"] = shap_only.abs().max(axis=1)
    df = shap_only.sort_values("max_abs", ascending=False).head(top_n)
    df = df.drop(columns="max_abs")
    df = df.sort_values("Oggi")  # barre ordinate

    y = np.arange(len(df))
    h = 0.25  # barre più sottili per compattezza

    # --- Figura compatta ---
    fig_height = max(3, len(df)*0.3 + 1.2)  # +1.2 per tabella sotto
    fig, ax = plt.subplots(figsize=(12, fig_height))

    # Barre Oggi
    colors_oggi = df["Oggi"].apply(lambda x: SHAP_POS if x > 0 else SHAP_NEG)
    ax.barh(y + h/2, df["Oggi"], height=h, color=colors_oggi, label="Oggi")

    # Barre Domani
    colors_domani = df["Domani"].apply(
        lambda x: SHAP_POS if x > 0 else SHAP_NEG)
    ax.barh(y - h/2, df["Domani"], height=h,
            color=colors_domani, alpha=0.5, label="Domani")

    ax.set_yticks(y)
    ax.set_yticklabels(df.index)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("SHAP value")
    ax.set_title(
        "Contributo delle feature al rischio valanghe (OGGI vs DOMANI)")
    ax.legend()

    # --- Tabella SHAP a destra ---
    feature_names = df.index.tolist()[::-1]
    valori_oggi = shap_df.loc[feature_names, "Oggi_valore"].values
    valori_domani = shap_df.loc[feature_names, "Domani_valore"].values
    cell_text = [
        [feature, f"{o:.2f}", f"{d:.2f}"]
        for feature, o, d in zip(feature_names, valori_oggi, valori_domani)
    ]
    table = ax.table(
        cellText=cell_text,
        colLabels=["Feature", "Oggi", "Domani"],
        colWidths=[0.17, 0.07, 0.08],
        cellLoc='center',
        colLoc='center',
        bbox=[1.02, 0, 0.32, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold')

    # --- Tabella parametri trasposta sotto il grafico con data e colonna larga ---
    parametri = ["TaG", "TminG", "TmaxG", "HSnum",
                 "HNnum", "rho", "PR", "TH01G", "TH03G"]

    # Prima colonna: "Oggi DD/MM/YYYY" / "Domani DD/MM/YYYY"
    giorni = [f"Oggi {df_input.index[0].strftime('%d/%m/%Y')}",
              f"Domani {df_input.index[1].strftime('%d/%m/%Y')}"]

    # Costruiamo cell_text
    cell_text_params = []
    for i, giorno in enumerate(df_input.index):
        row = [giorni[i]] + \
            [f"{df_input.loc[giorno, p]:.1f}" for p in parametri]
        cell_text_params.append(row)

    # Colonne
    col_labels = ["Giorno"] + parametri

    # Allargare la prima colonna (colWidths)
    # 0.25 per Giorno, 0.08 per gli altri parametri
    col_widths = [0.20] + [0.085]*len(parametri)

    # Creiamo la tabella
    table_params = ax.table(
        cellText=cell_text_params,
        colLabels=col_labels,
        colWidths=col_widths,
        cellLoc='center',
        colLoc='center',
        bbox=[0, -0.25, 1, 0.15]  # posizione sotto il grafico
    )
    table_params.auto_set_font_size(False)
    table_params.set_fontsize(9)

    # Header in grassetto
    for (row, col), cell in table_params.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold')

    plt.tight_layout()

    return fig


def plot_shap_oggi_domani_with_params_compact(
    shap_df, df_input, top_n=12, base_value=None
):

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.patches import Patch

    # ==================================================
    # COLORI
    # ==================================================

    C_POS = "#D65A70"
    C_NEG = "#3988C8"
    C_TEXT = "#263646"
    C_GRID = "#E5E9ED"
    C_LIGHT = "#718096"
    C_BG = "#FFFFFF"

    # ==================================================
    # NOMI FEATURE
    # ==================================================

    feature_labels = {
        "DayOfSeason": "Giorno stagione",
        "HSnum": "Altezza neve",
        "Precip_3d": "Precipitazioni 3 gg",
        "PR": "Penetrazione RAM",
        "TH01G": "Temp. neve 10 cm",
        "TH03G": "Temp. neve 30 cm",
        "HS_delta_1d": "Variazione neve 1 gg",
        "HS_delta_2d": "Variazione neve 2 gg",
        "HS_delta_5d": "Variazione neve 5 gg",
        "TmaxG_delta_1d": "Variazione Tmax 1 gg",
        "TmaxG_delta_2d": "Variazione Tmax 2 gg",
        "TmaxG_delta_3d": "Variazione Tmax 3 gg",
        "TmaxG_delta_5d": "Variazione Tmax 5 gg",
        "TminG_delta_3d": "Variazione Tmin 3 gg",
        "TminG_delta_5d": "Variazione Tmin 5 gg",
        "Tsnow_delta_1d": "Variazione T neve 1 gg",
        "Tsnow_delta_3d": "Variazione T neve 3 gg",
        "TaG_delta_5d": "Variazione T aria 5 gg",
        "TempGrad_HS": "Gradiente termico",
        "Precip_2d": "Precipitazioni 2 gg"
    }

    # ==================================================
    # 1. PREPARAZIONE SHAP
    # ==================================================

    required = ["Oggi", "Domani"]

    if not all(c in shap_df.columns for c in required):
        raise ValueError(
            "shap_df deve contenere le colonne Oggi e Domani"
        )

    shap_data = shap_df[required].copy()

    shap_data = shap_data.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if shap_data.empty:
        raise ValueError("Nessun valore SHAP valido.")

    # Importanza combinata:
    # massima influenza assoluta tra le due giornate

    shap_data["importance"] = np.maximum(
        shap_data["Oggi"].abs(),
        shap_data["Domani"].abs()
    )

    shap_data = shap_data.sort_values(
        "importance",
        ascending=False
    )

    # ==================================================
    # 2. SELEZIONE FEATURE COMUNI
    # ==================================================

    # Se necessario, aggrega le feature meno importanti
    # in una categoria "Altre feature"

    if len(shap_data) > top_n:

        selected = shap_data.head(top_n - 1)[
            required
        ].copy()

        remaining = shap_data.iloc[top_n - 1:][
            required
        ].sum()

        selected.loc["Altre feature"] = remaining

    else:

        selected = shap_data[required].copy()

    # Stesso ordine per entrambi i waterfall
    feature_order = list(selected.index)

    labels = [
        feature_labels.get(name, name)
        for name in feature_order
    ]

    # ==================================================
    # 3. BASE VALUE SHAP
    # ==================================================

    if base_value is not None:

        base_array = np.asarray(base_value).reshape(-1)

        # Per predict_proba binario, seleziona classe 1
        if len(base_array) > 1:
            base = float(base_array[1])
        else:
            base = float(base_array[0])

    else:
        # Senza base_value mostriamo solo la somma SHAP
        base = 0.0

    # Output ricostruito
    output_oggi = base + selected["Oggi"].sum()
    output_domani = base + selected["Domani"].sum()

    # ==================================================
    # 4. PARAMETRI METEOROLOGICI
    # ==================================================

    parametri = {
        "TaG": ("Temp. aria", "°C"),
        "TminG": ("Tmin", "°C"),
        "TmaxG": ("Tmax", "°C"),
        "HSnum": ("Altezza neve", "cm"),
        "HNnum": ("Neve fresca", "cm"),
        "rho": ("Densità neve", "kg/m³"),
        "PR": ("Penetrazione RAM", "cm"),
        "TH01G": ("Temp. neve 10 cm", "°C"),
        "TH03G": ("Temp. neve 30 cm", "°C")
    }

    if len(df_input) < 2:
        raise ValueError(
            "df_input deve contenere almeno due righe."
        )

    giorno_oggi = df_input.index[0]
    giorno_domani = df_input.index[1]

    parametri_cambiati = []

    for p, (nome, unita) in parametri.items():

        if p not in df_input.columns:
            continue

        oggi = df_input.loc[giorno_oggi, p]
        domani = df_input.loc[giorno_domani, p]

        if pd.isna(oggi) or pd.isna(domani):
            continue

        if not np.isclose(oggi, domani):

            parametri_cambiati.append(
                (nome, oggi, domani, unita)
            )

    date_oggi = giorno_oggi.strftime("%d/%m/%Y")
    date_domani = giorno_domani.strftime("%d/%m/%Y")

    # ==================================================
    # 5. LIMITI COMUNI AI DUE WATERFALL
    # ==================================================

    def get_cumulative(values):

        cumulative = [base]

        for value in values:
            cumulative.append(
                cumulative[-1] + value
            )

        return cumulative

    values_oggi = selected["Oggi"].values
    values_domani = selected["Domani"].values

    cumulative_oggi = get_cumulative(values_oggi)
    cumulative_domani = get_cumulative(values_domani)

    all_points = (
        cumulative_oggi + cumulative_domani
    )

    xmin = min(all_points)
    xmax = max(all_points)

    span = max(xmax - xmin, 0.01)

    xmin -= span * 0.22
    xmax += span * 0.22

    # ==================================================
    # 6. CREAZIONE FIGURA
    # ==================================================

    n_features = len(selected)
    n_parametri = len(parametri_cambiati)

    waterfall_height = max(
        4.2,
        2.0 + n_features * 0.43
    )

    table_height = max(
        0.9,
        0.45 + n_parametri * 0.30
    )

    fig_height = waterfall_height + table_height + 2.0

    fig = plt.figure(
        figsize=(15, fig_height),
        facecolor=C_BG
    )

    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[
            waterfall_height,
            table_height
        ],
        hspace=0.48,
        wspace=0.25
    )

    ax_oggi = fig.add_subplot(gs[0, 0])
    ax_domani = fig.add_subplot(gs[0, 1])

    ax_table = fig.add_subplot(gs[1, :])

    # ==================================================
    # 7. FUNZIONE WATERFALL
    # ==================================================

    def draw_waterfall(ax, values, date_label, output):
  
          y = np.arange(len(values))
  
          cumulative = base
  
          for i, value in enumerate(values):
  
              next_value = cumulative + value
  
              left = min(cumulative, next_value)
              width = abs(value)
  
              color = C_POS if value > 0 else C_NEG
  
              ax.barh(
                  i,
                  width,
                  left=left,
                  height=0.58,
                  color=color,
                  edgecolor="none",
                  zorder=3
              )
  
              # Etichetta contributo
              if width > span * 0.075:
  
                  ax.text(
                      left + width / 2,
                      i,
                      f"{value:+.3f}",
                      ha="center",
                      va="center",
                      fontsize=8,
                      color="white",
                      fontweight="bold"
                  )
  
              else:
  
                  offset = span * 0.012
  
                  if value >= 0:
                      xpos = next_value + offset
                      align = "left"
                  else:
                      xpos = next_value - offset
                      align = "right"
  
                  ax.text(
                      xpos,
                      i,
                      f"{value:+.3f}",
                      ha=align,
                      va="center",
                      fontsize=8,
                      color=color,
                      fontweight="bold"
                  )
  
              cumulative = next_value
  
          # Linea di riferimento del base value
          ax.axvline(
              base,
              color=C_TEXT,
              linewidth=1.2,
              linestyle="--",
              alpha=0.8
          )
  
          # Punto finale del modello
          ax.scatter(
              [output],
              [len(values) - 0.35],
              marker="D",
              s=35,
              color=C_TEXT,
              zorder=5
          )
  
          # Etichette feature identiche
          ax.set_yticks(y)
          ax.set_yticklabels(
              labels,
              fontsize=9,
              color=C_TEXT
          )
  
          ax.invert_yaxis()
  
          ax.set_xlim(xmin, xmax)
  
          ax.set_xlabel(
              "Output del modello",
              fontsize=9,
              color=C_LIGHT
          )
  
          ax.set_title(
              date_label,
              fontsize=13,
              fontweight="bold",
              color=C_TEXT,
              pad=12
          )
  
          ax.grid(
              axis="x",
              color=C_GRID,
              linewidth=0.8
          )
  
          ax.set_axisbelow(True)
  
          ax.tick_params(
              axis="x",
              labelsize=8,
              colors=C_LIGHT
          )
  
          ax.tick_params(
              axis="y",
              length=0,
              pad=6
          )
  
          for spine in [
              "top", "right", "left"
          ]:
              ax.spines[spine].set_visible(False)
  
          ax.spines["bottom"].set_color(C_GRID)
  
          # Valore finale
          if base_value is not None:
  
              ax.text(
                  0.98,
                  0.02,
                  f"Output: {output:.3f}",
                  transform=ax.transAxes,
                  ha="right",
                  va="bottom",
                  fontsize=10,
                  fontweight="bold",
                  color=C_TEXT
              )
  
          else:
  
              ax.text(
                  0.98,
                  0.02,
                  f"Somma SHAP: {output:.3f}",
                  transform=ax.transAxes,
                  ha="right",
                  va="bottom",
                  fontsize=9,
                  color=C_TEXT
              )
    # ==================================================
    # 8. DISEGNO DEI DUE WATERFALL
    # ==================================================

    draw_waterfall(
        ax_oggi,
        values_oggi,
        f"OGGI | {date_oggi}",
        output_oggi
    )

    draw_waterfall(
        ax_domani,
        values_domani,
        f"DOMANI | {date_domani}",
        output_domani
    )

    # ==================================================
    # 9. TABELLA PARAMETRI METEOROLOGICI
    # ==================================================

    ax_table.axis("off")

    if n_parametri > 0:

        cell_text = []

        for nome, oggi, domani, unita in parametri_cambiati:

            cell_text.append([
                nome,
                f"{oggi:.1f} {unita}",
                f"{domani:.1f} {unita}"
            ])

        table = ax_table.table(
            cellText=cell_text,
            colLabels=[
                "Parametro",
                f"Oggi {giorno_oggi.strftime('%d/%m')}",
                f"Domani {giorno_domani.strftime('%d/%m')}"
            ],
            cellLoc="center",
            colLoc="center",
            colWidths=[0.42, 0.29, 0.29],
            bbox=[0.12, 0.02, 0.76, 0.96]
        )

        table.auto_set_font_size(False)
        table.set_fontsize(9)

        for (row, col), cell in table.get_celld().items():

            cell.set_edgecolor("#DCE2E8")
            cell.set_linewidth(0.6)

            if row == 0:

                cell.set_text_props(
                    weight="bold",
                    color=C_TEXT
                )

                cell.set_facecolor("#EDF1F5")

            else:

                cell.set_text_props(
                    color=C_TEXT
                )

                if col == 0:
                    cell.set_text_props(
                        weight="bold",
                        color=C_TEXT
                    )

    else:

        ax_table.text(
            0.5, 0.5,
            "Nessuna variazione nei parametri meteorologici",
            ha="center",
            va="center",
            fontsize=10,
            color=C_LIGHT
        )

    # ==================================================
    # 10. TITOLO GENERALE E LEGENDA
    # ==================================================

    fig.suptitle(
        "CONFRONTO PREVISIONE VALANGHE",
        fontsize=17,
        fontweight="bold",
        color=C_TEXT,
        y=0.98
    )

    # Legenda comune
    legend_elements = [
        Patch(
            facecolor=C_POS,
            label="Contributo positivo"
        ),
        Patch(
            facecolor=C_NEG,
            label="Contributo negativo"
        )
    ]

    fig.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=False,
        fontsize=9
    )

    fig.text(
        0.5,
        0.015,
        "Ogni waterfall parte dal valore base SHAP e somma "
        "i contributi delle feature fino all'output del modello.",
        ha="center",
        fontsize=8,
        color=C_LIGHT
    )

    return fig


# ======================================================
# FORECAST PER UNA RIGA
# ======================================================


# ======================================================
# FORECAST PER UNA RIGA
# ======================================================



def plot_shap_waterfall_telegram(shap_values, feature_values, feature_names,
                                base_value, final_value, label, row_date,
                                top_n=7):
    """
    Waterfall SHAP personalizzato per Telegram.
    Mostra le top_n feature con osservazione disponibile e aggrega
    i contributi rimanenti in due righe (positivi e negativi).
    """
    from matplotlib.lines import Line2D

    # Etichette leggibili e unità: mantenute coerenti con il notebook.
    meta = {
        "DayOfSeason": ("Giorno stagione", ""),
        "HSnum": ("Altezza neve", "cm"),
        "Precip_3d": ("Precipitazioni 3 gg", "mm"),
        "PR": ("Penetrazione RAM", "cm"),
        "TH01G": ("Temp. neve (10 cm)", "°C"),
        "HS_delta_1d": ("Δ Altezza neve 1 gg", "cm"),
        "TminG_delta_3d": ("Δ Tmin 3 gg", "°C"),
        "TminG_delta_5d": ("Δ Tmin 5 gg", "°C"),
        "TmaxG_delta_2d": ("Δ Tmax 2 gg", "°C"),
        "HS_delta_2d": ("Δ Altezza neve 2 gg", "cm"),
        "TmaxG_delta_3d": ("Δ Tmax 3 gg", "°C"),
        "TaG_delta_5d": ("Δ Temp. aria 5 gg", "°C"),
        "TH03G": ("Temp. neve (30 cm)", "°C"),
        "TmaxG_delta_1d": ("Δ Tmax 1 gg", "°C"),
        "Precip_2d": ("Precipitazioni 2 gg", "mm"),
        "Tsnow_delta_1d": ("Δ Temp. neve 1 gg", "°C"),
        "HS_delta_5d": ("Δ Altezza neve 5 gg", "cm"),
        "Tsnow_delta_3d": ("Δ Temp. neve 3 gg", "°C"),
        "TmaxG_delta_5d": ("Δ Tmax 5 gg", "°C"),
        "TempGrad_HS": ("Gradiente termico", "°C/m"),
    }

    C_BG = "#FFFFFF"
    C_POS = "#C51B5A"
    C_NEG = "#2F80C5"
    C_OTHER_POS = "#E8A5BF"
    C_OTHER_NEG = "#A9CBE5"
    C_BASE = "#7A8491"
    C_FINAL = "#263646"
    C_TEXT = "#263646"
    C_LIGHT = "#667383"
    C_GRID = "#E4E9EE"
    C_BORDER = "#D7E0E7"

    # SHAP contributions and observed values, preserving feature order.
    pairs = [
        (name, float(value))
        for name, value in zip(feature_names, np.asarray(shap_values).ravel())
        if np.isfinite(value) and float(value) != 0.0
    ]
    pairs.sort(key=lambda item: abs(item[1]), reverse=True)

    observed = {}
    for name in feature_names:
        try:
            value = float(feature_values[name])
            if np.isfinite(value):
                observed[name] = value
        except (TypeError, ValueError, KeyError):
            continue

    with_observation = [(name, value) for name, value in pairs if name in observed]
    without_observation = [(name, value) for name, value in pairs if name not in observed]

    main_rows = with_observation[:top_n]
    other_rows = with_observation[top_n:] + without_observation
    other_positive = sum(value for _, value in other_rows if value > 0)
    other_negative = sum(value for _, value in other_rows if value < 0)

    plot_rows = list(main_rows)
    if abs(other_positive) > 1e-8:
        plot_rows.append(("__OTHER_POS__", other_positive))
    if abs(other_negative) > 1e-8:
        plot_rows.append(("__OTHER_NEG__", other_negative))

    # Fallback nel caso in cui non siano disponibili osservazioni.
    if not plot_rows:
        plot_rows = pairs[:top_n]

    n_rows = len(plot_rows)
    fig_height = max(6.2, 2.0 + 0.62 * n_rows)
    fig, ax = plt.subplots(figsize=(12, fig_height), dpi=180, facecolor=C_BG)
    ax.set_facecolor(C_BG)

    fig.subplots_adjust(left=0.34, right=0.88, top=0.82, bottom=0.19)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(n_rows - 0.45, -0.75)
    ax.set_yticks([])

    for spine in ("left", "right", "top"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(C_BORDER)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(axis="x", labelsize=10, colors=C_LIGHT, pad=6, length=4)

    for x in np.arange(0, 1.01, 0.2):
        ax.axvline(x, color=C_GRID, lw=0.8, zorder=0)

    # Baseline e valore finale sulla scala della probabilità.
    ax.axvline(float(base_value), color=C_BASE, lw=1.6, ls="--", zorder=5)
    ax.axvline(float(final_value), color=C_FINAL, lw=1.8, ls=":", zorder=5)

    def get_color(name, value):
        if name == "__OTHER_POS__":
            return C_OTHER_POS
        if name == "__OTHER_NEG__":
            return C_OTHER_NEG
        return C_POS if value > 0 else C_NEG

    cursor = float(base_value)
    bar_height = 0.52
    other_start = next(
        (i for i, (name, _) in enumerate(plot_rows) if name.startswith("__OTHER")),
        None
    )

    for i, (name, value) in enumerate(plot_rows):
        y = i
        color = get_color(name, value)
        is_other = name.startswith("__OTHER")

        if i == other_start:
            ax.axhline(y - 0.5, color=C_BORDER, lw=0.9, ls="--", zorder=1)

        left = cursor if value >= 0 else cursor + value
        ax.barh(y, abs(value), left=left, height=bar_height,
                color=color, edgecolor="none", zorder=3)

        new_cursor = cursor + value
        if i < n_rows - 1:
            ax.plot([new_cursor, new_cursor],
                    [y + bar_height / 2, y + 1 - bar_height / 2],
                    color="#AEB8C2", lw=0.9, zorder=2)

        if name == "__OTHER_POS__":
            display_name, observation = "Altre features (+)", ""
        elif name == "__OTHER_NEG__":
            display_name, observation = "Altre features (−)", ""
        else:
            display_name, unit = meta.get(name, (name, ""))
            obs = observed.get(name)
            if obs is None:
                observation = ""
            else:
                obs_text = f"{obs:.0f}" if float(obs).is_integer() else f"{obs:.1f}"
                observation = f"{obs_text} {unit}".strip()

        label_y = y - 0.08 if observation else y
        ax.text(-0.035, label_y, display_name, ha="right", va="center",
                fontsize=10.5 if not is_other else 9.5,
                fontweight="bold" if not is_other else "normal",
                color=C_TEXT if not is_other else C_LIGHT, clip_on=False)

        if observation:
            ax.text(-0.035, y + 0.29, observation, ha="right", va="center",
                    fontsize=8.5, color=C_LIGHT, clip_on=False)

        shap_text = f"{value:+.2f}"
        ax.text(1.025, y, shap_text, ha="left", va="center",
                fontsize=9.5, fontweight="bold", color=color, clip_on=False)
        cursor = new_cursor

    ax.text(1.025, -0.62, "SHAP", ha="left", va="center",
            fontsize=9, fontweight="bold", color=C_LIGHT, clip_on=False)

    # Titolo e riepilogo.
    fig.text(0.5, 0.955, f"{label.upper()}  •  {row_date}",
             ha="center", va="center", fontsize=16, fontweight="bold",
             color=C_TEXT)
    fig.text(0.5, 0.91, "SHAP explanation – Probabilità Valanghe",
             ha="center", va="center", fontsize=11, color=C_LIGHT)

    fig.add_artist(Line2D([0.10, 0.13], [0.865, 0.865], transform=fig.transFigure,
                          color=C_BASE, linewidth=1.8, linestyle="--"))
    fig.text(0.14, 0.855, f"Base = {base_value:.2f}",
             fontsize=10, fontweight="bold", color=C_BASE)

    fig.add_artist(Line2D([0.53, 0.56], [0.865, 0.865], transform=fig.transFigure,
                          color=C_FINAL, linewidth=1.8, linestyle=":"))
    fig.text(0.57, 0.855, f"Probabilità (somma contributi) = {final_value:.2f}",
             fontsize=10, fontweight="bold", color=C_FINAL)

    ax.set_xlabel("Contributo cumulativo al modello", fontsize=10,
                  fontweight="bold", color=C_TEXT, labelpad=9)

    # Legenda essenziale, leggibile sullo schermo del telefono.
    fig.text(0.08, 0.105, "Legenda", fontsize=10,
             fontweight="bold", color=C_TEXT)
    fig.text(0.08, 0.072, "●", fontsize=14, color=C_POS, va="center")
    fig.text(0.105, 0.072, "Aumenta la probabilità",
             fontsize=8.5, color=C_TEXT, va="center")
    fig.text(0.55, 0.072, "●", fontsize=14, color=C_NEG, va="center")
    fig.text(0.575, 0.072, "Diminuisce la probabilità",
             fontsize=8.5, color=C_TEXT, va="center")
    fig.text(0.08, 0.032, "Lungh. barra = Impatto della variabile",
             fontsize=8, color=C_LIGHT)

    return fig


def send_forecast_for_row(last_row, label, mode="today", shap_df=None,):
    svm_model = joblib.load(MODEL_PATH / "svm_model.joblib")
    scaler = joblib.load(MODEL_PATH / "scaler.joblib")
    X_background = joblib.load(MODEL_PATH / "shap_background.joblib")
    explainer = shap.KernelExplainer(svm_model.predict_proba, X_background)

    X_scaled = scaler.transform(last_row)
    prob = svm_model.predict_proba(X_scaled)[0, 1]
    prediction = svm_model.predict(X_scaled)[0]

    # --- Calcolo SHAP ---
    shap_vals = explainer.shap_values(X_scaled)[0][:, 1]  # 20 valori

    if shap_df is not None:
        shap_df[label] = shap_vals

    # --- Messaggio Telegram ---
    row_date = last_row.index[0].strftime("%d/%m/%Y")
    header_inside = f"*Valida per: {label} - {row_date}*"

    if prob >= 0.6:
        risk_msg = f"🚨 *ALTO RISCHIO DI VALANGHE* (Probabilità: {
            100*prob:.0f}%)"
    elif prob >= 0.4:
        risk_msg = f"⚠️ *ATTENZIONE: Possibile valanga* (Probabilità: {
            100*prob:.0f}%)"
    else:
        risk_msg = f"✅ *Rischio valanghe basso* (Probabilità: {100*prob:.0f}%)"

    send_telegram_message(f"{header_inside}\n{risk_msg}")

    # --- Waterfall SHAP personalizzato (solo modalità OGGI) ---
    expected_value = float(np.asarray(explainer.expected_value).ravel()[1])

    if mode == "today":
        fig = plot_shap_waterfall_telegram(
            shap_values=shap_vals,
            feature_values=last_row.iloc[0],
            feature_names=last_row.columns.tolist(),
            base_value=expected_value,
            final_value=float(prob),
            label=label,
            row_date=row_date,
            top_n=7
        )

        # Salva in memoria e invia l'immagine su Telegram.
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=180, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        buf.seek(0)
        send_telegram_image(buf)
        plt.close(fig)

# ======================================================
# FUNZIONE MAIN
# ======================================================


def main(mode="full"):
    # ======================================================
    # HEADER
    # ======================================================
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    now = datetime.now().strftime("%d/%m/%Y %H:%M")

    header = f"📊 *Previsione elaborata il {now_str}*"

    # ======================================================
    # IMPORTAZIONE XML E PARSING
    # ======================================================

    # --- Importazione XML e preparazione dati ---
    xml_data = fetch_xml(URL)
    rilievi = parse_xml(xml_data, CODICE_STAZIONE)
    rilievi_orig = convert_all_rilievi(rilievi)
    forecast_row = create_forecast_row(rilievi_orig)
    rilievi_num = pd.concat(
        [pd.DataFrame([forecast_row]), rilievi_orig], ignore_index=True)

    # ======================================================
    # CONTROLLO AGGIORNAMENTO DATI (COME main.py)
    # ======================================================
    ultima_data = rilievi_orig['DataRilievo'].max()

    # Se è stringa → converti
    if isinstance(ultima_data, str):
        ultima_data = datetime.fromisoformat(ultima_data)

    oggi = datetime.now()
    delta_giorni = (oggi.date() - ultima_data.date()).days

    if delta_giorni > 0:
        warning_msg = (
            f"⚠️ *Attenzione: i dati non sono aggiornati!*\n"
            f"L'ultimo rilievo è del {ultima_data.strftime('%d/%m/%Y')} "
            f"({delta_giorni} giorno{'i' if delta_giorni > 1 else ''} fa)."
        )
        send_telegram_message(warning_msg)

    # --- Conversione AI-Neva ---
    df = converti_aineva(rilievi_num)
    df['DataRilievo'] = pd.to_datetime(df['DataRilievo'])
    df = df.set_index('DataRilievo').sort_index()
    df = df.rename(columns={
        'Ta': 'TaG', 'Tmin': 'TminG', 'Tmax': 'TmaxG',
        'HS': 'HSnum', 'HN': 'HNnum', 'TH10': 'TH01G', 'TH30': 'TH03G'
    })
    df['Stagione'] = df.index.to_series().apply(calcola_stagione)

    # --- Feature Engineering ---
    df = calculate_day_of_season(df)
    df = calculate_snow_height_differences(df)
    df = calculate_new_snow(df)
    df = calculate_temperature(df)
    df = calculate_snow_temperature(df)
    df = calculate_swe(df)
    df = calculate_temperature_gradient(df)

    # Definiamo le feature da mostrare
    parametri = ["TaG", "TminG", "TmaxG", "HSnum",
                 "HNnum", "rho", "PR", "TH01G", "TH03G"]
    df_input = df[parametri].copy().iloc[-2:]

    feature_set = [
        'HSnum', 'TH01G', 'PR', 'DayOfSeason', 'TmaxG_delta_5d', 'HS_delta_5d',
        'TH03G', 'HS_delta_1d', 'TmaxG_delta_3d', 'Precip_3d', 'TempGrad_HS',
        'HS_delta_2d', 'TmaxG_delta_2d', 'TminG_delta_5d', 'TminG_delta_3d',
        'Tsnow_delta_3d', 'TaG_delta_5d', 'Tsnow_delta_1d',
        'TmaxG_delta_1d', 'Precip_2d'
    ]
    df_selezionato = df[feature_set].copy()

    # --- Controllo NaN ---
    last_two_rows = df_selezionato.iloc[-2:]

    # Messaggio iniziale
    send_telegram_message(header)

    if mode == "today":
        # Solo previsione oggi
        last_row = last_two_rows.iloc[0:1]
        send_forecast_for_row(last_row, label="Oggi", mode=mode)
        send_telegram_message("✅ Analisi *OGGI* completata!")

    elif mode == "full":
        # Previsione comparativa OGGI e DOMANI
        shap_df = pd.DataFrame(index=last_two_rows.columns)
        shap_df["Oggi_valore"] = last_two_rows.iloc[0].values
        shap_df["Domani_valore"] = last_two_rows.iloc[1].values
        labels = ["Oggi", "Domani"]

        for i, label in enumerate(labels):
            last_row = last_two_rows.iloc[i:i+1]
            send_forecast_for_row(last_row, label=label, mode=mode,
                                  shap_df=shap_df)

        shap_df['Differenza'] = shap_df['Domani'] - shap_df['Oggi']

        # fig = plot_shap_oggi_domani_with_params_compact(shap_df, df_input)
        # fig = plot_shap_oggi_domani_with_params_compact(shap_df, df_input, top_n=12, base_value=explainer.expected_value)
        fig = plot_shap_oggi_domani_with_params_compact(shap_df, df_input, top_n=12, base_value=0.506)
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        send_telegram_image(buf)
        plt.close(fig)
        send_telegram_message("✅ Analisi forecast completata!")


if __name__ == "__main__":
    main(mode=mode)
