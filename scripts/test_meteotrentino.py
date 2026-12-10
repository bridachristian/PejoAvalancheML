
import requests
import xml.etree.ElementTree as ET

URL = "http://dati.meteotrentino.it/service.asmx/tuttiUltimiRilieviNeve"

try:
    response = requests.get(URL, timeout=30)
    response.raise_for_status()

    print("STATUS:", response.status_code)
    print("CONTENT TYPE:", response.headers.get("Content-Type"))

    root = ET.fromstring(response.content)

    print("\n--- STRUTTURA XML ---")
    print("ROOT:", root.tag)

    # Elenco dei tag presenti nell'XML
    tags = sorted({
        element.tag.split("}")[-1]
        for element in root.iter()
    })

    print("\n--- CAMPI DISPONIBILI ---")
    for tag in tags:
        print(tag)

    # Stampa dei primi record
    print("\n--- PRIMI RECORD XML ---")

    for element in list(root)[:3]:
        print(ET.tostring(
            element,
            encoding="unicode"
        )[:3000])

    # Ricerca stazione 1PEI
    print("\n--- RICERCA 1PEI ---")

    for element in root.iter():
        values = {
            child.tag.split("}")[-1]: child.text
            for child in element
            if len(child) == 0
        }

        if any(
            str(v).strip().upper() == "1PEI"
            for v in values.values()
            if v
        ):
            print(values)

except Exception as e:
    print("ERRORE:", e)
