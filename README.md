# HNO-BUS

HNO-BUS ist ein Streamlit- und LangChain-Prototyp für intelligentes Terminmanagement in einer HNO-Praxis.

## Machine Learning Tasks

1. **No-Show Prediction**  
   Klassifikation: Wie wahrscheinlich ist es, dass ein Patient nicht erscheint?

2. **Acceptance Prediction**  
   Klassifikation: Wie wahrscheinlich ist es, dass ein Ersatzpatient ein freies Zeitfenster annimmt?

## Features

- Streamlit Dashboard
- No-Show-Wahrscheinlichkeit
- Erinnerungsmail mit Patienten-Link
- Patientenportal zum Bestätigen, Umbuchen oder Absagen
- Ranking von Ersatzpatient:innen
- LangChain Tools für Agent Workflow

## Installation

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Modelle trainieren

```bash
python train_model.py
```

Dadurch entstehen:

```text
models/no_show_model.pkl
models/accept_model.pkl
```

## App starten

```bash
streamlit run app.py
```

Öffnet danach:

```text
http://localhost:8501
```

## Patienten-Link

Beispiel:

```text
http://localhost:8501/?token=P00001
```

Über diesen Link kann ein Patient den Termin bestätigen, verschieben oder absagen.
