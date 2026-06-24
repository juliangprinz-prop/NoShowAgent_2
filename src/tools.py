import pandas as pd
from langchain.tools import tool
from src.predictor import predict_no_show, predict_accept
from src.messaging import generate_reminder_email, generate_replacement_message
from src.ranking import rank_replacement_patients

DATA_PATH = "data/patients.xlsx"


@tool
def predict_no_show_tool(patient_id: str) -> str:
    """Berechnet die No-Show-Wahrscheinlichkeit für einen Patienten anhand der patient_id."""
    df = pd.read_excel(DATA_PATH)
    patient = df[df["patient_id"] == patient_id].iloc[0]
    prob = predict_no_show(patient)
    return f"No-Show probability for {patient['name']}: {prob:.2%}"


@tool
def generate_reminder_email_tool(patient_id: str) -> str:
    """Erzeugt eine Erinnerungsmail mit Link zum Patienten-Interface."""
    df = pd.read_excel(DATA_PATH)
    patient = df[df["patient_id"] == patient_id].iloc[0]
    prob = predict_no_show(patient)
    return generate_reminder_email(patient.to_dict(), prob)


@tool
def rank_replacement_patients_tool(top_n: int = 5) -> str:
    """Findet die besten Ersatzpatienten für ein freies Zeitfenster."""
    df = pd.read_excel(DATA_PATH)
    ranked = rank_replacement_patients(df, top_n=int(top_n))
    return ranked[["patient_id", "name", "accept_probability", "urgency_score", "distance_km", "replacement_score"]].to_string(index=False)


@tool
def generate_replacement_message_tool(patient_id: str, free_slot: str = "morgen um 09:30 Uhr") -> str:
    """Erzeugt eine Nachricht für einen Ersatzpatienten mit Link zum Patienten-Interface."""
    df = pd.read_excel(DATA_PATH)
    patient = df[df["patient_id"] == patient_id].iloc[0]
    prob = predict_accept(patient)
    return generate_replacement_message(patient.to_dict(), prob, free_slot)


@tool
def book_appointment_tool(patient_id: str, new_slot: str) -> str:
    """Simuliert die Buchung eines Termins."""
    return f"Appointment booked for patient {patient_id} at {new_slot}."
