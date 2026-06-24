from urllib.parse import quote

BASE_URL = "http://localhost:8501"


def create_patient_link(patient_id: str) -> str:
    token = quote(str(patient_id))
    return f"{BASE_URL}/?token={token}"


def generate_reminder_email(patient: dict, no_show_probability: float) -> str:
    link = create_patient_link(patient["patient_id"])
    return f"""
Betreff: Erinnerung an Ihren HNO-Termin

Sehr geehrte/r {patient['name']},

wir möchten Sie an Ihren HNO-Termin am {patient['appointment_date']} erinnern.

Falls Sie den Termin nicht wahrnehmen können, können Sie ihn über den folgenden Link bestätigen, verschieben oder absagen:

{link}

No-Show-Risiko laut System: {no_show_probability:.0%}

Vielen Dank!
Ihr HNO-BUS-Team
""".strip()


def generate_replacement_message(patient: dict, accept_probability: float, free_slot: str) -> str:
    link = create_patient_link(patient["patient_id"])
    return f"""
Betreff: Kurzfristig freier HNO-Termin verfügbar

Sehr geehrte/r {patient['name']},

es ist kurzfristig ein HNO-Termin frei geworden:

{free_slot}

Sie stehen auf unserer Warteliste. Sie können den Termin über den folgenden Link annehmen oder ablehnen:

{link}

Geschätzte Annahmewahrscheinlichkeit: {accept_probability:.0%}

Ihr HNO-BUS-Team
""".strip()
