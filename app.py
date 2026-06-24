import pandas as pd
import streamlit as st
from datetime import datetime, timedelta

from src.predictor import predict_no_show, predict_accept
from src.messaging import generate_reminder_email, generate_replacement_message

DATA_PATH = "data/patients.xlsx"

st.set_page_config(page_title="HNO-BUS", page_icon="🚌", layout="wide")


@st.cache_data
def load_data():
    return pd.read_excel(DATA_PATH)


def show_calendar():
    st.subheader("📅 Kalender mit Zeitslots")

    today = datetime.today().date()
    days = [today + timedelta(days=i) for i in range(5)]
    times = ["08:00", "08:30", "09:00", "09:30", "10:00", "10:30", "11:00", "11:30"]

    calendar = []

    for day in days:
        row = {"Datum": day.strftime("%d.%m.%Y")}
        for time in times:
            row[time] = "frei"
        calendar.append(row)

    cal_df = pd.DataFrame(calendar)

    st.dataframe(cal_df, use_container_width=True)

    selected_day = st.selectbox("Datum auswählen", cal_df["Datum"])
    selected_time = st.selectbox("Zeitslot auswählen", times)

    return selected_day, selected_time


def patient_portal(df, token):
    patient_row = df[df["patient_id"].astype(str) == str(token)]

    if patient_row.empty:
        st.error("Ungültiger Link oder Patient nicht gefunden.")
        return

    patient = patient_row.iloc[0]

    st.title("🚌 HNO-BUS Patientenportal")
    st.success(f"Willkommen, {patient['name']}")

    st.write(f"Ihr aktueller Termin: **{patient['appointment_date']}**")
    st.write(f"Behandlung: **{patient['symptom']}**")

    action = st.radio(
        "Was möchten Sie tun?",
        ["Termin bestätigen", "Termin verschieben", "Termin absagen"]
    )

    if action == "Termin bestätigen":
        if st.button("Termin bestätigen"):
            st.success("Ihr Termin wurde bestätigt.")

    elif action == "Termin verschieben":
        st.write("Bitte wählen Sie einen neuen Termin:")
        selected_day, selected_time = show_calendar()

        if st.button("Neuen Termin buchen"):
            st.success(f"Ihr neuer Termin wurde gebucht: {selected_day} um {selected_time} Uhr")

    elif action == "Termin absagen":
        if st.button("Termin absagen"):
            st.warning("Ihr Termin wurde abgesagt. Der Zeitslot wird nun anderen Patient:innen angeboten.")


def dashboard(df):
    st.subheader("Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric("Patient:innen", len(df))
    col2.metric("Ø Dringlichkeit", round(df["urgency_score"].mean(), 2))
    col3.metric("Ø Distanz km", round(df["distance_km"].mean(), 2))

    st.dataframe(df.head(20), use_container_width=True)


def no_show_prediction(df):
    st.subheader("No-Show Prediction + Erinnerungsmail")

    patient_id = st.selectbox(
        "Patient:in auswählen",
        df["patient_id"].astype(str).tolist()
    )

    patient = df[df["patient_id"].astype(str) == patient_id].iloc[0]

    st.write("Ausgewählte Patient:in:")
    st.dataframe(pd.DataFrame([patient]), use_container_width=True)

    if st.button("No-Show Wahrscheinlichkeit berechnen"):
        probability = predict_no_show(patient)

        st.metric("No-Show Wahrscheinlichkeit", f"{probability:.1%}")

        if probability >= 0.6:
            st.warning("Hohes Risiko: Erinnerung wird empfohlen.")
        else:
            st.success("Niedriges Risiko.")

        email = generate_reminder_email(patient.to_dict(), probability)

        st.text_area(
            "Generierte Erinnerungsmail mit Link",
            email,
            height=300
        )


def replacement_patients(df):

    st.subheader("📅 Freier Termin + Ersatzpatient:innen")

    selected_day, selected_time = show_calendar()

    st.info(
        f"Freier Zeitslot: {selected_day} um {selected_time} Uhr"
    )

    top_n = st.slider(
        "Anzahl Kandidat:innen",
        3,
        10,
        5
    )

    if st.button("Ersatzpatient:innen finden"):

        candidates = df.copy()

        # DEMO-VERSION
        candidates["accept_probability"] = (
            candidates["urgency_score"] / 10 * 0.7
            + (1 / (1 + candidates["distance_km"])) * 0.3
        )

        candidates["priority_score"] = (
            candidates["accept_probability"] * 0.6
            + candidates["urgency_score"] / 10 * 0.3
            + (1 / (1 + candidates["distance_km"])) * 0.1
        )

        ranked = candidates.sort_values(
            by="priority_score",
            ascending=False
        ).head(top_n)

        st.success(
            f"{len(ranked)} Ersatzpatient:innen gefunden."
        )

        st.dataframe(
            ranked[
                [
                    "patient_id",
                    "name",
                    "symptom",
                    "urgency_score",
                    "distance_km",
                    "preferred_contact",
                    "accept_probability",
                ]
            ],
            use_container_width=True
        )

        best = ranked.iloc[0]

        st.subheader("🏆 Beste Kandidatin / Bester Kandidat")

        st.write(
            f"**{best['name']}** "
            f"(Akzeptanz: {best['accept_probability']:.0%})"
        )

        st.text_area(
            "Generierte Nachricht",
            f"""
Hallo {best['name']},

es wurde kurzfristig ein Termin frei:

📅 {selected_day}
🕒 {selected_time}

Da Ihr Anliegen ({best['symptom']}) eine hohe Priorität besitzt,
möchten wir Ihnen diesen Termin anbieten.

Bitte bestätigen Sie den Termin über den Link:

http://localhost:8501/?token={best['patient_id']}

Mit freundlichen Grüßen
HNO-BUS
            """,
            height=250
        )


def langchain_demo(df):
    st.subheader("LangChain Demo")

    st.write(
        """
        Demo-Workflow:

        1. ML-Modell erkennt hohes No-Show-Risiko  
        2. Agent generiert Erinnerungsmail mit Link  
        3. Patient:in sagt Termin ab oder bucht um  
        4. Termin wird frei  
        5. Accept-Modell findet beste Ersatzpatient:innen  
        6. Agent generiert Benachrichtigung  
        7. Termin wird simuliert gebucht  
        """
    )

    patient_id = st.selectbox(
        "Patient:in auswählen",
        df["patient_id"].astype(str).tolist(),
        key="agent_patient"
    )

    patient = df[df["patient_id"].astype(str) == patient_id].iloc[0]

    if st.button("Agent Workflow simulieren"):
        no_show_prob = predict_no_show(patient)

        st.write(f"**No-Show Wahrscheinlichkeit:** {no_show_prob:.1%}")

        if no_show_prob >= 0.6:
            st.warning("Agent entscheidet: Erinnerung senden.")
            email = generate_reminder_email(patient.to_dict(), no_show_prob)
            st.text_area("Agent generiert Erinnerungsmail", email, height=250)
        else:
            st.success("Agent entscheidet: Keine Erinnerung notwendig.")


def main():
    df = load_data()

    token = st.query_params.get("token", None)

    if token:
        patient_portal(df, token)
        return

    st.title("🚌 HNO-BUS: Smart Appointment Optimization")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Dashboard",
            "No-Show Prediction",
            "Kalender & Ersatzpatient:innen",
            "LangChain Demo",
        ]
    )

    with tab1:
        dashboard(df)

    with tab2:
        no_show_prediction(df)

    with tab3:
        replacement_patients(df)

    with tab4:
        langchain_demo(df)


if __name__ == "__main__":
    main()