from src.tools import (
    predict_no_show_tool,
    generate_reminder_email_tool,
    rank_replacement_patients_tool,
    generate_replacement_message_tool,
    book_appointment_tool,
)

TOOLS = [
    predict_no_show_tool,
    generate_reminder_email_tool,
    rank_replacement_patients_tool,
    generate_replacement_message_tool,
    book_appointment_tool,
]


def run_demo_agent(patient_id: str) -> str:
    """
    Demo ohne API-Key: ruft LangChain-Tools deterministisch auf.
    Für die Präsentation reicht das, weil die Tools echte Aktionen simulieren.
    """
    no_show = predict_no_show_tool.invoke({"patient_id": patient_id})
    reminder = generate_reminder_email_tool.invoke({"patient_id": patient_id})
    ranked = rank_replacement_patients_tool.invoke({"top_n": 3})
    return f"{no_show}\n\n--- Reminder Email ---\n{reminder}\n\n--- Top Ersatzpatienten ---\n{ranked}"
