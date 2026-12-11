import os
from datetime import datetime, timezone
from crewai.tools import tool
from dotenv import load_dotenv
import gspread

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVICE_ACCOUNT_FILE = os.path.join(BASE_DIR, "service_account.json")


@tool("Google Sheets Support Logger")
def log_to_google_sheet(
    customer_query: str,
    rag_answer: str,
    web_answer: str,
    final_best_response: str,
) -> str:
    """Appends query, RAG answer, Web answer, and the single best final response to Google Sheets."""
    sheet_name = os.getenv("GOOGLE_SHEET_NAME", "Customer_Support_Logs")

    if not os.path.exists(SERVICE_ACCOUNT_FILE):
        return (
            f"Skipped Google Sheet logging: '{SERVICE_ACCOUNT_FILE}' was not found. "
            "Add the service account JSON file to log rows to Google Sheets."
        )

    gc = gspread.service_account(filename=SERVICE_ACCOUNT_FILE)
    spreadsheet = gc.open(sheet_name)
    worksheet = spreadsheet.sheet1

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    worksheet.append_row(
        [timestamp, customer_query, rag_answer, web_answer, final_best_response],
        value_input_option="USER_ENTERED",
    )
    return f"Successfully logged row to Google Sheet '{sheet_name}'."
