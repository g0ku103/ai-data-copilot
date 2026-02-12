import pandas as pd
from pypdf import PdfReader


def parse_file(path: str):
    """
    Detect file type and return:
    - DataFrame for CSV/Excel
    - text string for PDF
    """

    if path.endswith(".csv"):
        return pd.read_csv(path)

    elif path.endswith(".xlsx"):
        return pd.read_excel(path)

    elif path.endswith(".pdf"):
        reader = PdfReader(path)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        return text

    else:
        raise ValueError("Unsupported file format")
