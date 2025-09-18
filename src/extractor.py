import pdfplumber
import pandas as pd
from io import BytesIO
from typing import List, Tuple
import re

def _clean_text(text: str) -> str:
    if not text:
        return ""
    t = re.sub(r"\s+", " ", text)
    return t.strip()

def _extract_from_pdf_bytes(b: BytesIO) -> Tuple[str, List[pd.DataFrame]]:
    texts = []
    tables = []
    with pdfplumber.open(b) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            texts.append(txt)
            # extract table objects where possible
            for table in page.extract_tables() or []:
                try:
                    # table[0] is header row if present
                    if len(table) > 1 and all(isinstance(h, (str,)) for h in table[0]):
                        df = pd.DataFrame(table[1:], columns=table[0])
                    else:
                        df = pd.DataFrame(table)
                    tables.append(df)
                except Exception:
                    tables.append(pd.DataFrame(table))
    return "\n".join(texts), tables

def _extract_from_excel_bytes(b: BytesIO) -> Tuple[str, List[pd.DataFrame]]:
    tables = []
    texts = []
    # Read all sheets
    xls = pd.read_excel(b, sheet_name=None)
    for sheet_name, df in xls.items():
        tables.append(df)
        texts.append(f"Sheet: {sheet_name}\n" + df.to_string(index=False))
    return "\n\n".join(texts), tables

def parse_files(uploaded_files) -> Tuple[str, List[pd.DataFrame]]:
    """
    Input: list of Streamlit UploadedFile objects
    Output: combined extracted text (string), list of DataFrames found
    """
    # print("Total extracted characters:", sum(len(t) for t in all_texts))
    all_texts = []
    all_tables: List[pd.DataFrame] = []
    for f in uploaded_files:
        raw = f.read()
        lower_name = f.name.lower()
        try:
            if lower_name.endswith(".pdf"):
                text, tables = _extract_from_pdf_bytes(BytesIO(raw))
            elif lower_name.endswith((".xls", ".xlsx")):
                text, tables = _extract_from_excel_bytes(BytesIO(raw))
            else:
                text = f"Unsupported file type: {f.name}"
                tables = []
        except Exception as e:
            text = f"Error extracting {f.name}: {e}"
            tables = []
        cleaned = _clean_text(text)
        if cleaned:
            all_texts.append(cleaned)
        all_tables.extend(tables)
    combined = "\n\n".join(all_texts)
    return combined, all_tables
