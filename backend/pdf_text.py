"""PDFium operations must be serialized, including rendering in visual_reading."""
from threading import Lock

import pypdfium2 as pdfium
import PyPDF2

PDFIUM_LOCK = Lock()


def clean_text(text):
    # Some broken font maps yield lone UTF-16 surrogates, invalid in UTF-8 JSON.
    return text.replace("\x00", "").encode("utf-8", "replace").decode("utf-8").strip()


def read_pdf_text(file_path):
    try:
        with PDFIUM_LOCK, pdfium.PdfDocument(file_path) as pdf:
            pages = []
            for page in pdf:
                try:
                    layer = page.get_textpage()
                    try:
                        pages.append(layer.get_text_bounded())
                    finally:
                        layer.close()
                finally:
                    page.close()
            text = clean_text("\n".join(pages))
            if text:
                return text
    except Exception:
        pass
    try:
        with open(file_path, "rb") as stream:
            return clean_text("\n".join(page.extract_text() or "" for page in PyPDF2.PdfReader(stream).pages))
    except Exception:
        return ""
