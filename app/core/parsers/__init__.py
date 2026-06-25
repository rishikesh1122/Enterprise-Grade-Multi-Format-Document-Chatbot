"""Document parser abstractions."""

from abc import ABC, abstractmethod
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


class BaseParser(ABC):
  @abstractmethod
  def parse(self, file_path: Path) -> str:
    """Extract raw text from a document."""

  def _read_bytes(self, file_path: Path) -> bytes:
    return file_path.read_bytes()


class PDFParser(BaseParser):
  def parse(self, file_path: Path) -> str:
    content = self._parse_pypdf(file_path)
    if content.strip():
      return content

    content = self._parse_pymupdf(file_path)
    if content.strip():
      logger.info("pdf_pymupdf_fallback", file=file_path.name)
      return content

    content = self._parse_ocr(file_path)
    if content.strip():
      logger.info("pdf_ocr_fallback", file=file_path.name)
      return content

    logger.warning("pdf_no_text_extracted", file=file_path.name)
    return ""

  def _parse_pypdf(self, file_path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    pages: list[str] = []
    for page in reader.pages:
      text = page.extract_text()
      if text:
        pages.append(text.strip())
    content = "\n\n".join(pages)
    logger.info("pdf_parsed", file=file_path.name, pages=len(reader.pages), chars=len(content))
    return content

  def _parse_pymupdf(self, file_path: Path) -> str:
    try:
      import fitz
    except ImportError:
      return ""

    doc = fitz.open(str(file_path))
    pages: list[str] = []
    for page in doc:
      text = page.get_text("text")
      if text and text.strip():
        pages.append(text.strip())
    doc.close()
    return "\n\n".join(pages)

  def _parse_ocr(self, file_path: Path) -> str:
    try:
      import fitz
      import pytesseract
      from PIL import Image
    except ImportError:
      return ""

    doc = fitz.open(str(file_path))
    pages: list[str] = []
    for page in doc:
      try:
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        text = pytesseract.image_to_string(img)
        if text and text.strip():
          pages.append(text.strip())
      except Exception as exc:
        logger.warning("pdf_ocr_page_failed", error=str(exc))
        continue
    doc.close()
    return "\n\n".join(pages)


class DOCXParser(BaseParser):
  def parse(self, file_path: Path) -> str:
    from docx import Document

    doc = Document(str(file_path))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    for table in doc.tables:
      for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
        if cells:
          paragraphs.append(" | ".join(cells))

    content = "\n".join(paragraphs)
    logger.info("docx_parsed", file=file_path.name, paragraphs=len(paragraphs))
    return content


class XLSXParser(BaseParser):
  def parse(self, file_path: Path) -> str:
    from openpyxl import load_workbook

    wb = load_workbook(str(file_path), read_only=True, data_only=True)
    sheet_names = list(wb.sheetnames)
    sections: list[str] = []

    for sheet_name in sheet_names:
      sheet = wb[sheet_name]
      rows: list[str] = []
      for row in sheet.iter_rows(values_only=True):
        cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
        if cells:
          rows.append(" | ".join(cells))
      if rows:
        sections.append(f"Sheet: {sheet_name}\n" + "\n".join(rows))

    wb.close()
    content = "\n\n".join(sections)
    logger.info("xlsx_parsed", file=file_path.name, sheets=len(sheet_names))
    return content


PARSER_REGISTRY: dict[str, BaseParser] = {
  "pdf": PDFParser(),
  "docx": DOCXParser(),
  "xlsx": XLSXParser(),
}


def get_parser(file_extension: str) -> BaseParser:
  ext = file_extension.lower().lstrip(".")
  if ext not in PARSER_REGISTRY:
    raise ValueError(f"Unsupported format: {ext}. Supported: pdf, docx, xlsx")
  return PARSER_REGISTRY[ext]
