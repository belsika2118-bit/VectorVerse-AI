import pytest

from app.services.document_parser import DocumentError, extract_text, safe_filename


def test_text_and_markdown_are_cleaned():
    text = extract_text("a.md", b"\xef\xbb\xbf# Title\r\n\r\n\r\n\r\nBody\x00 text  \n")
    assert text == "# Title\n\nBody text"


def test_bad_inputs_are_rejected():
    with pytest.raises(DocumentError):
        extract_text("a.exe", b"hello")
    with pytest.raises(DocumentError):
        extract_text("a.txt", b"\xff\xfe\x00bad")
    with pytest.raises(DocumentError):
        extract_text("a.txt", b"   \n\n  ")
    with pytest.raises(DocumentError):
        extract_text("a.txt", b"x" * 500_001)


def test_filenames_lose_their_folders():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("C:\\temp\\notes.txt") == "notes.txt"
    assert safe_filename("") == "upload"


def test_pdf_errors_are_friendly():
    pypdf = pytest.importorskip("pypdf")
    import io

    with pytest.raises(DocumentError):
        extract_text("a.pdf", b"this is not a pdf")
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(DocumentError, match="No text"):
        extract_text("blank.pdf", buffer.getvalue())