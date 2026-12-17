"""Builds the course PDF from course.src.html.

It expands the maths shorthand into course.html (@w5 becomes an italic w with a small 5, @blame_o1 becomes
"blame" with a small o1, and so on), prints course.html to PDF with Microsoft Edge, fills in the page numbers on
the contents page, and adds bookmarks and metadata.

Needs Microsoft Edge and two Python packages:  pip install pymupdf pypdf
Usage, from the project folder:                python docs/course/build.py
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import fitz  # PyMuPDF
from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
SRC = HERE / "course.src.html"
HTML = HERE / "course.html"
PDF = HERE.parent / "neural-network-course.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PROFILE = tempfile.mkdtemp(prefix="course-edge-")


def expand(html):
    head, body = html.split("<body>", 1)
    body = re.sub(r"@(blame|slope|total)_([a-z])(\d+)", r'<span class="q">\1</span><sub><i>\2</i>\3</sub>', body)
    body = re.sub(r"@(rate|sigmoid)\b", r'<span class="q">\1</span>', body)
    body = re.sub(r"@([A-Za-z])(\d*)", lambda m: f"<i>{m.group(1)}</i>" + (f"<sub>{m.group(2)}</sub>" if m.group(2) else ""), body)
    assert "@" not in body, body[body.index("@") - 60: body.index("@") + 60]
    return head + "<body>" + body


def print_pdf(out):
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", f"--user-data-dir={PROFILE}", "--no-pdf-header-footer",
                    "--print-to-pdf-no-header", f"--print-to-pdf={out}", HTML.resolve().as_uri()],
                   check=True, capture_output=True, timeout=180)


def section_pages(pdf_path):
    """Maps each contents entry's target id to its 1-based page, using the links on the contents page."""
    doc = fitz.open(pdf_path)
    targets = []
    for link in doc[1].get_links():
        if link.get("page") is not None and link["page"] >= 0:
            targets.append((link["from"].y0, link["page"] + 1))
    targets.sort()
    doc.close()
    return [page for _, page in targets]


html = expand(SRC.read_text(encoding="utf-8"))
ids = re.findall(r'data-for="([^"]+)"', html)
HTML.write_text(html, encoding="utf-8")
tmp = PDF.with_suffix(".tmp.pdf")
print_pdf(tmp)
pages = section_pages(tmp)
assert len(pages) == len(ids), (pages, ids)
for sid, page in zip(ids, pages):
    html = html.replace(f'<span class="pg" data-for="{sid}"></span>', f'<span class="pg" data-for="{sid}">{page}</span>')
HTML.write_text(html, encoding="utf-8")
print_pdf(tmp)
assert section_pages(tmp) == pages, "page numbers moved after filling the contents"

titles = re.findall(r'<a href="#[^"]+"><span class="num">([^<]*)</span><span class="t">([^<]+)</span>', html)
reader = PdfReader(tmp)
writer = PdfWriter()
writer.append(reader, import_outline=False)
writer.add_outline_item("Cover", 0)
writer.add_outline_item("Contents", 1)
for (num, title), page in zip(titles, pages):
    num = num.replace("&nbsp;", "").strip()
    label = title if not num else (f"Appendix {num}: {title}" if num.isalpha() else f"{num}. {title}")
    writer.add_outline_item(label, page - 1)
writer.add_metadata({"/Title": "Neural Networks from Scratch: a plain-algebra course",
                     "/Author": "Brian Lukonsolo",
                     "/Subject": "A hands-on course on backpropagation with the Single Layer Neural Network program",
                     "/Keywords": "neural network, backpropagation, sigmoid, gradient descent, Java, course"})
writer.page_mode = "/UseOutlines"
with open(PDF, "wb") as f:
    writer.write(f)
tmp.unlink()
print("pages:", len(reader.pages), "| sections:", dict(zip(ids, pages)))
print("written:", PDF)
shutil.rmtree(PROFILE, ignore_errors=True)
