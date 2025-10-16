from pypdf import PdfReader
import os
import json


def parse_pdf(pdf_path: str) -> None:

    dirname = os.path.dirname(pdf_path)
    base_name = os.path.basename(pdf_path).split('.')[0]
    output_path = os.path.join(dirname, f"{base_name}.json")
    if os.path.exists(output_path):
        return

    reader = PdfReader(pdf_path)
    print("Number of pages in document {}: {}".format(
        pdf_path, len(reader.pages)))
    data = {}
    for i in range(len(reader.pages)):
        page = reader.pages[i]
        text = page.extract_text()
        data.update({f"page_{i}": text})

    with open(output_path, "w") as f:
        json.dump(data, f, indent=4)
