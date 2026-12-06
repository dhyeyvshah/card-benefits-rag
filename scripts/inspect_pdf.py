"""Print each line of a PDF with its page, font size, and bold flag."""
import sys
import pymupdf

path = sys.argv[1]
max_pages = int(sys.argv[2]) if len(sys.argv) > 2 else 3

doc = pymupdf.open(path)
print(f"{path}: {len(doc)} pages\n")

for page_num, page in enumerate(doc, start=1):
    if page_num > max_pages:
        break
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if not text:
                continue
            span = line["spans"][0]
            bold = "B" if span["flags"] & 16 else " "
            print(f"p{page_num:<3} {span['size']:5.1f} {bold}  {text[:90]}")