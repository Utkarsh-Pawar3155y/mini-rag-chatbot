from pypdf import PdfReader

# Open the PDF
reader = PdfReader("data/dbms.pdf")

print(f"Total Pages: {len(reader.pages)}")

# Read every page
for page_number, page in enumerate(reader.pages):

    text = page.extract_text()

    print("=" * 50)
    print(f"Page {page_number + 1}")
    print("=" * 50)

    print(text)