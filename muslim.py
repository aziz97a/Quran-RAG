# build_index.py
import torch
import pdfplumber
import pytesseract
from PIL import Image
import arabic_reshaper
from bidi.algorithm import get_display
import warnings
warnings.filterwarnings("ignore", message=".*_target_device.*deprecated.*")
from InstructorEmbedding import INSTRUCTOR
import faiss
import numpy as np

print(torch.version.cuda)             # Shows PyTorch's CUDA version (e.g., 11.8)
print(torch.cuda.is_available())      # Should be True
print(torch.cuda.get_device_name(0))  # Should show your GTX 1650


def build_index(pdf_path):
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    text_chunks = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            img = page.to_image(resolution=300).original
            text = pytesseract.image_to_string(img, lang='ara')
            reshaped_text = arabic_reshaper.reshape(text)
            bidi_text = get_display(reshaped_text)
            chunks = [bidi_text[i:i+500] for i in range(0, len(bidi_text), 500)]
            print(f"Extracted {len(chunks)} chunks from page {page.page_number}")
            text_chunks.extend(chunks)

    model = INSTRUCTOR('hkunlp/instructor-large', device='cpu')
    instruction = "Represent the document for retrieval:"

    embeddings = []
    for chunk in text_chunks:
        emb = model.encode([[instruction, chunk]])[0]
        embeddings.append(emb)

    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))

    # Save index and data for reuse
    faiss.write_index(index, "index.faiss")
    np.save("text_chunks.npy", np.array(text_chunks, dtype=object))
    with open("instruction.txt", "w", encoding="utf-8") as f:
        f.write(instruction)

    print("Index, text chunks, and instruction saved successfully.")

if __name__ == "__main__":
    build_index("book.pdf")
