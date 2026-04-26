import cv2
import numpy as np
import easyocr
import ollama

# Initialize the OCR reader (Eye)
reader = easyocr.Reader(['en'])

def preprocess_for_ocr(image_path):
    """Cleans the image to make text stand out."""
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # 1. Convert to Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Binarization (Black and White)
    # This removes background colors/photos that confuse the AI
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh

def get_wingman_advice(image_path):
    """The main pipeline: Clean -> Read -> Think -> Reply."""
    
    # 1. Clean the image
    cleaned_img = preprocess_for_ocr(image_path)
    
    if cleaned_img is None:
        return "❌ Error: Could not load the image. Check the file path!"

    # 2. Extract text from the cleaned image
    # Note: We pass the 'cleaned_img' variable, not the 'image_path'
    results = reader.readtext(cleaned_img, detail=0)
    extracted_text = " ".join(results)
    
    print(f"👀 Extracted Text: {extracted_text}")

    if not extracted_text.strip():
        return "⚠️ I couldn't find any text. Try a clearer screenshot!"

    # 3. Send to your fine-tuned Ollama model (Brain)
    prompt = f"Analyze this dating app text: '{extracted_text}'. Give me a witty reply."
    
    try:
        response = ollama.generate(model='wingman', prompt=prompt)
        return response['response']
    except Exception as e:
        return f"❌ Ollama Error: {str(e)}"

# --- Execution ---
# result = get_wingman_advice('your_screenshot.jpg')
# print(result)