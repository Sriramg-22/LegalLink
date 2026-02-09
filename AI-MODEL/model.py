# Step 1: Install required libraries
!pip install pytesseract
!pip install tesseract-ocr -y
!pip install pandas
!pip install opencv-python
!pip install matplotlib

# Step 2: Import libraries
import pytesseract
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import files
from PIL import Image
import io
import zipfile
import os
import re
import numpy as np

# Step 3: Upload the FIR image
print("📤 Upload the FIR image (e.g., .jpg or .png):")
uploaded_image = files.upload()

# Step 4: Define OCR Preprocessing Function
def preprocess_image(image):
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # Resize to enhance small text
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)

    # Reduce noise while preserving edges
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)

    # Adaptive thresholding for local contrast enhancement
    thresh = cv2.adaptiveThreshold(
        filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # Morphological closing to reduce noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    morphed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    return Image.fromarray(morphed)

# Step 5: Extract text using OCR
extracted_text = ""
for image_name in uploaded_image.keys():
    img = Image.open(io.BytesIO(uploaded_image[image_name]))
    preprocessed_img = preprocess_image(img)

    # Optional: Save processed image to verify output
    preprocessed_img.save("processed_output.png")

    text = pytesseract.image_to_string(preprocessed_img)
    extracted_text += text

    print("\n📄 Extracted Text from FIR:\n")
    print(text)

# Step 6: Extract IPC sections using regex
section_pattern = r'\b(?:section|sec\.?|u/s|under section)[^\d]{0,5}(\d{2,4})\b'
section_matches = re.findall(section_pattern, extracted_text, re.IGNORECASE)
detected_sections = sorted(set(section_matches))  # remove duplicates & sort

print("\n🕵️ Detected IPC Sections from FIR Text:", ', '.join(detected_sections))

# Step 7: Upload the ZIP file containing the IPC dataset
print("\n📦 Upload the penalcode.zip file:")
uploaded_zip = files.upload()

# Step 8: Extract ZIP and load CSV
for zip_name in uploaded_zip:
    with zipfile.ZipFile(zip_name, 'r') as zip_ref:
        zip_ref.extractall("ipc_dataset")
        print("✅ IPC dataset extracted.")

ipc_path = "ipc_dataset/ipc_sections.csv"
ipc_df = pd.read_csv(ipc_path)

# Normalize 'Section' column
ipc_df['Section'] = ipc_df['Section'].astype(str).str.replace('IPC_', '', regex=False)

# Step 9: Match extracted sections with IPC dataset
matched_sections = ipc_df[ipc_df['Section'].isin(detected_sections)]

# Step 10: Recommend lawyer type
def suggest_lawyer(offense):
    offense = offense.lower()
    if any(word in offense for word in ['murder', 'assault', 'homicide', 'violence']):
        return "Criminal Lawyer"
    elif any(word in offense for word in ['rape', 'sexual']):
        return "Sexual Offense Specialist / Criminal Lawyer"
    elif any(word in offense for word in ['property', 'cheating', 'fraud', 'forgery']):
        return "Property or Criminal Lawyer"
    elif any(word in offense for word in ['harassment', 'dowry', 'domestic']):
        return "Family Lawyer"
    elif any(word in offense for word in ['corruption', 'bribe']):
        return "Anti-Corruption Lawyer"
    else:
        return "General Criminal Lawyer"

matched_sections['Recommended Lawyer'] = matched_sections['Offense'].apply(suggest_lawyer)

# Step 11: Display results
print("\n🔍 IPC Section Analysis Based on FIR:\n")
if matched_sections.empty:
    print("⚠️ No IPC sections from the FIR matched the dataset.")
else:
    for idx, row in matched_sections.iterrows():
        print(f"📘 Section {row['Section']}")
        print(f"🔹 Offense           : {row['Offense']}")
        print(f"🔸 Punishment        : {row['Punishment']}")
        print(f"📝 Description       : {row['Description']}")
        print(f"⚖️ Recommended Lawyer: {row['Recommended Lawyer']}")
        print("-" * 80)

