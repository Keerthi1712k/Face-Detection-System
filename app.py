import cv2
import os
import pandas as pd
from taipy.gui import Gui, notify

# --- 1. INITIAL STATE ---
content = None
processed_image = None
num_faces = 0
# New state for the Chart
face_data = pd.DataFrame({"Subject": [], "Confidence": []})

# --- 2. LOGIC FUNCTIONS ---
def detect_faces(state):
    xml_path = "haarcascade_frontalface_default.xml"
    if not os.path.exists(xml_path):
        notify(state, "error", "Configuration missing.")
        return

    face_cascade = cv2.CascadeClassifier(xml_path)
    img = cv2.imread(state.content)
    if img is None: return
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 9, minSize=(30, 30))
    
    # Subject data for the chart
    confidences = []
    subjects = []

    for i, (x, y, w, h) in enumerate(faces):
        # UPDATED: Face detection box is now BLACK
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 0), 4)
        subjects.append(f"Subject {i+1}")
        confidences.append(90 - (i * 2)) # Simulated confidence data for UI

    cv2.imwrite("result.png", img)
    state.processed_image = "result.png"
    state.num_faces = len(faces)
    
    # Update the Bar Chart data
    state.face_data = pd.DataFrame({"Subject": subjects, "Confidence": confidences})
    notify(state, "success", f"Analysis complete: {len(faces)} subjects found.")

def reset_app(state):
    state.content = None
    state.processed_image = None
    state.num_faces = 0
    state.face_data = pd.DataFrame({"Subject": [], "Confidence": []})

# --- 3. THE ANALYTICAL INTERFACE ---
page = """
<|part|class_name=text-center|
<br/>
# IMAGE ANALYSIS SYSTEM
<p style="color: #231F20;">23UCS118</p>
|>

<|layout|columns=350px 1|gap=30px|
<|part|class_name=card|
### Controls
<|{content}|file_selector|label=Upload Image|on_action=detect_faces|>

<br/>
**Subjects Identified:** <|{num_faces}|text|>
<br/><br/>

<|Reset System|button|on_action=reset_app|>

<br/><hr/><br/>

### Confidence Metrics
<|{face_data}|chart|type=bar|x=Subject|y=Confidence|color=#5E548E|>
|>

<|part|class_name=card|
<|layout|columns=1 1|gap=20px|
<|part|
### Source
<|{content}|image|width=100%|>
|>
<|part|
### Output
<|{processed_image}|image|width=100%|>
|>
|>
|>
|>
"""

# --- 4. STYLEKIT & DARKER CONTRAST ---
stylekit = {
    "color_primary": "#231F20",      # Solid Black/Charcoal for primary buttons
    "color_secondary": "#5E548E",    # Plum for accents
    "background_color": "#F9F9F9",   # Neutral light grey
    "surface_color": "#FFFFFF",      # Pure White cards
    "font_family": "Georgia, serif"
}

custom_css = """
.text-center { text-align: center; }
h1 { font-weight: 800; letter-spacing: 2px; color: #231F20; }
.card {
    background-color: #FFFFFF !important;
    padding: 30px;
    border-radius: 0px; /* Sharp edges for a technical feel */
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    border: 1px solid #EEE;
}
.taipy-button {
    border-radius: 0px !important;
    font-weight: 700 !important;
}
"""

if __name__ == "__main__":
    Gui(page=page).run(stylekit=stylekit, css=custom_css, dark_mode=False, port=5001)
