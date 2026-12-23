# Fasal Rog Pehchan 
An AI- powered web application designed to help farmers detect crop diseases from leaf images and recive instant, actionable treatment advice in Hindi (text + voice output ).

---

## Problem Statement
Farmers in rular areas often struggle to identify crop diseases at an early stage and do not have immediate access to agricultural experts. Delayed or incorrect treaatment leads to significant crop loss: This project provides an easy-to use visiual and voice-assisted solution in local Hindi language.

--

## Key Features 
-**Instant diseases Detection :** Uses a Deep Learning CNN model(**MobileNet V2** with Transfer Learning) to classify potato leaf diseases(`Early Blight`,`Late Blight`,and `Healhty `).
-**Hindi Advisory:**Displayes disease symptomps, medicine name, and exact dosage instruction in simple Hindi.
-**Voice Assistance (Text-to Speech):** Converts the dignosis and remedy into natural Hindi audio using `gTTS`so farmers can lisent to the advice easily.
-**User-Friendly Interaface:**Built with **Streamlit** for fast image uploading and mobile-friendly access.

--

## Tech Stack
- **Programming Language:** Python 3.13
- **Deep Learning Framework:** TensorFlow / Keras (MobileNetV2)
- **Web Framework:** Streamlit
- **Image Processing:** Pillow (PIL), NumPy
- **Text-to-Speech:** gTTS (Google Text-to-Speech)
- **Dataset:** PlantVillage Dataset (Potato Leaf Classes)Classes)

---

## 📂 Project Structure
```text
fasal-rog-pehchan/
│
├── dataset/                  # Training & validation images + training script
│   ├── Potato___Early_blight/
│   ├── Potato___Late_blight/
│   ├── Potato___healthy/
│   └── train_model.py        # Script to train MobileNetV2 CNN model
│
├── model/                    # Saved trained model
│   └── crop_disease_model.h5
│
├── app.py                    # Streamlit web application with Hindi voice output
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 🚀 How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com
cd fasal-rog-pehchan
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Or manually install: `pip install tensorflow streamlit pillow numpy gTTS scipy`)*

### 3. Train the Model (Optional)
If you want to retrain the model on your own dataset:
```bash
python dataset/train_model.py
```

### 4. Run the Web Application
```bash
streamlit run app.py
```
Open your browser and go to `http://localhost:8501`.

---

## 🔮 Future Scope
- Add support for more crops (Tomato, Wheat, Maize, Rice).
- Integrate regional dialects (Bhojpuri, Awadhi, Marathi) for voice output.
- Deploy as an Android mobile app with offline inference support.

---

## 👨‍💻 Author
**Arvind Pal**


