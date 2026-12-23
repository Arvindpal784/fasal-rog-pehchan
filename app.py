import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from gtts import gTTS
import io

# Page setup
st.set_page_config(page_title="Fasal Rog Pehchan AI", page_icon="🌱")
st.title("🌱 फ़सल रोग पहचान (AI किसान सहायक)")
st.write("आलू के पत्ते की फोटो अपलोड करें और तुरंत बीमारी व उसका हिंदी में इलाज जानें।")

# Trained Model Load karna
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('model/crop_disease_model.h5')

model = load_my_model()

# Classes (wahi order jo training mein aaya tha: 0, 1, 2)
class_names = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']

# Hindi Ilaj aur Dawai ki Jankari
remedies = {
    'Potato___Early_blight': {
        'hindi_name': 'अगेती झुलसा रोग (Early Blight)',
        'lakshan': 'पत्तों पर छोटे भूरे रंग के गोल धब्बे बनते हैं, जो बाद में सूखने लगते हैं।',
        'ilaj': 'इसके बचाव के लिए मैन्कोज़ेब (Mancozeb 75% WP) दवा की 2 ग्राम मात्रा प्रति लीटर पानी में मिलाकर छिड़काव करें।'
    },
    'Potato___Late_blight': {
        'hindi_name': 'पछेती झुलसा रोग (Late Blight)',
        'lakshan': 'पत्तों के किनारों पर काले-भूरे पानी जैसे धब्बे पड़ते हैं और फसल तेजी से गलने लगती है।',
        'ilaj': 'तुरंत रिडोमिल गोल्ड (Metalaxyl + Mancozeb) की 2 ग्राम मात्रा प्रति लीटर पानी में घोलकर छिड़काव करें।'
    },
    'Potato___healthy': {
        'hindi_name': 'पत्ता बिल्कुल स्वस्थ है (Healthy)',
        'lakshan': 'आपकी फसल पर किसी भी प्रकार के रोग के लक्षण नहीं हैं।',
        'ilaj': 'फसल स्वस्थ है। समय-समय पर सिंचाई और संतुलित खाद देते रहें।'
    }
}

# Photo Upload Box
uploaded_file = st.file_uploader("पत्ते की साफ़ फोटो चुनें (JPG/PNG)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='अपलोड की गई फोटो', width=300)
    
    # Image ko model ke hisab se taiyar karna
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Prediction
    with st.spinner('AI पत्ते की जांच कर रहा है...'):
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions[0])
        confidence = round(100 * np.max(predictions[0]), 2)
        predicted_class = class_names[predicted_index]
        
    info = remedies[predicted_class]
    
    # Result Dikhana
    st.success(f"**पहचान:** {info['hindi_name']} (सटीकता: {confidence}%)")
    st.info(f"**लक्षण:** {info['lakshan']}")
    st.warning(f"**सुझाव और इलाज:** {info['ilaj']}")
    
    # Hindi mein bolkar sunana (Voice Output)
    speech_text = f"जांच पूरी हुई। {info['hindi_name']}। {info['lakshan']} {info['ilaj']}"
    tts = gTTS(text=speech_text, lang='hi')
    audio_bytes = io.BytesIO()
    tts.write_to_fp(audio_bytes)
    
    st.write("🔊 **किसान भाई इसे बोलकर भी सुन सकते हैं:**")
    st.audio(audio_bytes.getvalue(), format='audio/mp3')