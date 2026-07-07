import os
import io
import numpy as np
import onnxruntime as ort
import requests
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image
from apscheduler.schedulers.background import BackgroundScheduler

app = Flask(__name__)
CORS(app)  # Inaruhusu frontend kuwasiliana na backend bila blockages

# 1. Njia ya faili la ONNX (Imebadilishwa ili isome folda la mradi Render)
# Weka faili lako la 'facial_recognition_mobilenet.onnx' folda moja na hii app.py
MODEL_PATH = os.path.join(os.path.dirname(__file__), "facial_recognition_mobilenet.onnx")

# Pakia ONNX Session mara moja tu wakati server inaanza
print("Inapakia ONNX model... Tafadhali subiri...")
try:
    session = ort.InferenceSession(MODEL_PATH)
    input_name = session.get_inputs()[0].name
    print("Model imepakiwa vizuri na iko tayari!")
except Exception as e:
    print(f"Kosa la upakiaji wa model: {e}")
    session = None

# 2. Orodha ya majina ya watu 20
CLASS_NAMES = [
    'Amani', 'Athumani', 'Bakari', 'Baraka', 'Elisha', 
    'Faraja', 'Frank', 'Gasper', 'Hamisi', 'Iddi', 
    'Isack', 'Jumanne', 'Kelvin', 'Neema', 'Said', 
    'Shabani', 'Silas', 'Subira', 'Tumaini', 'Tunu'
]

def preprocess_image(image_bytes):
    """Inasoma picha, inaibadili kuwa 224x224 na kuigeuza kuwa array ya NumPy"""
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))
    
    img_array = np.array(img, dtype=np.float32)
    img_array /= 255.0  # Rescale kama tulivyofanya wakati wa training
    
    # Badili umbo kutoka (224, 224, 3) kwenda (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# API ya Kujigonga (Keep-Alive Route)
@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({'status': 'Iko macho!', 'message': 'Keep-alive imefanikiwa.'}), 200

# 3. Njia Kuu (Home Route)
@app.route('/')
def home():
    return render_template('index.html')

# 4. Njia ya Utabiri (Prediction Route)
@app.route('/predict', methods=['POST'])
def predict():
    if session is None:
        return jsonify({'error': 'Model haijapakiwa kwenye server.'}), 500
        
    if 'image' not in request.files:
        return jsonify({'error': 'Hakuna picha iliyopokelewa.'}), 400
        
    file = request.files['image']
    try:
        image_bytes = file.read()
        input_data = preprocess_image(image_bytes)
        
        # Fanya utabiri kwa kutumia ONNX Runtime
        raw_result = session.run(None, {input_name: input_data})
        predictions = raw_result[0][0]
        
        # Pata index yenye uwezekano mkubwa
        predicted_idx = int(np.argmax(predictions))
        predicted_name = CLASS_NAMES[predicted_idx]
        confidence = float(predictions[predicted_idx]) * 100
        
        return jsonify({
            'success': True,
            'name': predicted_name,
            'confidence': f"{confidence:.2f}%"
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Mfumo wa kuzuia server isilale (Self-Ping Scheduler)
def keep_alive_ping():
    # Hapa weka link ya mradi wako utakayoipata Render baada ya ku-deploy
    RENDER_APP_URL = os.environ.get("RENDER_EXTERNAL_URL", "http://localhost:5000")
    try:
        url = f"{RENDER_APP_URL.rstrip('/')}/ping"
        requests.get(url, timeout=10)
        print("Ping imetumwa kikamilifu ili server isilale!")
    except Exception as e:
        print(f"Ping imefeli (kawaida kama bado ipo localhost): {e}")

# Washa scheduler ya kupiga ping kila baada ya dakika 10
scheduler = BackgroundScheduler()
scheduler.add_job(func=keep_alive_ping, trigger="interval", minutes=10)
scheduler.start()

if __name__ == '__main__':
    # Render inahitaji port isomeke kutoka kwenye 'Environment Variables'
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)