from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename
from PIL import Image
import onnxruntime as ort
import numpy as np
import os
import base64
from io import BytesIO

UPLOAD_FOLDER = 'static/file/'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = os.environ.get('SECRET_KEY', 'default_fallback_secret_key_12984')

# Warm load the model globally to optimize inference latency and memory usage
# Supports local ONNX model or dynamic downloading from environment variable MODEL_URL to /tmp
model_name = 'model_inception.onnx'
local_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), model_name)

if os.path.exists(local_path):
    model_path = local_path
    print(f"Loading local model from {model_path}")
else:
    model_path = os.path.join('/tmp', model_name)
    if not os.path.exists(model_path):
        model_url = os.environ.get('MODEL_URL')
        if not model_url:
            raise ValueError(f"Model file '{model_name}' not found locally and MODEL_URL environment variable is not set.")
        print(f"Downloading model from {model_url}...")
        import urllib.request
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        urllib.request.urlretrieve(model_url, model_path)
        print("Download complete.")
    print(f"Loading model from temp path {model_path}")

ort_session = ort.InferenceSession(model_path)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/validate', methods=['POST', 'GET'])
def validate():
    if request.method == 'POST':
        if request.form.get('uname') == 'admin' and request.form.get('upass') == '123':
            session['user'] = 'admin'
            return redirect(url_for('upload'))
        else:
            return render_template('login.html', msg='Invalid credentials')
    elif request.method == 'GET':
        if 'user' in session:
            return redirect(url_for('upload'))
        msg = request.args.get('msg', 'Please login')
        return render_template('login.html', msg=msg)

@app.route('/upload', methods=['POST', 'GET'])
def upload():
    if 'user' not in session:
        return redirect(url_for('validate', msg='Please login to access the upload portal.'))
        
    if request.method == 'POST':
        # The pre-trained model contains 6 output classes due to the 'train/output' folder
        # being included in the flow_from_directory step during training.
        # Index 4 corresponds to 'output' (data leakage), and Index 5 is 'VeryMildDemented'.
        classes = [
            'Mild Demented',
            'Moderate Demented',
            'Non Demented',
            'Normal',
            'Inconclusive (Augmentation Artifact)',
            'Very Mild Demented'
        ]
        
        if 'filename' not in request.files:
            return redirect(request.url)
            
        file1 = request.files['filename']
        if file1.filename == '':
            return redirect(request.url)
            
        if file1 and allowed_file(file1.filename):
            # Read image file in memory to prevent writing to read-only serverless filesystem
            file_bytes = file1.read()
            
            # Run Deep Learning model prediction
            img = Image.open(BytesIO(file_bytes))
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img_resized = img.resize((224, 224), Image.Resampling.NEAREST)
            img_array = np.array(img_resized, dtype=np.float32)
            img_processed = np.expand_dims(img_array, axis=0)
            img_processed /= 255.0
            
            input_name = ort_session.get_inputs()[0].name
            output_name = ort_session.get_outputs()[0].name
            prediction = ort_session.run([output_name], {input_name: img_processed})[0]
            index = np.argmax(prediction)
            
            result = "Unknown"
            if index < len(classes):
                result = str(classes[index]).strip().title()
            
            # Encode image bytes to base64 Data URI for rendering inline in HTML
            encoded_img = base64.b64encode(file_bytes).decode('utf-8')
            mime_type = file1.content_type or 'image/jpeg'
            img_src = f"data:{mime_type};base64,{encoded_img}"
                
            return render_template('prediction_result.html', msg=result, src=img_src, view='style=display:block', view1='style=display:none')
            
    return render_template('index.html')

@app.route('/prediction_result')
def prediction_result():
    if 'user' not in session:
        return redirect(url_for('validate', msg='Please login to access this page.'))
    result = request.args.get('result')
    image_url = request.args.get('image_url')
    return render_template('prediction_result.html', msg=result, src=image_url)

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(debug=True, port=6074)
