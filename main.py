from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import numpy as np
import os

UPLOAD_FOLDER = 'static/file/'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Warm load the model globally to optimize inference latency and memory usage
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_inception.h5')
model = load_model(model_path)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/validate', methods=['POST', 'GET'])
def validate():
    if request.method == 'POST':
        if request.form.get('uname') == 'admin' and request.form.get('upass') == '123':
            return render_template('index.html')
        else:
            return render_template('login.html', msg='Invalid')
    elif request.method == 'GET':
        return render_template('login.html', msg='Please login')

@app.route('/upload', methods=['POST', 'GET'])
def upload():
    if request.method == 'POST':
        classes = ['MildDemented ', 'ModerateDemented ', 'NonDemented ', 'Normal ', 'VeryMildDemented ']
        
        if 'filename' not in request.files:
            return redirect(request.url)
            
        file1 = request.files['filename']
        if file1.filename == '':
            return redirect(request.url)
            
        if file1 and allowed_file(file1.filename):
            filename = secure_filename(file1.filename)
            imgfile = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Create the upload directory if it does not exist
            os.makedirs(os.path.dirname(imgfile), exist_ok=True)
            
            file1.save(imgfile)
            
            # Run Deep Learning model prediction
            img_ = image.load_img(imgfile, target_size=(224, 224, 3))
            img_array = image.img_to_array(img_)
            img_processed = np.expand_dims(img_array, axis=0)
            img_processed /= 255.
            
            prediction = model.predict(img_processed)
            index = np.argmax(prediction)
            
            result = "Unknown"
            if index < len(classes):
                result = str(classes[index]).strip().title()
                
            return render_template('prediction_result.html', msg=result, src=imgfile, view='style=display:block', view1='style=display:none')
            
    return redirect(url_for('home'))

@app.route('/prediction_result')
def prediction_result():
    result = request.args.get('result')
    image_url = request.args.get('image_url')
    return render_template('prediction_result.html', msg=result, src=image_url)

if __name__ == '__main__':
    app.run(debug=True, port=6074)
