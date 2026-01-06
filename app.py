from flask import Flask, request, render_template
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import os

app = Flask(__name__)
model = load_model("model/wafer_defect_cnn.h5")

#converting softmax outputs(indices) to human readable labels
classes = list(['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Near-full', 'Random', 'Scratch'])

def preprocess(img,save_path):
    img = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (224,224))
    cv2.imwrite(save_path, img)
    img = img / 255.0
    img = img.reshape(1,224,224,1)
    return img

@app.route("/", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        file = request.files['image']
        image = "static/upload.png"
        # path = "static/upload.png"
        file.save(image)

        img = preprocess(image,save_path='static/processed.png')
        pred = model.predict(img)[0]
        top3_pred = pred.argsort()[-3:][::-1]
        predictions=[]
        for i in top3_pred:
            predictions.append((classes[i],float(pred[i]*100)))
        return render_template("index.html", result=predictions,summary=classes[np.argmax(pred)])
    
    return render_template("index.html")

@app.post('/save')
def save():
    file = request.files['image']
    label = request.form.get('defect')
    image='uploads/original/'+file.filename
    file.save(image)
    path = f"uploads/labeled/{label}/{file.filename}"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img=preprocess(image,save_path=path)

    return "Image saved successfully"

if __name__ == "__main__":
    app.run(debug=True)
