from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import io
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load model
model = load_model("cattle_breed_model.h5")
BREED_CLASSES = ["Jersey", "Holstein", "Gir", "Sahiwal", "Brown Swiss"]

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in production, use your Netlify URL
    allow_methods=["*"],
    allow_headers=["*"],
)

def preprocess_image(image: Image.Image, target_size=(224,224)):
    image = image.convert("RGB")
    image = image.resize(target_size)
    image_array = img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)
    image_array /= 255.0
    return image_array

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)
        breed = BREED_CLASSES[np.argmax(predictions[0])]
        return JSONResponse(content={"breed": breed})
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
