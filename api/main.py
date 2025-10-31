from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf

app = FastAPI()
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

VEG_MODEL = tf.keras.models.load_model("../saved_models/all_vegetables_model.keras")
VEG_CLASS_NAMES = ["Apple","Banana","Carrot","Cauliflower","Eggplant","Orange","Pepper_bell","Potato","Tomato"]

DISEASE_MODELS = {
    "Apple": tf.keras.models.load_model("../saved_models/Apple_model.keras"),
    "Banana": tf.keras.models.load_model("../saved_models/Banana_model.keras"),
    "Carrot": tf.keras.models.load_model("../saved_models/carrot_model.keras"),
    "Cauliflower": tf.keras.models.load_model("../saved_models/Cauliflower_model.keras"),
    "Eggplant": tf.keras.models.load_model("../saved_models/Eggplant_bell_model.keras"),
    "Orange": tf.keras.models.load_model("../saved_models/Orange_bell_model.keras"),
    "Pepper_bell": tf.keras.models.load_model("../saved_models/pepper_bell_model.keras"),
    "Potato": tf.keras.models.load_model("../saved_models/my_potato_model.keras"),
    "Tomato": tf.keras.models.load_model("../saved_models/Tomato_leaf_model2.keras"),
}

DISEASE_CLASS_NAMES = {
    "Apple": ["Apple__Healthy", "Apple__Rotten"],
    "Banana": ["Banana__Healthy", "Banana__Rotten"],
    "Carrot": ["Carrot__Healthy", "Carrot__Rotten"],
    "Cauliflower": ["Cauliflower__Healthy", "Cauliflower__Rotten"],
    "Eggplant": ["Eggplant_Healthy_Leaf","Eggplant_Insect_Pest_Disease","Eggplant_Leaf_Spot_Disease","Eggplant_Mosaic_Virus_Disease","Eggplant_Small_Leaf_Disease","Eggplant_White_Mold_Disease","Eggplant_Wilt_Disease"],
    "Orange": ["Orange__Healthy", "Orange__Rotten"],
    "Pepper_bell": ["Pepper__bell___Bacterial_spot","Pepper__bell___healthy"],
    "Potato": ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"],
    "Tomato": ["Tomato_Bacterial_spot","Tomato_Early_blight","Tomato_Late_blight","Tomato_Leaf_Mold","Tomato_Septoria_leaf_spot","Tomato_Spider_mites_Two_spotted_spider_mite","Tomato__Target_Spot","Tomato__Tomato_YellowLeaf__Curl_Virus","Tomato__Tomato_mosaic_virus","Tomato_healthy"]
}
IMAGE_SIZE=256
@app.get("/ping")
async def ping():
    return "hello"

def read_file_as_image(data) -> np.ndarray:
    image = Image.open(BytesIO(data))
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    image_array = np.array(image)

    if image_array.shape[2] == 4:
        image_array = image_array[..., :3] 

    return image_array

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):
    image = read_file_as_image(await file.read())
    img_batch = np.expand_dims(image, 0)

    veg_predictions = VEG_MODEL.predict(img_batch)
    veg_confidence = np.max(veg_predictions[0])
    predicted_vegetable = VEG_CLASS_NAMES[np.argmax(veg_predictions[0])]

    model_to_use = DISEASE_MODELS[predicted_vegetable]
    disease_names = DISEASE_CLASS_NAMES[predicted_vegetable]
    
    disease_predictions = model_to_use.predict(img_batch)
    disease_confidence = np.max(disease_predictions[0])

    predicted_class_string = disease_names[np.argmax(disease_predictions[0])]

    if "___" in predicted_class_string:
        predicted_disease = predicted_class_string.split("___")[1]
    elif "__" in predicted_class_string:
        predicted_disease = predicted_class_string.split("__")[1]
    else:
        predicted_disease = predicted_class_string

    if "healthy" in predicted_disease.lower():
        predicted_disease = "healthy"

    return {
        'vegetable': predicted_vegetable,
        'vegetable_confidence': float(veg_confidence),
        'disease': predicted_disease,
        'disease_confidence': float(disease_confidence)
    }


if __name__ == "__main__":
    uvicorn.run(app, host='localhost', port=8000)