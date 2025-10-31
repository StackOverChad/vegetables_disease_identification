# Vegetable Disease Identification Project

This project uses a Deep Learning model to identify diseases in various vegetables and fruits from images. It includes a backend API to serve the model and a simple frontend for users to upload images.

## Project Structure

-   `/api`: Contains the Python (Flask/FastAPI) backend.
    -   `main.py`: The main API file.
    -   `requirements.txt`: All Python dependencies.
-   `/frontend`: Contains the web interface.
    -   `index.html`: The main HTML file.
-   `/saved_models`: Contains the trained `.keras` models for different vegetable types.

## Datasets Used

The models were trained on data aggregated from the following sources:
-   [Eggplant Disease Recognition Dataset](https://www.kaggle.com/datasets/sujaykapadnis/eggplant-disease-recognition-dataset)
-   [Fruits and Vegetables Diseases Dataset](https://www.kaggle.com/datasets/d13gorar/fruits-and-vegetables-diseases-dataset)
-   [Plant Village Dataset](https://www.kaggle.com/datasets/adilmubashirchaudhry/plant-village-dataset)

## How to Run

### 1. Backend (API)

1.  Navigate to the `api` folder: `cd api`
2.  Install dependencies: `pip install -r requirements.txt`
3.  Run the server: `python main.py`

### 2. Frontend

1.  Open the `index.html` file in the `frontend` folder in your browser.