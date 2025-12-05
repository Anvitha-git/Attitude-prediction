# Attitude Detector

## Project Description
The Attitude Detector is a machine learning-based application designed to classify text into four distinct categories: Polite, Rude, Neutral, and Sarcastic. This project leverages Python, Streamlit, and machine learning libraries to preprocess data, train models, and provide an interactive user interface for predictions. It is a practical tool for analyzing the tone of textual data, which can be useful in various domains such as customer service, social media monitoring, and content moderation.

---

## Features
- **Single Message Prediction**: Classify the attitude of a single text input.
- **Batch Prediction**: Upload a CSV file to classify multiple messages at once.
- **Visualization**: View class distribution and prediction probabilities.
- **Explainability**: Display top contributing features for predictions.

---

## Prerequisites
To run this project locally, ensure you have the following installed:
- Python 3.8 or higher
- pip (Python package manager)
- Git (optional, for version control)

---

## Installation and Setup
Follow these steps to set up and run the project on your local system:

### 1. Clone the Repository
```bash
# Clone the repository from GitHub
git clone https://github.com/username/attitude-detector.git

# Navigate to the project directory
cd attitude-detector-streamlit
```

### 2. Create and Activate a Virtual Environment
```bash
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows
.\.venv\Scripts\Activate.ps1

# On macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset
Ensure the following CSV files are present in the `data/` folder:
- `polite.csv`
- `rude.csv`
- `neutral.csv`
- `sarcastic.csv`

If these files are available, combine them into a single dataset by running:
```bash
python src/data_prep.py --combine
```
Alternatively, if you already have a combined dataset (`attitude_dataset_1000.csv`), place it in the `data/` folder.

### 5. Train the Model (Optional)
To train the model from scratch, run:
```bash
python src/train.py
```
This will save the trained model and vectorizer in the `models/` folder.

### 6. Run the Application
Start the Streamlit application by running:
```bash
streamlit run app.py
```
The application will open in your default web browser. If not, navigate to the URL displayed in the terminal (e.g., `http://localhost:8501`).

---

## Project Structure
```
attitude-detector-streamlit/
├── app.py                 # Main Streamlit application
├── src/
│   ├── data_prep.py       # Data preprocessing script
│   ├── train.py           # Model training script
│   └── utils.py           # Utility functions
├── models/                # Folder for saved models and vectorizers
├── data/                  # Folder for datasets
├── .gitignore             # Git ignore file
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

---

## Usage
### Single Message Prediction
1. Enter a message in the text box.
2. Click the "Predict Attitude" button.
3. View the predicted label, confidence score, and class probabilities.

### Batch Prediction
1. Upload a CSV file with a `text` column.
2. Click the "Process Batch" button.
3. Download the results as a CSV file.

---

## Contributing
Contributions are welcome! If you find any issues or have suggestions for improvement, feel free to open an issue or submit a pull request.

---

## License
This project is licensed under the MIT License. See the LICENSE file for details.

---

## Acknowledgments
- [Streamlit](https://streamlit.io/)
- [scikit-learn](https://scikit-learn.org/)
- [Seaborn](https://seaborn.pydata.org/)
- [Matplotlib](https://matplotlib.org/)
