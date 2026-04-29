# 🛡️ SpamShield AI — Email Spam Detection Using BERT

SpamShield AI is a production-ready, full-stack spam detection platform. It uses a fine-tuned **BERT (Bidirectional Encoder Representations from Transformers)** model to analyze emails with high precision, providing real-time insights into tokenization, lemmatization, and spam indicators.

![Project Preview](https://raw.githubusercontent.com/Mayur303/SpamShield---Email-Spam-detection-AI/main/preview.png) *(Placeholder: Add your screenshot here!)*

## ✨ Key Features

- **🧠 BERT-Powered Detection**: Leverages `bert-base-uncased` for state-of-the-art NLP classification.
- **⚡ Real-time API**: Fast and responsive backend built with **FastAPI**.
- **🔍 Deep Insights**: Visualizes the NLP pipeline:
  - **WordPiece Tokenization** (BERT style)
  - **Lemmatization** (NLTK/WordNet)
  - **Indicator Extraction** (Keyword severity analysis)
- **🎨 Premium UI/UX**: Modern glassmorphism design with:
  - Floating particle background
  - Dynamic scanning animations
  - Smooth dark/light mode transitions
  - Interactive gauges and confidence bars

## 🛠️ Technology Stack

- **Frontend**: HTML5, CSS3 (Vanilla), JavaScript (ES6+)
- **Backend**: Python 3.10+, FastAPI, Uvicorn
- **Machine Learning**: PyTorch, Transformers (HuggingFace), Scikit-learn
- **NLP Utilities**: NLTK (WordNet, Lemmatizer), Pandas, NumPy

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/Mayur303/SpamShield---Email-Spam-detection-AI.git
cd SpamShield---Email-Spam-detection-AI
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
Start the FastAPI server:
```bash
python app.py
```
The application will be available at **http://localhost:8000**.

> **Note**: On first run, the server will start in **Mock Mode** if no trained model is found in the `./model` directory.

### 4. Training (Optional)
To train the BERT model on the Enron dataset (`emails.csv`):
```bash
python train.py
```
*Requires a high-end CPU or NVIDIA GPU for reasonable training times.*

## 📂 Project Structure

- `index.html` - The modern frontend interface.
- `app.js` - Client-side logic and API integration.
- `app.py` - FastAPI backend and model inference logic.
- `train.py` - Training pipeline for the BERT model.
- `style.css` - Custom premium styling system.
- `requirements.txt` - Python package dependencies.

## 📄 License
This project is licensed under the MIT License.
