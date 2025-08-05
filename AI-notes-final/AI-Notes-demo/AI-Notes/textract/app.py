from flask import Flask, request, render_template, jsonify, redirect, url_for
from deep_translator import GoogleTranslator
import os
import pytesseract
from PIL import Image
import numpy as np
import cv2
import google.generativeai as genai
from werkzeug.utils import secure_filename
import pdf2image  # To convert PDF pages to images
import re
import requests
from functools import lru_cache
import logging
from robust_autocorrect import robust_autocorrect



app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'pdf'}
app.config['GEMINI_API_KEY'] = 'AIzaSyDFRqwNShMlcXZG9TDdhg8GUXxnGRuF0PQ' 
app.config['DOWNLOAD_FOLDER'] = 'downloads'
app.secret_key = os.urandom(24)# Repl  ace with your actual Gemini AI API key

# Goo  gle Custom Search Configuration
api_key = 'AIzaSyAdiEPhnQhWW6pdaMuMe6z3x6xkbOiGtWA'
search_engine_id = '855dfb1be4fc843cd'

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])
    
if not os.path.exists(app.config['DOWNLOAD_FOLDER']):
    os.makedirs(app.config['DOWNLOAD_FOLDER'])    

# Use the API key directly from the app config
genai.configure(api_key=app.config['GEMINI_API_KEY'])

generation_config = {
    "temperature": 1,
    "top_p": 0.95,
    "top_k": 64,
    "max_output_tokens": 8192,
    "response_mime_type": "text/plain",
}

model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config=generation_config,
)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']
def preprocess_handwritten_image(image):
    """Preprocess the image for handwritten text recognition."""
    gray_image = image.convert("L")
    img_array = np.array(gray_image)
    img_array = cv2.GaussianBlur(img_array, (5, 5), 0)
    img_array = cv2.adaptiveThreshold(img_array, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)
    return img_array           

# Clear Downloads Folder
def clear_downloaded_images():
    for filename in os.listdir(app.config['DOWNLOAD_FOLDER']):
        file_path = os.path.join(app.config['DOWNLOAD_FOLDER'], filename)
        try:
            if os.path.isfile(file_path):
                os.remove(file_path)
        except Exception as e:
            logging.error(f"Error deleting file {file_path}: {e}")

# Image Search Function
@lru_cache(maxsize=10)
def search_high_res_images(prompt, num_images=5, start=1):
    search_url = (f"https://www.googleapis.com/customsearch/v1?q={prompt}&key={api_key}"
                  f"&cx={search_engine_id}&searchType=image&num={num_images}&start={start}&imgSize=large")
    try:
        response = requests.get(search_url)
        response.raise_for_status()
        search_results = response.json()
        return search_results.get("items", [])
    except requests.exceptions.RequestException as e:
        logging.error(f"Error during API request: {e}")
        return []

@app.route('/')
def index():
    return render_template('index.html', message='', result='')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify(message="No file part", result='')

    file = request.files['file']

    if file.filename == '':
        return jsonify(message="No selected file", result='')

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        # Optionally clear previous files
        for f in os.listdir(app.config['UPLOAD_FOLDER']):
            os.remove(os.path.join(app.config['UPLOAD_FOLDER'], f))

        file.save(file_path)
        return jsonify(message="File uploaded successfully", result='')
    else:
        return jsonify(message="Unsupported file format", result='')

@app.route('/analyze', methods=['POST'])
def analyze_file():
    files = os.listdir(app.config['UPLOAD_FOLDER'])
    if not files:
        return jsonify(message='', result="No files to analyze")

    file_path = os.path.join(app.config['UPLOAD_FOLDER'], files[0])
    filename = files[0]  # Get the filename

    try:
        extracted_text = ""
        if file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            # Open the uploaded image using PIL (Pillow)
            image = Image.open(file_path)
             # Check for handwritten text recognition
            handwritten_img = preprocess_handwritten_image(image)
            extracted_text = pytesseract.image_to_string(handwritten_img)
            extracted_text = pytesseract.image_to_string(image)
        elif file_path.lower().endswith('.pdf'):
            # Convert PDF to images and extract text from each page
            images = pdf2image.convert_from_path(file_path)
            for img in images:
                extracted_text += pytesseract.image_to_string(img)
        else:
            return jsonify(message='', result="Unsupported file format")
        

        # Redirect to the results page with the extracted text and filename as query parameters
        return redirect(url_for('results', text=extracted_text, filename=filename))

    except Exception as e:
        app.logger.error(f'Error during analysis: {e}')
        return jsonify(message='Error during analysis', result=str(e))

@app.route('/results')
def results():
    text = request.args.get('text', '')
    filename = request.args.get('filename', '')
    return render_template('results.html', text=text, filename=filename)

@app.route('/gemini_analysis', methods=['POST'])
def gemini_analysis():
    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify(error='No text provided for analysis'), 400

    try:
        chat_session = model.start_chat(history=[])

        # Summary Request
        summary_response = chat_session.send_message(
            "Provide a summary starting with 'The text describes...' for the following text:\n\n" + text
        )
        summary = summary_response.text.strip() if summary_response and summary_response.text else "Summary not available."

        # Extract Main Topic
        match = re.search(r"(?:The text describes|The passage discusses|This is about)\s+([^.,]+)", summary)
        main_topic = match.group(1) if match else "Could not determine main topic."

        # Highlights Request
        highlights_response = chat_session.send_message(
            "Highlight key points and provide explanations for the following text:\n\n" + text
        )
        highlights = highlights_response.text.strip() if highlights_response and highlights_response.text else "Highlights not available."

        return jsonify({
            'summary': summary,
            'highlights': highlights,
            'main_topic': main_topic
        })

    except Exception as e:
        app.logger.error(f"Error in gemini_analysis: {e}")
        return jsonify(error="An error occurred during analysis", details=str(e)), 500
    
@app.route('/image_search', methods=['GET'])
def image_search():
    query = request.args.get('query', '')
    if not query:
        return jsonify({'error': 'Query is required'}), 400

    try:
        results = search_high_res_images(query, num_images=5)
        image_urls = [result['link'] for result in results]
        return jsonify({'images': image_urls})
    except Exception as e:
        app.logger.error(f"Error during image search: {e}")
        return jsonify({'error': 'Failed to search images', 'details': str(e)}), 500



@app.route('/new_page')
def new_page():
    return render_template('Ai.html')

@app.route('/gemini_programming_analysis', methods=['POST'])
def gemini_programming_analysis():
    data = request.get_json()
    text = data.get('text')

    try:
        # Start a new chat session and get the answer
        chat_session = model.start_chat(history=[])
        response = chat_session.send_message(f"Answer this any question: {text}")
        answer = response.text if response else "Answer not available."

        # Construct a response with the answer
        return jsonify({
            'answer': answer
        })
    except Exception as e:
        app.logger.error(f'Error during Gemini programming analysis: {e}')
        return jsonify(error='Failed to get the answer', details=str(e)), 500

@app.route('/autocorrect', methods=['POST'])
def autocorrect():
    """Perform auto-correction on the provided text."""
    data = request.json
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    corrected_text = robust_autocorrect(text)
    return jsonify({'corrected_text': corrected_text})

@app.route('/translate', methods=['POST'])
def translate():
    """Handle translation requests."""
    input_text = request.json.get('text', '')
    target_languages = ['hi', 'te', 'ta', 'kn', 'es', 'ja', 'de']  # Hindi, Telugu, Tamil, Kannada, Spanish, Japanese, German

    translations = {}
    try:
        for lang in target_languages:
            translations[lang] = translate_text(input_text, lang)
        return jsonify({'success': True, 'translations': translations})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
