from flask import Flask, request, render_template, jsonify, redirect, url_for
import boto3
import os
import google.generativeai as genai
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'pdf'}
app.config['GEMINI_API_KEY'] = 'AIzaSyDFRqwNShMlcXZG9TDdhg8GUXxnGRuF0PQ'  # Replace with your actual Gemini AI API key

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

textract = boto3.client('textract')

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
@app.route('/analyze', methods=['POST'])
def analyze_file():
    files = os.listdir(app.config['UPLOAD_FOLDER'])
    if not files:
        return jsonify(message='', result="No files to analyze")

    file_path = os.path.join(app.config['UPLOAD_FOLDER'], files[0])
    filename = files[0]  # Get the filename

    with open(file_path, 'rb') as document:
        image_bytes = document.read()

    try:
        if file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            response = textract.detect_document_text(Document={'Bytes': image_bytes})
        elif file_path.lower().endswith('.pdf'):
            response = textract.analyze_document(
                Document={'Bytes': image_bytes},
                FeatureTypes=['TABLES', 'FORMS']
            )
        else:
            return jsonify(message='', result="Unsupported file format")

        extracted_text = "\n".join([item["Text"] for item in response["Blocks"] if item["BlockType"] == "LINE"])

        # Redirect to the results page with the extracted text and filename as query parameters
        return redirect(url_for('results', text=extracted_text, filename=filename))
    except textract.exceptions.UnsupportedDocumentException:
        return jsonify(message='Error during analysis', result="Unsupported document format. Please upload a valid PNG, JPG, JPEG, or PDF file.")
    except Exception as e:
        return jsonify(message='Error during analysis', result=str(e))





@app.route('/results')
def results():
    text = request.args.get('text', '')
    filename = request.args.get('filename', '')
    return render_template('results.html', text=text, filename=filename)
@app.route('/gemini_analysis', methods=['POST'])
def gemini_analysis():
    data = request.get_json()
    text = data.get('text')

    try:
        # Start a new chat session and get summary and highlights
        chat_session = model.start_chat(history=[])

        # Request a brief summary
        summary_response = chat_session.send_message(f"Provide a brief and easy-to-understand summary of the following text: {text}")
        summary = summary_response.text if summary_response else "Summary not available."

        # Truncate summary to the first 2-3 lines
        summary_lines = summary.split('\n')
        summary = '\n'.join(summary_lines[:3])  # Adjust the number of lines as needed

        # Request detailed highlights
        highlights_response = chat_session.send_message(f"Highlight key points in the following text: {text}")
        highlights = highlights_response.text if highlights_response else "Highlights not available."

        # Construct a response with summary and highlights
        return jsonify({
            'summary': summary,
            'highlights': highlights
        })
    except Exception as e:
        return jsonify(error='Failed to get summary and highlights'), 500



if __name__ == '__main__':
    app.run(debug=True)