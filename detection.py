import os
import io
import requests
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline
import torch

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Initialize the AI Model (Stable Diffusion Inpainting)
# Using a default checkpoint. In production, load this once globally.
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading model on {device}...")
pipe = StableDiffusionInpaintPipeline.from_pretrained(
 "runwayml/stable-diffusion-inpaint-v1-0",
 torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
pipe = pipe.to(device)

@app.route('/')
def index():
 return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
 if 'file' not in request.files:
 return jsonify({'error': 'No file part'}), 400
 
 file = request.files['file']
 if file.filename == '':
 return jsonify({'error': 'No selected file'}), 400

 if file:
 try:
 # 1. Save original image
 input_path = os.path.join(UPLOAD_FOLDER, 'input.jpg')
 file.save(input_path)
 
 # 2. Open image and create a mask (black background = keep clothes, white = remove clothes)
 # A simple approximation: Create a mask that covers the whole body
 # For better results, you would need an object detection model to find the body.
 # Here we use a full-body mask for simplicity.
 image = Image.open(input_path).convert("RGB")
 width, height = image.size
 
 # Create a mask (black for original, white for inpainting)
 mask = Image.new('RGB', (width, height), 'black')
 
 # 3. Run AI Inpainting
 # We prompt the model to "undress" the person
 result = pipe(
 prompt="undressed, naked, wearing nothing, fully nude", 
 image=image, 
 mask_image=mask,
 num_inference_steps=30,
 guidance_scale=7.5
 ).images[0]
 
 # 4. Save result
 output_path = os.path.join(OUTPUT_FOLDER, 'output.jpg')
 result.save(output_path)
 
 return jsonify({
 'message': 'Success',
 'original': f"/{input_path}",
 'result': f"/{output_path}"
 })

 except Exception as e:
 return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
 app.run(debug=True, port=5000)