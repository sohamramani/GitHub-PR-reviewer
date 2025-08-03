import os
import google.generativeai as genai

# Load environment variables
os.environ['GEMINI_API_KEY'] = 'AIzaSyD5JbTohSMXKc8SlSirmRFXuI2T-rAnqLE'

# Configure AI
genai.configure(api_key=os.environ['GEMINI_API_KEY'])

# Test the AI
model = genai.GenerativeModel('gemini-pro')
response = model.generate_content("Hello, how are you today?")
print(response.text)