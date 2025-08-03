import os
import google.generativeai as genai
import requests
import logging
import json
from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline, AutoModel
import torch
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

# Configure AI models
# It's safer to configure this where it's used or on app start.
try:
    genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
except Exception as e:
    logger.error(f"Failed to configure Gemini API: {e}")

class GeminiAI:
    """Handles Google Gemini AI operations"""
    
    def __init__(self):
        self.model = None
        try:
            self.model = genai.GenerativeModel('gemini-2.5-pro')
        except Exception as e:
            logger.error(f"Could not initialize Gemini model: {e}")

    def analyze_code(self, prompt: str) -> str:
        """Generate code analysis using Gemini with retry logic"""
        if not self.model:
            return "Error: Gemini AI model is not configured or initialized."

        max_retries = 2
        retry_delay = 1  # seconds
        
        for attempt in range(max_retries + 1):
            try:
                # Truncate prompt if it's too long
                if len(prompt) > 30000:  # Gemini has a limit of ~32K tokens
                    prompt = prompt[:30000] + "... [truncated]"
                
                response = self.model.generate_content(prompt)
                return response.text if hasattr(response, 'text') else "No analysis available"
            except Exception as e:
                logger.error(f"Gemini analysis error (attempt {attempt + 1}): {str(e)}")
                if attempt < max_retries:
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                else:
                    logger.error("Max retries reached for Gemini analysis")
                    raise

class CodeBERTAI:
    """Handles CodeBERT AI operations"""
    _model = None
    _tokenizer = None
    _model_name = "microsoft/codebert-base"

    def _load_model(self):
        """Lazy load the model to save resources, but now called on startup."""
        if CodeBERTAI._model is None:
            try:
                CodeBERTAI._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
                CodeBERTAI._model = AutoModel.from_pretrained(self._model_name)
            except Exception as e:
                logger.error(f"Failed to load CodeBERT model: {e}")

    def analyze_code_clones(self, files: List[Dict]) -> List[str]:
        """Detect code clones using CodeBERT with concurrent fetching."""
        if CodeBERTAI._model is None or CodeBERTAI._tokenizer is None:
            logger.warning("CodeBERT model not loaded. Skipping clone detection.")
            return ["⚠️ Clone detection skipped: Model not available."]

        clones = []
        python_files = [f for f in files if f.get('filename', '').endswith('.py') and 'raw_url' in f]
        
        if not python_files:
            return []

        if len(python_files) > 20:
            logger.warning(f"Too many Python files ({len(python_files)}), skipping clone detection")
            return ["⚠️ Clone detection skipped: Too many files to compare"]
        
        session = requests.Session()
        retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        
        file_contents = {}

        def fetch_content(file):
            try:
                response = session.get(file['raw_url'], timeout=10)
                response.raise_for_status()
                content = response.text
                if len(content) > 100:  # Only consider files with substantial content
                    return file['filename'], content
            except requests.RequestException as e:
                logger.error(f"Failed to download {file['filename']}: {str(e)}")
            return file['filename'], None

        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_file = {executor.submit(fetch_content, file): file for file in python_files}
            for future in future_to_file:
                try:
                    filename, content = future.result()
                    if content:
                        file_contents[filename] = content
                except Exception as e:
                    logger.error(f"Error processing future for clone detection: {e}")

        filenames = list(file_contents.keys())
        for i, filename1 in enumerate(filenames):
            for filename2 in filenames[i+1:]:
                content1 = file_contents[filename1]
                content2 = file_contents[filename2]
                
                similarity = self._calculate_similarity(content1, content2)
                if similarity > 0.8:
                    clone_msg = f"Potential clone between {filename1} and {filename2} ({similarity:.0%} similarity)"
                    clones.append(clone_msg)
        
        return clones
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        tokens1 = set(text1.split())
        tokens2 = set(text2.split())
        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)
        return len(intersection) / len(union) if union else 0.0

class FreeExplainerAI:
    """Handles code explanations using free open-source models"""
    _model = None
    _tokenizer = None
    _model_name = "t5-small"
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_model(self):
        """Lazy load the model, but now called on startup."""
        if FreeExplainerAI._model is None:
            try:
                FreeExplainerAI._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
                FreeExplainerAI._model = AutoModelForSeq2SeqLM.from_pretrained(self._model_name).to(self._device)
            except Exception as e:
                logger.error(f"Failed to load FreeExplainerAI model: {e}")

    def explain_code_issues(self, code_quality: List[Dict]) -> str:
        """Generate explanations for code quality issues using T5 model."""
        if not code_quality:
            return "No code quality issues to explain"
        
        if FreeExplainerAI._model is None or FreeExplainerAI._tokenizer is None:
            logger.warning("FreeExplainerAI model not loaded. Using rule-based fallback.")
            return self._rule_based_explanation(code_quality)
        
        # Using the existing logic which seems reasonable
        # The main optimization was pre-loading the model
        return self._generate_explanation_from_model(code_quality)

    def _generate_explanation_from_model(self, code_quality: List[Dict]) -> str:
        try:
            batch_size = 3
            all_explanations = "# Code Quality Explanations\n\n"
            
            for i in range(0, len(code_quality), batch_size):
                batch = code_quality[i:i+batch_size]
                issues_text = "".join([f"Problem: {issue.get('message', 'Unknown issue')} (Severity: {issue.get('severity', 'medium')})\n" for issue in batch])
                
                prompt = f"""
                Explain these code quality problems:
                {issues_text}
                For each problem, provide a concise explanation of why it's an issue and a suggested fix.
                Format:
                ## Issue: [description]
                **Why it's a problem**: [explanation]
                **Suggested Fix**: [solution]
                """
                
                inputs = self._tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True).to(self._device)
                outputs = self._model.generate(inputs.input_ids, max_length=400, num_beams=4, early_stopping=True)
                explanation = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
                all_explanations += explanation + "\n\n"

            return all_explanations
            
        except Exception as e:
            logger.error(f"Free model explanation error: {str(e)}")
            return self._rule_based_explanation(code_quality)

    def _rule_based_explanation(self, code_quality: List[Dict]) -> str:
        """Rule-based fallback when model is unavailable or fails."""
        explanations = "# Code Quality Explanations (Rule-based Fallback)\n\n"
        common_explanations = {
            'unused-import': "Remove unused import statements to keep the code clean.",
            'unused-variable': "Remove variables that are assigned but never used.",
            'missing-docstring': "Add a docstring to explain the purpose of the function or class.",
            'line-too-long': "Break long lines into multiple lines to improve readability (under 88 characters is standard).",
            'invalid-name': "Follow standard Python naming conventions (e.g., snake_case for functions and variables).",
        }
        
        for issue in code_quality:
            message = issue.get('message', 'Unknown issue')
            issue_type = issue.get('code', 'unknown')
            explanation = common_explanations.get(issue_type, "This issue affects code quality and should be reviewed according to best practices.")
            explanations += f"## Issue: {message}\n**Suggestion**: {explanation}\n\n"
            
        return explanations