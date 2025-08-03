import json
import logging
import os
import re
import requests
import sys
import io
import tempfile
import uuid
from pylint.lint import Run
from pylint.reporters import JSONReporter
from concurrent.futures import ThreadPoolExecutor

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST
from typing import Dict, List, Any

from .ai_helpers import GeminiAI, CodeBERTAI, FreeExplainerAI

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

REQUIRED_FILES = ['README.md', 'requirements.txt', '.gitignore']

def index(request):
    return render(request, 'reviewer/index.html')

def check_security_risks(file_contents: Dict[str, str]) -> List[str]:
    """Check for common security risks in the content of Python files."""
    security_risks = []
    for filename, content in file_contents.items():
        if 'SECRET_KEY' in content:
            security_risks.append(f"🔒 HARD_CODED_SECRET in {filename}")
        if 'DEBUG = True' in content:
            security_risks.append(f"🔒 DEBUG_MODE in {filename}")
        if 'ALLOWED_HOSTS = []' in content:
            security_risks.append(f"🔒 EMPTY_ALLOWED_HOSTS in {filename}")
    return security_risks

def check_architectural_issues(file_contents: Dict[str, str]) -> List[str]:
    """Simple rule-based architectural checks on file content."""
    issues = []
    for filename, content in file_contents.items():
        if content.count('class ') > 6:
            issues.append(f"Multiple classes ({content.count('class ')}) in {filename} - consider separate files.")
        if content.count('import ') > 25:
            issues.append(f"Many imports ({content.count('import ')}) in {filename} - potential dependency issue.")
    return issues

def analyze_single_file(filename: str, content: str) -> List[Dict]:
    """Analyze a single file's content for various quality issues."""
    file_issues = []
    # Run Pylint for Python files
    if filename.endswith('.py'):
        file_issues.extend(run_pylint_analysis(content, filename))
        file_issues.extend(check_debug_statements(content, filename))
    return file_issues

def run_pylint_analysis(content: str, filename: str) -> List[Dict]:
    """Run Pylint analysis on code content. Uses .pylintrc by default."""
    pylint_issues = []
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as temp_file:
            temp_file.write(content)
            temp_file.flush()
            temp_file_path = temp_file.name
        
        output = io.StringIO()
        reporter = JSONReporter(output)
        
        # NOTE: Removed --enable=all. Pylint will now use the .pylintrc file in your project root.
        Run([temp_file_path, '--output-format=json'], reporter=reporter, exit=False)
        
        issues = json.loads(output.getvalue()) if output.getvalue() else []
        
        severity_map = {'error': 'high', 'warning': 'medium', 'convention': 'low', 'refactor': 'low'}
        for issue in issues:
            pylint_issues.append({
                'type': 'pylint',
                'severity': severity_map.get(issue['type'], 'medium'),
                'message': f"🔍 {issue['message']} in {filename} (line {issue['line']})",
                'suggestion': f"Fix {issue['symbol']}: {issue['message-id']}",
                'code': issue.get('message-id', ''),
                'line': issue.get('line', 0)
            })
    except Exception as e:
        logger.error(f"Pylint analysis error for {filename}: {str(e)}")
    finally:
        os.remove(temp_file_path)
    return pylint_issues

def check_debug_statements(content: str, filename: str) -> List[Dict]:
    """Check for debugging statements in code."""
    debug_issues = []
    debug_patterns = {
        r'import\s+pdb|pdb\.set_trace\(\)|breakpoint\(\)': 'Python debugger statement found.',
        r'console\.(log|debug|info|warn|error)\(': 'JavaScript console log found.'
    }
    for pattern, message in debug_patterns.items():
        if re.search(pattern, content):
            debug_issues.append({
                'type': 'debug',
                'severity': 'high',
                'message': f"🐛 {message} in {filename}",
                'suggestion': "Remove debugging statements before merging."
            })
    return debug_issues

def generate_ai_review(pr_data, files):
    """Generates the full AI review by running all checks."""
    try:
        ai_models = {'gemini': GeminiAI(), 'codebert': CodeBERTAI(), 'explainer': FreeExplainerAI()}
        
        # --- Concurrent File Content Fetching ---
        file_contents = {}
        python_file_contents = {}

        def fetch_content(file):
            try:
                content = requests.get(file['raw_url'], timeout=10).text
                return file['filename'], content
            except Exception as e:
                return file['filename'], None

        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_file = {executor.submit(fetch_content, file): file for file in files if 'raw_url' in file}
            for future in future_to_file:
                filename, content = future.result()
                if content:
                    file_contents[filename] = content
                    if filename.endswith('.py'):
                        python_file_contents[filename] = content
        
        # --- Run Analyses Concurrently ---
        with ThreadPoolExecutor(max_workers=5) as executor:
            # Code Quality (Pylint, etc.)
            quality_future = executor.submit(
                lambda: [issue for filename, content in python_file_contents.items() for issue in analyze_single_file(filename, content)]
            )
            # Security
            security_future = executor.submit(check_security_risks, python_file_contents)
            # Architectural
            arch_future = executor.submit(check_architectural_issues, python_file_contents)
            # Code Clones
            clone_future = executor.submit(ai_models['codebert'].analyze_code_clones, files)

            all_code_quality_issues = quality_future.result()
            security_risks = security_future.result()
            architectural_issues = arch_future.result()
            code_clones = clone_future.result()

        # Separate issues
        pylint_issues = [i for i in all_code_quality_issues if i['type'] == 'pylint']
        debug_statements = [i for i in all_code_quality_issues if i['type'] == 'debug']
        
        # Explanations (runs after quality check is complete)
        code_explanations = ai_models['explainer'].explain_code_issues(pylint_issues)
        
        # Missing project files check
        existing_filenames = {file['filename'] for file in files}
        missing_files = [f for f in REQUIRED_FILES if f not in existing_filenames]
        
        # --- Final Gemini Synthesis ---
        prompt = f"""
        Review the following Pull Request: "{pr_data.get('title', 'N/A')}"
        Summary of Automated Analysis:
        - Security Risks Found: {len(security_risks)}
        - Code Quality Issues: {len(pylint_issues)}
        - Code Clones Detected: {len(code_clones)}
        - Architectural Concerns: {len(architectural_issues)}
        - Debug Statements Found: {len(debug_statements)}
        - Missing Required Files: {', '.join(missing_files) if missing_files else 'None'}
        
        Provide a comprehensive analysis with:
        1. A brief summary of the PR's purpose.
        2. Key findings from the automated analysis.
        3. Actionable recommendations, prioritizing security and critical bugs.
        4. An overall assessment and a final verdict (e.g., ✅ Ready to Merge, ⚠️ Merge with Caution, 🚫 Do Not Merge).
        Use Markdown formatting.
        """
        ai_analysis = ai_models['gemini'].analyze_code(prompt)

        return {
            'security_risks': security_risks,
            'missing_files': missing_files,
            'code_quality': pylint_issues,
            'debug_tools': [], # Merged into debug_statements for simplicity
            'debug_statements': debug_statements,
            'ai_analysis': ai_analysis,
            'code_clones': code_clones,
            'code_explanations': code_explanations,
            'architectural_issues': architectural_issues
        }

    except Exception as e:
        logger.error(f"Error in generate_ai_review: {str(e)}", exc_info=True)
        return {'error': f"Failed to generate review: {str(e)}"}

@csrf_exempt
@require_POST
def review_pr(request):
    """Main PR review endpoint with enhanced error handling and concurrency."""
    try:
        data = json.loads(request.body)
        pr_url = data.get('pr_url')
        github_token = data.get('github_token', '')

        if not pr_url:
            return JsonResponse({'error': 'PR URL is required.'}, status=400)
        
        match = re.match(r'https://github\.com/([^/]+)/([^/]+)/pull/(\d+)', pr_url)
        if not match:
            return JsonResponse({'error': 'Invalid GitHub PR URL format.'}, status=400)
        
        owner, repo, pr_number = match.groups()
        api_url_base = f'https://api.github.com/repos/{owner}/{repo}/pulls/{pr_number}'
        headers = {'Authorization': f'token {github_token}'} if github_token else {}
        
        # Fetch PR data concurrently
        with ThreadPoolExecutor(max_workers=3) as executor:
            future_pr_data = executor.submit(requests.get, api_url_base, headers=headers)
            future_files = executor.submit(requests.get, f'{api_url_base}/files', headers=headers)
            
            pr_response = future_pr_data.result()
            files_response = future_files.result()

        pr_response.raise_for_status()
        files_response.raise_for_status()

        pr_data = pr_response.json()
        files = files_response.json()
        
        review = generate_ai_review(pr_data, files)
        return JsonResponse(review)
        
    except requests.RequestException as e:
        return JsonResponse({'error': 'GitHub API error.', 'details': str(e)}, status=503)
    except Exception as e:
        error_id = uuid.uuid4().hex[:8]
        logger.error(f"Unexpected error in review_pr [{error_id}]: {str(e)}", exc_info=True)
        return JsonResponse({'error': 'Internal server error.', 'reference_id': error_id}, status=500)