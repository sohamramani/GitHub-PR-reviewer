from django.apps import AppConfig
import threading
import logging

# Configure logging
logger = logging.getLogger(__name__)

def load_ai_models():
    """
    A function to handle the actual loading of AI models.
    This is run in a background thread to not block server startup.
    """
    try:
        from .ai_helpers import CodeBERTAI, FreeExplainerAI
        
        logger.info("Pre-loading CodeBERT model...")
        CodeBERTAI()._load_model()
        logger.info("CodeBERT model loaded.")
        
        logger.info("Pre-loading FreeExplainerAI model...")
        FreeExplainerAI()._load_model()
        logger.info("FreeExplainerAI model loaded.")
        
        logger.info("All AI models pre-loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to pre-load AI models: {e}", exc_info=True)


class ReviewerConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'reviewer'

    def ready(self):
        """
        This method is called when the Django application is ready.
        """
        # The run_once mechanism is to prevent this from running twice in dev mode
        # due to Django's auto-reloader.
        import os
        run_once = os.environ.get('DJANGO_RUN_ONCE')
        if run_once is None:
            os.environ['DJANGO_RUN_ONCE'] = 'True'
            thread = threading.Thread(target=load_ai_models)
            thread.daemon = True
            thread.start()