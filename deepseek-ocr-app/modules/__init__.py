"""
Gradio OCR应用模块包
"""

from .model_manager import ModelManager, get_model_manager
from .image_processor import ImageProcessor
from .prompt_builder import build_prompt, get_task_description, get_all_tasks
from .ocr_engine import OCREngine
from .result_processor import ResultProcessor

try:
    from .pdf_processor import PDFProcessor
    _pdf_available = True
except ImportError:
    PDFProcessor = None
    _pdf_available = False

__all__ = [
    'ModelManager',
    'get_model_manager',
    'ImageProcessor',
    'build_prompt',
    'get_task_description',
    'get_all_tasks',
    'OCREngine',
    'ResultProcessor',
    'PDFProcessor',
    '_pdf_available'
]

