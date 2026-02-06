"""
图像处理模块
负责图像验证、预处理和格式转换
"""

import logging
import io
from typing import Tuple, Optional, Union
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

# 尝试导入PDF处理器
try:
    from pdf_processor import PDFProcessor
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    PDFProcessor = None


class ImageProcessor:
    """图像处理器"""

    # 支持的图像格式
    SUPPORTED_FORMATS = {'JPEG', 'JPG', 'PNG', 'WEBP'}

    # 支持的文档格式
    SUPPORTED_DOC_FORMATS = {'PDF'}

    # 最大图像尺寸（像素）
    MAX_IMAGE_SIZE = 10000

    # 最大文件大小（字节，50MB以支持PDF）
    MAX_FILE_SIZE = 50 * 1024 * 1024
    
    def __init__(self):
        """初始化图像处理器"""
        logger.info("图像处理器初始化完成")
    
    @staticmethod
    def detect_file_type(file_path: str = None, file_obj: object = None) -> str:
        """
        检测文件类型

        Args:
            file_path: 文件路径
            file_obj: 文件对象（可能有name属性）

        Returns:
            'pdf', 'image', 或 'unknown'
        """
        # 优先从文件路径检测
        path = file_path or (getattr(file_obj, 'name', None) if file_obj else None)

        if path:
            if path.lower().endswith('.pdf'):
                return 'pdf'
            ext = path.lower().split('.')[-1]
            if ext in ['jpg', 'jpeg', 'png', 'webp', 'bmp', 'gif']:
                return 'image'

        # 尝试从文件对象检测
        if file_obj and hasattr(file_obj, 'read'):
            # 读取前几个字节检测
            try:
                pos = file_obj.tell()
                file_obj.seek(0)
                header = file_obj.read(4)
                file_obj.seek(pos)

                # PDF文件头: %PDF
                if header.startswith(b'%PDF'):
                    return 'pdf'
                # PNG文件头
                if header.startswith(b'\x89PNG'):
                    return 'image'
                # JPEG文件头
                if header.startswith(b'\xff\xd8\xff'):
                    return 'image'
            except:
                pass

        return 'unknown'

    def is_pdf_supported(self) -> bool:
        """检查PDF处理是否可用"""
        return PDF_AVAILABLE and PDFProcessor is not None

    def validate_pdf(self, pdf_path: str = None, pdf_bytes: bytes = None) -> Tuple[bool, str, dict]:
        """
        验证PDF文件

        Args:
            pdf_path: PDF文件路径
            pdf_bytes: PDF字节数据

        Returns:
            (是否有效, 错误消息, PDF信息字典)
        """
        if not self.is_pdf_supported():
            return False, "PDF处理功能未安装，请运行: pip install PyMuPDF", {}

        try:
            processor = PDFProcessor()
            is_valid, error_msg = processor.validate_pdf(pdf_path or pdf_bytes)

            if is_valid:
                info = processor.get_pdf_info(pdf_path=pdf_path, pdf_bytes=pdf_bytes)
                return True, "", info
            else:
                return False, error_msg, {}

        except Exception as e:
            logger.error(f"PDF验证失败: {e}")
            return False, f"PDF验证失败: {str(e)}", {}

    def validate_image(self, image: Image.Image) -> Tuple[bool, str]:
        """
        验证图像是否符合要求

        Args:
            image: PIL Image对象

        Returns:
            (是否有效, 错误消息)
        """
        try:
            # 检查图像是否为None
            if image is None:
                return False, "图像为空，请上传有效的图片"

            # 检查图像格式
            if image.format and image.format.upper() not in self.SUPPORTED_FORMATS:
                return False, f"不支持的图像格式: {image.format}。支持的格式: {', '.join(self.SUPPORTED_FORMATS)}"

            # 检查图像尺寸
            width, height = image.size
            if width <= 0 or height <= 0:
                return False, f"无效的图像尺寸: {width}x{height}"

            if width > self.MAX_IMAGE_SIZE or height > self.MAX_IMAGE_SIZE:
                return False, f"图像尺寸过大: {width}x{height}。最大支持: {self.MAX_IMAGE_SIZE}x{self.MAX_IMAGE_SIZE}"

            # 检查图像模式
            if image.mode not in ['RGB', 'RGBA', 'L', 'P']:
                logger.warning(f"图像模式 {image.mode} 将被转换为 RGB")

            logger.info(f"图像验证通过: {width}x{height}, 格式: {image.format}, 模式: {image.mode}")
            return True, ""

        except Exception as e:
            logger.error(f"图像验证失败: {e}")
            return False, f"图像验证失败: {str(e)}"
    
    def preprocess_image(self, image: Image.Image) -> Image.Image:
        """
        图像预处理
        
        Args:
            image: 原始PIL Image对象
            
        Returns:
            预处理后的PIL Image对象
        """
        try:
            # 1. 处理EXIF旋转信息
            image = ImageOps.exif_transpose(image)
            logger.info("已处理EXIF旋转信息")
            
            # 2. 转换为RGB模式
            if image.mode != 'RGB':
                logger.info(f"将图像从 {image.mode} 模式转换为 RGB 模式")
                image = image.convert('RGB')
            
            logger.info(f"图像预处理完成: {image.size}")
            return image
            
        except Exception as e:
            logger.error(f"图像预处理失败: {e}")
            # 如果预处理失败，尝试返回原图
            if image.mode != 'RGB':
                return image.convert('RGB')
            return image
    
    @staticmethod
    def get_resolution_params(mode: str) -> Tuple[int, int, bool]:
        """
        根据分辨率模式名称获取参数
        
        Args:
            mode: 分辨率模式字符串
            
        Returns:
            (base_size, image_size, crop_mode)
        """
        mode_mapping = {
            "Tiny": (512, 512, False),
            "Small": (640, 640, False),
            "Base": (1024, 1024, False),
            "Large": (1280, 1280, False),
            "Gundam": (1024, 640, True)
        }
        
        # 从模式字符串中提取关键词
        for key, params in mode_mapping.items():
            if key in mode:
                logger.info(f"分辨率模式: {key} -> base_size={params[0]}, image_size={params[1]}, crop_mode={params[2]}")
                return params
        
        # 默认返回Base模式
        logger.warning(f"未识别的分辨率模式: {mode}，使用默认Base模式")
        return mode_mapping["Base"]
    
    @staticmethod
    def get_image_info(image: Image.Image) -> dict:
        """
        获取图像信息
        
        Args:
            image: PIL Image对象
            
        Returns:
            包含图像信息的字典
        """
        return {
            "size": f"{image.size[0]}x{image.size[1]}",
            "width": image.size[0],
            "height": image.size[1],
            "format": image.format or "Unknown",
            "mode": image.mode
        }


if __name__ == "__main__":
    # 测试代码
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    processor = ImageProcessor()
    
    # 测试分辨率参数获取
    print("\n测试分辨率参数:")
    test_modes = [
        "Tiny (512×512) - 快速",
        "Small (640×640) - 中等",
        "Base (1024×1024) - 推荐",
        "Large (1280×1280) - 高质量",
        "Gundam (动态) - 大图像"
    ]
    
    for mode in test_modes:
        base_size, image_size, crop_mode = processor.get_resolution_params(mode)
        print(f"{mode}:")
        print(f"  base_size={base_size}, image_size={image_size}, crop_mode={crop_mode}")

