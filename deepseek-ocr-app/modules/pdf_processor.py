"""
PDF处理模块
负责PDF文件解析、转换为图像等功能
"""

import io
import logging
from typing import List, Tuple, Optional
from PIL import Image

logger = logging.getLogger(__name__)

# 尝试导入PyMuPDF (fitz)
try:
    import fitz
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    logger.warning("PyMuPDF (fitz) 未安装，PDF功能将不可用。请运行: pip install PyMuPDF")


class PDFProcessor:
    """PDF处理器"""

    # 支持的PDF格式
    SUPPORTED_FORMATS = {'PDF'}

    # 默认PDF转图像的DPI
    DEFAULT_DPI = 144

    # 最大页数限制
    MAX_PAGES = 50

    def __init__(self, dpi: int = None):
        """
        初始化PDF处理器

        Args:
            dpi: PDF转图像的DPI，默认144
        """
        if not PYMUPDF_AVAILABLE:
            raise RuntimeError("PyMuPDF (fitz) 未安装。请运行: pip install PyMuPDF")

        self.dpi = dpi or self.DEFAULT_DPI
        logger.info(f"PDF处理器初始化完成，DPI: {self.dpi}")

    def validate_pdf(self, pdf_path: str) -> Tuple[bool, str]:
        """
        验证PDF文件是否符合要求

        Args:
            pdf_path: PDF文件路径

        Returns:
            (是否有效, 错误消息)
        """
        try:
            if not PYMUPDF_AVAILABLE:
                return False, "PyMuPDF未安装，无法处理PDF文件"

            doc = fitz.open(pdf_path)

            # 检查页数
            page_count = doc.page_count
            if page_count == 0:
                doc.close()
                return False, "PDF文件为空（没有页面）"

            if page_count > self.MAX_PAGES:
                doc.close()
                return False, f"PDF页数过多({page_count}页)，最大支持{self.MAX_PAGES}页"

            doc.close()
            logger.info(f"PDF验证通过: {pdf_path}, 页数: {page_count}")
            return True, ""

        except Exception as e:
            logger.error(f"PDF验证失败: {e}")
            return False, f"PDF文件无效或已损坏: {str(e)}"

    def pdf_to_images(
        self,
        pdf_path: str = None,
        pdf_bytes: bytes = None,
        image_format: str = "PNG"
    ) -> List[Image.Image]:
        """
        将PDF转换为图像列表

        Args:
            pdf_path: PDF文件路径（与pdf_bytes二选一）
            pdf_bytes: PDF文件的字节数据（与pdf_path二选一）
            image_format: 输出图像格式 (PNG, JPEG)

        Returns:
            PIL Image对象列表
        """
        if not PYMUPDF_AVAILABLE:
            raise RuntimeError("PyMuPDF (fitz) 未安装")

        images = []

        try:
            # 打开PDF文档
            if pdf_bytes:
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            else:
                doc = fitz.open(pdf_path)

            page_count = doc.page_count
            logger.info(f"开始处理PDF，共 {page_count} 页")

            # 计算缩放比例
            zoom = self.dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)

            # 遍历每一页
            for page_num in range(page_count):
                page = doc[page_num]

                # 渲染页面为图像
                pixmap = page.get_pixmap(matrix=matrix, alpha=False)

                # 转换为PIL Image
                img_data = pixmap.tobytes(image_format.lower())
                img = Image.open(io.BytesIO(img_data))

                # 确保是RGB模式
                if img.mode != 'RGB':
                    img = img.convert('RGB')

                images.append(img)
                logger.info(f"  已处理第 {page_num + 1}/{page_count} 页，尺寸: {img.size}")

            doc.close()
            logger.info(f"PDF转换完成，共生成 {len(images)} 张图像")
            return images

        except Exception as e:
            logger.error(f"PDF转图像失败: {e}")
            raise

    def get_pdf_info(self, pdf_path: str = None, pdf_bytes: bytes = None) -> dict:
        """
        获取PDF文件信息

        Args:
            pdf_path: PDF文件路径（与pdf_bytes二选一）
            pdf_bytes: PDF文件的字节数据（与pdf_path二选一）

        Returns:
            包含PDF信息的字典
        """
        if not PYMUPDF_AVAILABLE:
            return {"error": "PyMuPDF未安装"}

        try:
            if pdf_bytes:
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            else:
                doc = fitz.open(pdf_path)

            info = {
                "page_count": doc.page_count,
                "metadata": doc.metadata,
                "is_pdf": True,
                "is_encrypted": doc.is_encrypted
            }

            doc.close()
            return info

        except Exception as e:
            return {"error": str(e)}

    @staticmethod
    def is_available() -> bool:
        """检查PDF处理功能是否可用"""
        return PYMUPDF_AVAILABLE


if __name__ == "__main__":
    # 测试代码
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    if PDFProcessor.is_available():
        processor = PDFProcessor(dpi=144)

        # 测试PDF信息
        print("\n检查PDF功能可用性:")
        print(f"PyMuPDF已安装: {PDFProcessor.is_available()}")
        print(f"默认DPI: {processor.dpi}")
        print(f"最大页数: {processor.MAX_PAGES}")
    else:
        print("PyMuPDF未安装，请运行: pip install PyMuPDF")
