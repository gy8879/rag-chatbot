import os
import logging
from typing import Dict, Any, List
import cv2
import numpy as np
from PIL import Image
from utils import logger, get_file_extension

class ImageProcessor:
    """이미지 처리를 담당하는 클래스 (OCR + 이미지 캡셔닝)"""
    
    def __init__(self):
        self.supported_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        self.caption_model = None
        self.caption_processor = None
        
    def setup_ocr(self):
        """OCR 설정을 확인합니다."""
        try:
            import pytesseract
            # Tesseract 경로 설정 (Windows의 경우)
            if os.name == 'nt':  # Windows
                # 일반적인 설치 경로들
                possible_paths = [
                    r'C:\Program Files\Tesseract-OCR\tesseract.exe',
                    r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
                    r'C:\Users\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'
                ]
                
                for path in possible_paths:
                    if os.path.exists(path):
                        pytesseract.pytesseract.tesseract_cmd = path
                        logger.info(f"Tesseract 경로 설정: {path}")
                        break
                else:
                    logger.warning("Tesseract가 설치되지 않았거나 경로를 찾을 수 없습니다.")
                    logger.warning("Windows: https://github.com/UB-Mannheim/tesseract/wiki 에서 설치하세요.")
            
            return True
            
        except ImportError:
            logger.error("pytesseract가 설치되지 않았습니다.")
            return False
    
    def setup_caption_model(self):
        """이미지 캡셔닝 모델을 설정합니다."""
        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration
            
            if self.caption_model is None:
                logger.info("이미지 캡셔닝 모델을 로딩 중...")
                self.caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
                self.caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
                logger.info("이미지 캡셔닝 모델 로딩 완료")
            
            return True
            
        except Exception as e:
            logger.error(f"이미지 캡셔닝 모델 로딩 실패: {e}")
            return False
    
    def preprocess_image_for_ocr(self, image_path: str) -> np.ndarray:
        """OCR을 위해 이미지를 전처리합니다."""
        try:
            # 이미지 로드
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError("이미지를 로드할 수 없습니다")
            
            # 그레이스케일 변환
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # 노이즈 제거
            denoised = cv2.medianBlur(gray, 3)
            
            # 이진화 (Otsu's method)
            _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # 모폴로지 연산으로 텍스트 선명화
            kernel = np.ones((1, 1), np.uint8)
            processed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            
            return processed
            
        except Exception as e:
            logger.error(f"이미지 전처리 실패: {e}")
            return None
    
    def extract_text_with_ocr(self, image_path: str) -> str:
        import pytesseract
        from PIL import Image
        import datetime

        if not self.setup_ocr():
            logger.error("OCR setup 실패")
            return ""
        # 전처리 없이 원본 이미지로 OCR
        try:
            img = Image.open(image_path).convert("RGB")
            text = pytesseract.image_to_string(img, lang='kor+eng')
            # 로그 파일에 결과 저장
            log_path = "ocr_debug.log"
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"\n---\n[{datetime.datetime.now()}] {image_path}\n")
                f.write(f"OCR 결과:\n{text}\n")
            print(f"[DEBUG] OCR 결과: '{text}' (로그 파일: {log_path})")
            return text.strip()
        except Exception as e:
            logger.error(f"OCR 처리 중 오류: {e}")
            return ""
    
    def generate_image_caption(self, image_path: str) -> str:
        """이미지 캡셔닝을 수행합니다."""
        try:
            if not self.setup_caption_model():
                return ""
            
            # 이미지 로드 및 전처리
            image = Image.open(image_path).convert('RGB')
            
            # 캡셔닝 수행
            inputs = self.caption_processor(image, return_tensors="pt")
            out = self.caption_model.generate(**inputs, max_length=50, num_beams=5)
            caption = self.caption_processor.decode(out[0], skip_special_tokens=True)
            
            logger.info(f"이미지 캡셔닝 완료: {image_path}")
            return caption
            
        except Exception as e:
            logger.error(f"이미지 캡셔닝 실패: {e}")
            return ""
    
    def process_image(self, image_path: str) -> Dict[str, Any]:
        """이미지를 처리합니다 (OCR + 캡셔닝)."""
        if not os.path.exists(image_path):
            logger.error(f"이미지 파일이 존재하지 않습니다: {image_path}")
            return {"success": False, "error": "이미지 파일이 존재하지 않습니다"}
        
        file_extension = get_file_extension(image_path)
        
        if file_extension not in self.supported_extensions:
            logger.error(f"지원되지 않는 이미지 형식: {file_extension}")
            return {"success": False, "error": f"지원되지 않는 이미지 형식: {file_extension}"}
        
        try:
            # OCR 텍스트 추출
            ocr_text = self.extract_text_with_ocr(image_path)
            
            # 이미지 캡셔닝
            caption = self.generate_image_caption(image_path)
            
            # 수정: ocr_text와 caption이 모두 없을 때만 추가 실패로 처리
            if not (ocr_text or caption):
                logger.warning("추가할 텍스트가 없습니다")
                return {"success": False, "error": "추가할 텍스트가 없습니다"}
            
            result = {
                "success": True,
                "image_path": image_path,
                "image_name": os.path.basename(image_path),
                "file_extension": file_extension,
                "ocr_text": ocr_text,
                "caption": caption,
                "file_size": os.path.getsize(image_path)
            }
            
            logger.info(f"이미지 처리 완료: {image_path}")
            return result
            
        except Exception as e:
            logger.error(f"이미지 처리 실패: {e}")
            return {"success": False, "error": str(e)}
    
    def process_multiple_images(self, image_paths: List[str]) -> List[Dict[str, Any]]:
        """여러 이미지를 처리합니다."""
        results = []
        
        for image_path in image_paths:
            result = self.process_image(image_path)
            results.append(result)
        
        return results
    
    def get_image_info(self, image_path: str) -> Dict[str, Any]:
        """이미지의 기본 정보를 반환합니다."""
        try:
            from PIL import Image
            
            with Image.open(image_path) as img:
                info = {
                    "file_name": os.path.basename(image_path),
                    "file_size": os.path.getsize(image_path),
                    "format": img.format,
                    "mode": img.mode,
                    "width": img.width,
                    "height": img.height,
                    "aspect_ratio": round(img.width / img.height, 2)
                }
            
            return info
            
        except Exception as e:
            logger.error(f"이미지 정보 추출 실패: {e}")
            return {"error": str(e)} 