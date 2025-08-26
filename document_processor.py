import os
import logging
from typing import List, Dict, Any
from utils import chunk_text, clean_text, get_file_extension, logger

class DocumentProcessor:
    """문서 처리를 담당하는 클래스"""
    
    def __init__(self):
        self.supported_extensions = ['.pdf', '.docx', '.txt', '.doc']
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """PDF 파일에서 텍스트를 추출합니다. (PyPDF2 + pdfplumber 대응)"""
        logger.info(f"PDF 파일 텍스트 추출 시작: {file_path}")
        text = ""
        
        # 방법 1: PyPDF2 시도
        try:
            import PyPDF2
            logger.info("PyPDF2로 PDF 텍스트 추출 시도...")
            
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                page_count = len(pdf_reader.pages)
                logger.info(f"PDF 페이지 수: {page_count}")
                
                for page_num in range(page_count):
                    page = pdf_reader.pages[page_num]
                    page_text = page.extract_text()
                    if page_text and page_text.strip():  # 텍스트가 있는 경우만 추가
                        text += f"\n--- 페이지 {page_num + 1} ---\n"
                        text += page_text + "\n"
            
            if text.strip():
                logger.info(f"PyPDF2로 PDF 텍스트 추출 완료: {len(text)}자")
                return clean_text(text)
            else:
                logger.warning("PyPDF2로 추출했지만 텍스트가 비어있습니다.")
                
        except Exception as e:
            logger.warning(f"PyPDF2 추출 실패: {e}")
        
        # 방법 2: pdfplumber 시도 (더 강력한 텍스트 추출)
        try:
            import pdfplumber
            logger.info("pdfplumber로 PDF 텍스트 추출 시도...")
            
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text and page_text.strip():
                        text += f"\n--- 페이지 {page_num + 1} ---\n"
                        text += page_text + "\n"
            
            if text.strip():
                logger.info(f"pdfplumber로 PDF 텍스트 추출 완료: {len(text)}자")
                return clean_text(text)
            else:
                logger.warning("pdfplumber로 추출했지만 텍스트가 비어있습니다.")
                
        except ImportError:
            logger.warning("pdfplumber가 설치되지 않았습니다.")
        except Exception as e:
            logger.warning(f"pdfplumber 추출 실패: {e}")
        
        # 방법 3: OCR 시도 (마지막 수단)
        try:
            import pytesseract
            from PIL import Image
            import fitz  # PyMuPDF
            logger.info("OCR로 PDF 텍스트 추출 시도...")
            
            with fitz.open(file_path) as pdf:
                for page_num in range(len(pdf)):
                    page = pdf[page_num]
                    pix = page.get_pixmap()
                    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    
                    # OCR로 텍스트 추출
                    page_text = pytesseract.image_to_string(img, lang='kor+eng')
                    if page_text and page_text.strip():
                        text += f"\n--- 페이지 {page_num + 1} (OCR) ---\n"
                        text += page_text + "\n"
            
            if text.strip():
                logger.info(f"OCR로 PDF 텍스트 추출 완료: {len(text)}자")
                return clean_text(text)
            else:
                logger.warning("OCR로 추출했지만 텍스트가 비어있습니다.")
                
        except ImportError:
            logger.warning("PyMuPDF 또는 pytesseract가 설치되지 않았습니다.")
        except Exception as e:
            logger.warning(f"OCR 추출 실패: {e}")
        
        logger.error(f"모든 PDF 텍스트 추출 방법 실패: {file_path}")
        return ""
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """DOCX 파일에서 텍스트를 추출합니다."""
        logger.info(f"DOCX 파일 텍스트 추출 시작: {file_path}")
        
        try:
            from docx import Document
            
            doc = Document(file_path)
            text = ""
            
            # 단락에서 텍스트 추출
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text += paragraph.text + "\n"
            
            # 표에서도 텍스트 추출
            for table in doc.tables:
                for row in table.rows:
                    row_text = ""
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text += cell.text + " "
                    if row_text.strip():
                        text += row_text.strip() + "\n"
            
            if text.strip():
                logger.info(f"DOCX 텍스트 추출 완료: {len(text)}자")
                cleaned_text = clean_text(text)
                logger.info(f"텍스트 정리 완료: {len(cleaned_text)}자")
                return cleaned_text
            else:
                logger.warning("DOCX에서 추출한 텍스트가 비어있습니다.")
                return ""
            
        except ImportError:
            logger.error("python-docx 라이브러리가 설치되지 않았습니다.")
            return ""
        except Exception as e:
            logger.error(f"DOCX 텍스트 추출 실패: {e}")
            import traceback
            logger.error(f"상세 오류: {traceback.format_exc()}")
            return ""
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """TXT 파일에서 텍스트를 추출합니다."""
        logger.info(f"TXT 파일 텍스트 추출 시작: {file_path}")
        
        try:
            # 파일 크기 확인
            file_size = os.path.getsize(file_path)
            logger.info(f"파일 크기: {file_size} bytes")
            
            # 파일이 비어있는지 확인
            if file_size == 0:
                logger.warning("파일이 비어있습니다.")
                return ""
            
            # 다양한 인코딩 시도
            encodings = ['utf-8', 'cp949', 'euc-kr', 'latin-1', 'iso-8859-1']
            
            for encoding in encodings:
                try:
                    logger.info(f"{encoding} 인코딩으로 시도 중...")
                    with open(file_path, 'r', encoding=encoding) as file:
                        text = file.read()
                    
                    if text.strip():  # 텍스트가 있는 경우만 성공으로 간주
                        logger.info(f"{encoding}로 텍스트 추출 완료: {len(text)}자")
                        cleaned_text = clean_text(text)
                        logger.info(f"텍스트 정리 완료: {len(cleaned_text)}자")
                        return cleaned_text
                    else:
                        logger.warning(f"{encoding}로 읽었지만 텍스트가 비어있습니다.")
                        
                except UnicodeDecodeError as e:
                    logger.warning(f"{encoding} 디코딩 실패: {e}")
                    continue
                except Exception as e:
                    logger.warning(f"{encoding} 읽기 중 오류: {e}")
                    continue
            
            logger.error("모든 인코딩 시도 실패")
            return ""
            
        except Exception as e:
            logger.error(f"TXT 텍스트 추출 실패: {e}")
            import traceback
            logger.error(f"상세 오류: {traceback.format_exc()}")
            return ""
    
    def process_document(self, file_path: str, chunk_size: int = 1000, overlap: int = 200) -> Dict[str, Any]:
        """문서를 처리하고 청크로 분할합니다."""
        logger.info(f"문서 처리 시작: {file_path}")
        
        if not os.path.exists(file_path):
            logger.error(f"파일이 존재하지 않습니다: {file_path}")
            return {"success": False, "error": "파일이 존재하지 않습니다"}
        
        file_extension = get_file_extension(file_path)
        logger.info(f"파일 확장자: {file_extension}")
        
        if file_extension not in self.supported_extensions:
            logger.error(f"지원되지 않는 파일 형식: {file_extension}")
            return {"success": False, "error": f"지원되지 않는 파일 형식: {file_extension}"}
        
        try:
            # 파일 형식에 따라 텍스트 추출
            logger.info(f"텍스트 추출 시작: {file_extension} 형식")
            
            if file_extension == '.pdf':
                text = self.extract_text_from_pdf(file_path)
            elif file_extension == '.docx':
                text = self.extract_text_from_docx(file_path)
            elif file_extension == '.txt':
                text = self.extract_text_from_txt(file_path)
            else:
                text = self.extract_text_from_txt(file_path)  # 기본값
            
            logger.info(f"텍스트 추출 완료: {len(text)}자")
            
            if not text.strip():
                logger.error(f"추출된 텍스트가 비어있습니다: {file_path}")
                return {"success": False, "error": "텍스트를 추출할 수 없습니다"}
            
            # 텍스트를 청크로 분할
            chunks = chunk_text(text, chunk_size, overlap)
            logger.info(f"청크 분할 완료: {len(chunks)}개 청크")
            
            result = {
                "success": True,
                "file_path": file_path,
                "file_name": os.path.basename(file_path),
                "file_extension": file_extension,
                "total_text_length": len(text),
                "chunk_count": len(chunks),
                "chunks": chunks,
                "original_text": text
            }
            
            logger.info(f"문서 처리 완료: {file_path} (청크 수: {len(chunks)})")
            return result
            
        except Exception as e:
            logger.error(f"문서 처리 실패: {e}")
            import traceback
            logger.error(f"상세 오류: {traceback.format_exc()}")
            return {"success": False, "error": str(e)}
    
    def process_multiple_documents(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """여러 문서를 처리합니다."""
        results = []
        
        for file_path in file_paths:
            result = self.process_document(file_path)
            results.append(result)
        
        return results
    
    def get_document_summary(self, file_path: str) -> Dict[str, Any]:
        """문서의 요약 정보를 반환합니다."""
        result = self.process_document(file_path)
        
        if not result["success"]:
            return result
        
        # 간단한 통계 정보 추가
        text = result["original_text"]
        words = text.split()
        sentences = text.split('.')
        
        summary = {
            "success": True,
            "file_name": result["file_name"],
            "file_size": os.path.getsize(file_path),
            "total_characters": len(text),
            "total_words": len(words),
            "total_sentences": len(sentences),
            "chunk_count": result["chunk_count"],
            "average_chunk_length": len(text) // result["chunk_count"] if result["chunk_count"] > 0 else 0
        }
        
        return summary 