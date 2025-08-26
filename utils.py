import os
import logging
from typing import List, Dict, Any
from datetime import datetime

# 기존 logger 설정이 있다면 모두 주석 처리 또는 삭제 후 아래 코드로 대체

logger = logging.getLogger("utils")
logger.setLevel(logging.INFO)

# 파일 핸들러 추가 (debug.log에 기록)
file_handler = logging.FileHandler("debug.log", encoding="utf-8")
file_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s:%(name)s:%(message)s'))
if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
    logger.addHandler(file_handler)

# 콘솔 핸들러도 추가 (터미널에도 출력)
console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s:%(name)s:%(message)s'))
if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
    logger.addHandler(console_handler)


def create_directories():
    """필요한 디렉토리들을 생성합니다."""
    directories = ['data', 'uploads', 'data/chunks', 'data/embeddings']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"디렉토리 생성: {directory}")

def get_file_extension(filename: str) -> str:
    """파일 확장자를 반환합니다."""
    return os.path.splitext(filename)[1].lower()

def is_supported_document(filename: str) -> bool:
    """지원되는 문서 형식인지 확인합니다."""
    supported_extensions = ['.pdf', '.docx', '.txt', '.doc']
    return get_file_extension(filename) in supported_extensions

def is_supported_image(filename: str) -> bool:
    """지원되는 이미지 형식인지 확인합니다."""
    supported_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    return get_file_extension(filename) in supported_extensions

def save_uploaded_file(uploaded_file, filename: str) -> str:
    """업로드된 파일을 저장합니다. Gradio 4.x 대응"""
    import shutil
    import os
    import re
    
    # 디버깅 정보 추가
    print(f"DEBUG: uploaded_file type = {type(uploaded_file)}")
    print(f"DEBUG: uploaded_file attributes = {dir(uploaded_file)}")
    if hasattr(uploaded_file, 'path'):
        print(f"DEBUG: uploaded_file.path = {uploaded_file.path}")
    if hasattr(uploaded_file, 'name'):
        print(f"DEBUG: uploaded_file.name = {uploaded_file.name}")
    
    # 파일명 정리 (공백, 특수문자 처리)
    safe_filename = re.sub(r'[^\w\s가-힣\-_\.]', '', filename)
    safe_filename = safe_filename.replace(' ', '_')
    safe_filename = re.sub(r'_+', '_', safe_filename)
    
    file_path = os.path.join('uploads', safe_filename)
    
    # Gradio 4.x: 다양한 파일 객체 타입 대응
    if hasattr(uploaded_file, 'file') and uploaded_file.file is not None:
        # .file 속성이 있는 경우
        uploaded_file.file.seek(0)
        with open(file_path, 'wb') as f:
            shutil.copyfileobj(uploaded_file.file, f)
    elif hasattr(uploaded_file, 'path') and uploaded_file.path is not None:
        # .path 속성이 있는 경우 - 가장 간단한 방법
        try:
            # 원본 파일 경로를 그대로 사용
            file_path = uploaded_file.path
            logger.info(f"원본 파일 경로 사용: {file_path}")
            return file_path
        except Exception as e:
            logger.warning(f"파일 경로 사용 실패: {e}")
            # 폴백: 복사 시도
            try:
                shutil.copy(uploaded_file.path, file_path)
            except Exception as copy_error:
                logger.warning(f"파일 복사도 실패: {copy_error}")
                file_path = uploaded_file.path
    elif hasattr(uploaded_file, 'name') and os.path.exists(uploaded_file.name):
        # .name 속성이 있는 경우 (전체 경로가 들어있을 수 있음)
        try:
            # .name에 전체 경로가 들어있는 경우
            if os.path.isfile(uploaded_file.name):
                file_path = uploaded_file.name
                logger.info(f"원본 파일 경로 사용 (name): {file_path}")
                return file_path
            else:
                shutil.copy(uploaded_file.name, file_path)
        except Exception as e:
            logger.warning(f"name 속성 처리 실패: {e}")
            file_path = uploaded_file.name
    else:
        # 예전 방식: .read() 지원
        try:
            with open(file_path, 'wb') as f:
                f.write(uploaded_file.read())
        except Exception as e:
            raise RuntimeError(f"파일 저장 실패: {e}")
    
    logger.info(f"파일 저장됨: {file_path}")
    return file_path

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """텍스트를 청크로 분할합니다."""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # 문장 경계에서 자르기
        if end < len(text):
            # 마지막 마침표나 줄바꿈을 찾아서 자르기
            last_period = text.rfind('.', start, end)
            last_newline = text.rfind('\n', start, end)
            cut_point = max(last_period, last_newline)
            
            if cut_point > start:
                end = cut_point + 1
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap
        if start >= len(text):
            break
    
    return chunks

def clean_text(text: str) -> str:
    """텍스트를 정리합니다."""
    import re
    
    # 불필요한 공백 제거
    text = re.sub(r'\s+', ' ', text)
    
    # 특수 문자 정리
    text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]]', '', text)
    
    return text.strip() 