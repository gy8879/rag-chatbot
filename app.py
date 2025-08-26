import os
import gradio as gr
import logging
from typing import List, Dict, Any
from dotenv import load_dotenv

# 모듈 임포트
from utils import create_directories, logger, is_supported_document, is_supported_image, save_uploaded_file
from document_processor import DocumentProcessor
from image_processor import ImageProcessor
from rag_system import RAGSystem
from rag_agent import ReActDocStoreAgent

# 환경 변수 로드
load_dotenv()

# 환경변수 확인 (디버깅용)
logger.info(f"작업 디렉토리: {os.getcwd()}")
logger.info(f"OpenAI API 키: {'설정됨' if os.getenv('OPENAI_API_KEY') else '없음'}")

# 전역 변수
rag_system = None
document_processor = None
image_processor = None
rag_agent = None

def auto_initialize_system():
    """시스템을 자동으로 초기화합니다."""
    global rag_system, document_processor, image_processor, rag_agent
    
    try:
        # 디렉토리 생성
        create_directories()
        
        # API 키 확인 (OpenAI)
        openai_api_key = os.getenv("OPENAI_API_KEY")
        
        # 프로세서 초기화
        document_processor = DocumentProcessor()
        image_processor = ImageProcessor()
        
        # RAG 시스템 초기화
        rag_system = RAGSystem(openai_api_key=openai_api_key)
        
        # ReAct DocStore Agent 초기화
        rag_agent = ReActDocStoreAgent(rag_system, document_processor, image_processor)
        
        logger.info("시스템 자동 초기화 완료 (Agent 포함)")
        return True
        
    except Exception as e:
        logger.error(f"시스템 자동 초기화 실패: {e}")
        return False

def initialize_system():
    """시스템을 초기화합니다."""
    global rag_system, document_processor, image_processor
    
    try:
        # 디렉토리 생성
        create_directories()
        
        # API 키 확인 (OpenAI 또는 HuggingFace)
        openai_api_key = os.getenv("OPENAI_API_KEY")
        
        if not openai_api_key:
            logger.warning("API 키가 설정되지 않았습니다. .env 파일을 확인하세요.")
            return "⚠️ API 키가 설정되지 않았습니다.\n\n다음 중 하나를 .env 파일에 추가하세요:\n• OPENAI_API_KEY=your_openai_key\n\n💡 OpenAI는 무료로 사용할 수 있습니다!"
        
        # 프로세서 초기화
        document_processor = DocumentProcessor()
        image_processor = ImageProcessor()
        
        # RAG 시스템 초기화
        rag_system = RAGSystem(openai_api_key=openai_api_key)
        
        logger.info("시스템 초기화 완료")
        return "✅ 시스템이 성공적으로 초기화되었습니다!"
        
    except Exception as e:
        logger.error(f"시스템 초기화 실패: {e}")
        return f"❌ 시스템 초기화 실패: {str(e)}"

def process_uploaded_documents(files):
    """업로드된 문서들을 처리합니다."""
    logger.info(f"문서 업로드 처리 시작: {len(files) if files else 0}개 파일")
    
    if not files:
        return "업로드된 파일이 없습니다."
    
    if not rag_system:
        return "시스템이 초기화되지 않았습니다. 먼저 초기화를 진행하세요."
    
    try:
        processed_files = []
        results = []
        
        for i, file in enumerate(files):
            if not file:
                logger.warning(f"파일 {i}: 빈 파일 객체")
                continue
            
            logger.info(f"파일 {i+1} 처리 시작: {file.name}")
            logger.info(f"파일 객체 타입: {type(file)}")
            logger.info(f"파일 객체 속성: {[attr for attr in dir(file) if not attr.startswith('_')]}")
            
            # 파일 저장
            try:
                file_path = save_uploaded_file(file, file.name)
                logger.info(f"파일 저장 완료: {file_path}")
            except Exception as save_error:
                error_msg = f"❌ {file.name}: 파일 저장 실패 - {str(save_error)}"
                logger.error(f"파일 저장 실패: {save_error}")
                results.append(error_msg)
                continue
            
            # 문서 처리
            if is_supported_document(file.name):
                logger.info(f"지원되는 문서 형식: {file.name}")
                try:
                    result = document_processor.process_document(file_path)
                    logger.info(f"문서 처리 결과: {result['success']}")
                    
                    if result["success"]:
                        processed_files.append(result)
                        results.append(f"✅ {file.name}: {result['chunk_count']}개 청크 생성")
                    else:
                        error_msg = f"❌ {file.name}: {result['error']}"
                        logger.error(f"문서 처리 실패: {result['error']}")
                        results.append(error_msg)
                except Exception as process_error:
                    error_msg = f"❌ {file.name}: 문서 처리 실패 - {str(process_error)}"
                    logger.error(f"문서 처리 예외: {process_error}")
                    import traceback
                    logger.error(f"상세 오류: {traceback.format_exc()}")
                    results.append(error_msg)
            else:
                logger.warning(f"지원되지 않는 파일 형식: {file.name}")
                results.append(f"⚠️ {file.name}: 지원되지 않는 파일 형식")
        
        # 벡터 데이터베이스에 추가
        if processed_files:
            logger.info(f"데이터베이스에 {len(processed_files)}개 문서 추가 시도")
            success = rag_system.add_documents_to_database(processed_files)
            if success:
                results.append(f"\n📊 총 {len(processed_files)}개 문서가 데이터베이스에 추가되었습니다.")
            else:
                results.append("\n❌ 데이터베이스 추가 실패")
        
        final_result = "\n".join(results)
        logger.info(f"문서 업로드 처리 완료: {len(processed_files)}개 성공")
        return final_result
        
    except Exception as e:
        logger.error(f"문서 처리 실패: {e}")
        import traceback
        logger.error(f"상세 오류: {traceback.format_exc()}")
        return f"❌ 문서 처리 중 오류 발생: {str(e)}"

def process_uploaded_images(files):
    """업로드된 이미지들을 처리합니다."""
    if not files:
        return "업로드된 이미지가 없습니다."
    
    if not rag_system:
        return "시스템이 초기화되지 않았습니다. 먼저 초기화를 진행하세요."
    
    try:
        processed_images = []
        results = []
        
        for file in files:
            if not file:
                continue
                
            # 파일 저장
            file_path = save_uploaded_file(file, file.name)
            
            # 이미지 처리
            if is_supported_image(file.name):
                result = image_processor.process_image(file_path)
                if result["success"]:
                    processed_images.append(result)
                    
                    ocr_text = result.get("ocr_text", "")
                    caption = result.get("caption", "")
                    
                    result_text = f"✅ {file.name}:"
                    if ocr_text:
                        result_text += f" OCR 텍스트 추출됨 ({len(ocr_text)}자)"
                    if caption:
                        result_text += f" 캡셔닝 완료"
                    
                    results.append(result_text)
                else:
                    results.append(f"❌ {file.name}: {result['error']}")
            else:
                results.append(f"⚠️ {file.name}: 지원되지 않는 이미지 형식")
        
        # 벡터 데이터베이스에 추가
        if processed_images:
            success = rag_system.add_images_to_database(processed_images)
            if success:
                results.append(f"\n📊 총 {len(processed_images)}개 이미지가 데이터베이스에 추가되었습니다.")
            else:
                results.append("\n❌ 데이터베이스 추가 실패")
        
        return "\n".join(results)
        
    except Exception as e:
        logger.error(f"이미지 처리 실패: {e}")
        return f"❌ 이미지 처리 중 오류 발생: {str(e)}"

def is_complex_query(message: str) -> bool:
    """질문의 복잡도를 분석하여 Agent 사용 여부를 결정합니다."""
    message_lower = message.lower()
    
    # 복잡한 작업 키워드들
    complex_keywords = [
        '분석하고', '추출하고', '비교하고', '종합적으로', '단계별로',
        '핵심 포인트', '차이점', '개선안', '요약하고', '정리하고',
        'analyze', 'extract', 'compare', 'comprehensive', 'step by step',
        'key points', 'differences', 'improvements', 'summarize'
    ]
    
    # 복잡한 작업 패턴들
    complex_patterns = [
        '하고', '그리고', '또한', '또한', '마지막으로',  # 다단계 작업
        '문서를', '이미지를', '모든', '전체',  # 광범위한 작업
        '복잡한', '상세한', '자세한', '깊이 있는'  # 상세 분석
    ]
    
    # 키워드 기반 복잡도 판단
    keyword_score = sum(1 for keyword in complex_keywords if keyword in message_lower)
    
    # 패턴 기반 복잡도 판단
    pattern_score = sum(1 for pattern in complex_patterns if pattern in message_lower)
    
    # 문장 길이 기반 복잡도 판단
    length_score = 1 if len(message) > 50 else 0
    
    # 총 복잡도 점수
    total_score = keyword_score + pattern_score + length_score
    
    # 복잡도 임계값 (3점 이상이면 복잡한 질문)
    return total_score >= 3

def unified_chat(message, history, mode="자동 선택"):
    """통합 챗봇 - RAG와 Agent를 상황에 맞게 선택"""
    if not rag_system or not rag_agent:
        return "시스템이 초기화되지 않았습니다. 먼저 초기화를 진행하세요."
    
    if not message.strip():
        return "질문을 입력해주세요."
    
    try:
        # 모드 결정
        if mode == "자동 선택":
            use_agent = is_complex_query(message)
        elif mode == "Agent 모드":
            use_agent = True
        elif mode == "RAG 모드":
            use_agent = False
        else:
            use_agent = is_complex_query(message)  # 기본값
        
        # 선택된 모드로 응답 생성
        if use_agent:
            logger.info(f"Agent 모드로 실행: {message}")
            result = rag_agent.run(message)
            
            if result["success"]:
                response = result["final_result"]
                
                # 실행 단계 정보 추가
                steps = result.get("steps", [])
                if steps:
                    response += "\n\n🤖 Agent 실행 과정:\n"
                    for step in steps:
                        step_num = step.get("step", 0)
                        thought = step.get("thought", "")
                        action = step.get("action", "")
                        observation = step.get("observation", "")
                        
                        response += f"\n📋 단계 {step_num}:\n"
                        response += f"💭 사고: {thought}\n"
                        response += f"⚡ 행동: {action}\n"
                        response += f"👁️ 관찰: {observation}\n"
                
                response += f"\n\n🤖 사용된 모드: Agent (복잡한 작업 처리)"
                return response
            else:
                return f"❌ Agent 실행 실패: {result.get('message', '알 수 없는 오류')}"
        else:
            logger.info(f"RAG 모드로 실행: {message}")
            result = rag_system.query(message)
            
            response = result["response"]
            
            # 검색 타입 정보 추가
            search_type = result.get("search_type", "all")
            if search_type == "documents_only":
                response += "\n\n🔍 검색 범위: 문서만 검색"
            elif search_type == "images_only":
                response += "\n\n🔍 검색 범위: 이미지만 검색"
            else:
                response += "\n\n🔍 검색 범위: 모든 자료 검색"
            
            # 출처 정보 추가
            if result["sources"]:
                response += "\n\n📚 참고 출처:\n"
                
                # 디버깅 로그 추가
                logger.info(f"전체 sources: {result['sources']}")
                
                # 파일별로 그룹화
                file_groups = {}
                for source in result["sources"]:
                    # 수정: metadata에서 file_name 가져오기
                    metadata = source.get('metadata', {})
                    file_name = metadata.get('file_name', 'unknown')
                    content_type = metadata.get('content_type', 'document')
                    
                    # 디버깅 로그 추가
                    logger.info(f"source: {source}")
                    logger.info(f"file_name: {file_name}")
                    
                    if file_name not in file_groups:
                        file_groups[file_name] = {
                            'content_type': content_type,
                            'sources': []
                        }
                    file_groups[file_name]['sources'].append(source)
                
                # 그룹화된 결과 표시
                for i, (file_name, group_info) in enumerate(file_groups.items(), 1):
                    content_type = group_info['content_type']
                    sources = group_info['sources']
                    
                    # 평균 유사도 계산
                    avg_score = sum(s.get('similarity_score', 0) for s in sources) / len(sources)
                    
                    type_emoji = "📄" if content_type == "document" else "🖼️"
                    response += f"{i}. {type_emoji} {file_name} (유사도: {avg_score:.2f})\n"
            
            response += f"\n\n🤖 사용된 모드: RAG (빠른 검색 및 응답)"
            return response
        
    except Exception as e:
        logger.error(f"통합 챗봇 실패: {e}")
        return f"❌ 응답 생성 중 오류 발생: {str(e)}"

def get_database_stats():
    """데이터베이스 통계를 반환합니다."""
    if not rag_system:
        return "시스템이 초기화되지 않았습니다."
    
    try:
        stats = rag_system.get_database_stats()
        
        if "error" in stats:
            return f"❌ 통계 조회 실패: {stats['error']}"
        
        result = f"📊 데이터베이스 통계:\n\n"
        result += f"• 총 청크 수: {stats['total_chunks']}\n"
        result += f"• 고유 파일 수: {stats['unique_files']}\n\n"
        
        if stats['source_types']:
            result += "📁 소스 타입별 분포:\n"
            for source_type, count in stats['source_types'].items():
                result += f"• {source_type}: {count}개\n"
        
        return result
        
    except Exception as e:
        logger.error(f"통계 조회 실패: {e}")
        return f"❌ 통계 조회 중 오류 발생: {str(e)}"

def clear_database():
    """데이터베이스를 초기화합니다."""
    if not rag_system:
        return "시스템이 초기화되지 않았습니다."
    
    try:
        success = rag_system.clear_database()
        if success:
            return "✅ 데이터베이스가 초기화되었습니다.\n\n💡 팁: 기존 파일들을 다시 처리하려면 '문서 업로드' 또는 '이미지 업로드' 탭에서 파일을 다시 선택하세요."
        else:
            return "❌ 데이터베이스 초기화 실패"
        
    except Exception as e:
        logger.error(f"데이터베이스 초기화 실패: {e}")
        return f"❌ 데이터베이스 초기화 중 오류 발생: {str(e)}"

def reprocess_uploaded_files():
    """업로드된 파일들을 다시 처리합니다."""
    if not rag_system:
        return "시스템이 초기화되지 않았습니다."
    
    try:
        upload_dir = "uploads"
        if not os.path.exists(upload_dir):
            return "업로드된 파일이 없습니다."
        
        # 업로드된 파일들 찾기
        files = []
        for filename in os.listdir(upload_dir):
            file_path = os.path.join(upload_dir, filename)
            if os.path.isfile(file_path):
                files.append(file_path)
        
        if not files:
            return "업로드된 파일이 없습니다."
        
        # 파일들을 다시 처리
        processed_files = []
        processed_images = []
        results = []
        
        for file_path in files:
            filename = os.path.basename(file_path)
            
            if is_supported_document(filename):
                # 문서 처리
                result = document_processor.process_document(file_path)
                if result["success"]:
                    processed_files.append(result)
                    results.append(f"✅ {filename}: {result['chunk_count']}개 청크 생성")
                else:
                    results.append(f"❌ {filename}: {result['error']}")
            
            elif is_supported_image(filename):
                # 이미지 처리
                result = image_processor.process_image(file_path)
                if result["success"]:
                    processed_images.append(result)
                    results.append(f"✅ {filename}: 이미지 처리 완료")
                else:
                    results.append(f"❌ {filename}: {result['error']}")
        
        # 벡터 데이터베이스에 추가
        if processed_files:
            success = rag_system.add_documents_to_database(processed_files)
            if success:
                results.append(f"\n📄 {len(processed_files)}개 문서가 데이터베이스에 추가되었습니다.")
        
        if processed_images:
            success = rag_system.add_images_to_database(processed_images)
            if success:
                results.append(f"\n🖼️ {len(processed_images)}개 이미지가 데이터베이스에 추가되었습니다.")
        
        return "\n".join(results)
        
    except Exception as e:
        logger.error(f"파일 재처리 실패: {e}")
        return f"❌ 파일 재처리 중 오류 발생: {str(e)}"

def clear_conversation_history():
    """대화 히스토리를 초기화합니다."""
    if not rag_system:
        return "시스템이 초기화되지 않았습니다."
    
    try:
        rag_system.clear_conversation_history()
        return "✅ 대화 히스토리가 초기화되었습니다."
    except Exception as e:
        logger.error(f"히스토리 초기화 실패: {e}")
        return f"❌ 히스토리 초기화 중 오류 발생: {str(e)}"

def get_conversation_history():
    """대화 히스토리를 반환합니다."""
    if not rag_system:
        return "시스템이 초기화되지 않았습니다."
    
    try:
        history = rag_system.get_conversation_history()
        
        if not history:
            return "대화 히스토리가 없습니다."
        
        result = "📝 대화 히스토리:\n\n"
        for i, conv in enumerate(history, 1):
            result += f"--- 대화 {i} ---\n"
            result += f"질문: {conv['question']}\n"
            result += f"답변: {conv['response'][:200]}...\n"
            result += f"시간: {conv['timestamp']}\n\n"
        
        return result
        
    except Exception as e:
        logger.error(f"히스토리 조회 실패: {e}")
        return f"❌ 히스토리 조회 중 오류 발생: {str(e)}"

# Gradio 인터페이스 구성
def create_interface():
    """Gradio 인터페이스를 생성합니다."""
    
    with gr.Blocks(title="RAG 챗봇") as interface:
        gr.Markdown("# 🤖 RAG 챗봇 시스템")
        gr.Markdown("회사 문서와 이미지를 기반으로 한 지능형 챗봇입니다.")
        
        # 자동 초기화 실행
        auto_init_result = auto_initialize_system()
        if auto_init_result:
            gr.Markdown("✅ 시스템이 자동으로 초기화되었습니다!")
        else:
            gr.Markdown("⚠️ 시스템 자동 초기화에 실패했습니다. 수동으로 초기화해주세요.")
        
        with gr.Tabs():
            # 시스템 설정 탭
            with gr.Tab("⚙️ 시스템 설정"):
                gr.Markdown("### 시스템 초기화")
                gr.Markdown("💡 시스템이 자동으로 초기화되었습니다. 문제가 있다면 수동으로 다시 초기화하세요.")
                init_button = gr.Button("시스템 재초기화", variant="primary")
                init_output = gr.Textbox(label="초기화 결과", lines=3, interactive=False)
                init_button.click(initialize_system, outputs=init_output)
                
                gr.Markdown("### 데이터베이스 관리")
                with gr.Row():
                    stats_button = gr.Button("📊 통계 보기")
                    clear_button = gr.Button("🗑️ 데이터베이스 초기화", variant="stop")
                
                with gr.Row():
                    reprocess_button = gr.Button("🔄 파일 재처리", variant="secondary")
                
                db_output = gr.Textbox(label="데이터베이스 정보", lines=8, interactive=False)
                stats_button.click(get_database_stats, outputs=db_output)
                clear_button.click(clear_database, outputs=db_output)
                reprocess_button.click(reprocess_uploaded_files, outputs=db_output)
            
            # 문서 업로드 탭
            with gr.Tab("📄 문서 업로드"):
                gr.Markdown("### 문서 파일 업로드")
                gr.Markdown("지원 형식: PDF, DOCX, TXT")
                
                doc_files = gr.File(
                    label="문서 파일들을 선택하세요",
                    file_count="multiple",
                    file_types=[".pdf", ".docx", ".txt"]
                )
                doc_process_button = gr.Button("문서 처리", variant="primary")
                doc_output = gr.Textbox(label="처리 결과", lines=10, interactive=False)
                
                doc_process_button.click(process_uploaded_documents, inputs=doc_files, outputs=doc_output)
            
            # 이미지 업로드 탭
            with gr.Tab("🖼️ 이미지 업로드"):
                gr.Markdown("### 이미지 파일 업로드")
                gr.Markdown("지원 형식: JPG, PNG, BMP, TIFF (OCR + 이미지 캡셔닝)")
                
                img_files = gr.File(
                    label="이미지 파일들을 선택하세요",
                    file_count="multiple",
                    file_types=[".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
                )
                img_process_button = gr.Button("이미지 처리", variant="primary")
                img_output = gr.Textbox(label="처리 결과", lines=10, interactive=False)
                
                img_process_button.click(process_uploaded_images, inputs=img_files, outputs=img_output)
            
            # 통합 챗봇 탭
            with gr.Tab("🤖 스마트 챗봇"):
                gr.Markdown("### 지능형 통합 챗봇")
                gr.Markdown("**질문 복잡도에 따라 자동으로 RAG 또는 Agent 모드를 선택합니다.** 빠른 응답과 강력한 분석을 모두 제공합니다.")
                
                # 모드 선택
                with gr.Row():
                    mode_selector = gr.Radio(
                        choices=["자동 선택", "RAG 모드", "Agent 모드"],
                        value="자동 선택",
                        label="응답 모드",
                        info="자동 선택: 질문 복잡도에 따라 자동 결정"
                    )
                
                # 히스토리 관리
                with gr.Row():
                    history_button = gr.Button("📝 대화 히스토리 보기", variant="secondary")
                    clear_history_button = gr.Button("🗑️ 대화 히스토리 초기화", variant="stop")
                
                history_output = gr.Textbox(label="대화 히스토리", lines=8, interactive=False)
                history_button.click(get_conversation_history, outputs=history_output)
                clear_history_button.click(clear_conversation_history, outputs=history_output)
                
                # 통합 챗봇
                chatbot = gr.Chatbot(
                    label="스마트 챗봇",
                    height=500,
                    show_label=True
                )
                
                textbox = gr.Textbox(
                    label="질문을 입력하세요",
                    placeholder="업로드된 문서나 이미지에 대해 질문하세요...",
                    lines=2
                )
                
                submit_btn = gr.Button("전송", variant="primary")
                clear_btn = gr.Button("대화 초기화", variant="secondary")
                
                # 모드 선택을 채팅 함수에 연결
                def chat_with_mode(message, history, mode):
                    if not message.strip():
                        return history, ""
                    response = unified_chat(message, history, mode)
                    history.append([message, response])
                    return history, ""
                
                # 이벤트 연결
                submit_btn.click(
                    fn=chat_with_mode,
                    inputs=[textbox, chatbot, mode_selector],
                    outputs=[chatbot, textbox]
                )
                textbox.submit(
                    fn=chat_with_mode,
                    inputs=[textbox, chatbot, mode_selector],
                    outputs=[chatbot, textbox]
                )
                clear_btn.click(
                    fn=lambda: ([], ""),
                    outputs=[chatbot, textbox]
                )
                
                # 예시 질문들
                gr.Markdown("### 예시 질문")
                gr.Markdown("""
                - **RAG 모드**: "업로드된 문서들의 주요 내용을 요약해주세요."
                - **Agent 모드**: "문서를 분석하고 핵심 포인트를 추출해주세요."
                - **RAG 모드**: "이미지에서 어떤 내용이 보이나요?"
                - **Agent 모드**: "업로드된 모든 자료를 종합적으로 분석해주세요."
                """)
        
        # 푸터
        gr.Markdown("---")
        gr.Markdown("""
        ### 사용법
        1. **시스템 설정**: 먼저 시스템을 초기화하세요
        2. **문서 업로드**: PDF, DOCX, TXT 파일을 업로드하고 처리하세요
        3. **이미지 업로드**: 이미지 파일을 업로드하여 OCR과 캡셔닝을 수행하세요
        4. **챗봇 사용**: 업로드된 내용에 대해 질문하세요
        
        ### 주의사항
        - OpenAI API 키가 필요합니다 (.env 파일에 설정)
        - Tesseract OCR이 설치되어야 합니다 (이미지 OCR 기능)
        - 첫 실행 시 모델 다운로드에 시간이 걸릴 수 있습니다
        """)
    
    return interface

if __name__ == "__main__":
    # 로깅 설정
    logging.basicConfig(level=logging.INFO)
    
    # 인터페이스 생성 및 실행
    interface = create_interface()
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=True
    ) 