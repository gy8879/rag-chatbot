import os
import logging
from typing import List, Dict, Any
from datetime import datetime
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_openai import ChatOpenAI
from utils import logger

class RAGSystem:
    """RAG(Retrieval-Augmented Generation) 시스템"""
    
    def __init__(self, openai_api_key: str = None, collection_name: str = "rag_collection"):
        self.collection_name = collection_name
        self.embedding_model = None
        self.llm = None
        self.chroma_client = None
        self.collection = None
        self.conversation_history = []  # 대화 히스토리 추가
        
        # OpenAI API 키 설정
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key
        
        self.setup_models()
        self.setup_vector_database()
    
    def setup_models(self):
        """임베딩 모델과 LLM을 설정합니다."""
        try:
            # 임베딩 모델 설정 (한국어 지원)
            logger.info("임베딩 모델을 로딩 중...")
            self.embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
            logger.info("임베딩 모델 로딩 완료")
            
            # LLM 설정 - 무료 대안 모델 사용
            logger.info("LLM을 설정 중...")
            
            # OpenAI API 키가 있고 할당량이 있는 경우 (비활성화)
            openai_api_key = os.environ.get("OPENAI_API_KEY")
            if openai_api_key:  # OpenAI 비활성화
                try:
                    self.llm = ChatOpenAI(
                        model_name="gpt-3.5-turbo",
                        temperature=0.7,
                        max_tokens=1000
                    )
                    logger.info("OpenAI GPT-3.5-turbo 설정 완료")
                except Exception as e:
                    logger.warning(f"OpenAI 설정 실패, 무료 모델 사용: {e}")
                    self.setup_free_llm()
            else:
                # 무료 모델 사용 (기본값)
                logger.info("OpenAI 비활성화됨, 무료 모델 사용")
                self.setup_free_llm()
            
        except Exception as e:
            logger.error(f"모델 설정 실패: {e}")
            self.setup_free_llm()
    
    def setup_free_llm(self):
        """무료 LLM을 설정합니다."""
        try:
            # LLM 모델 사용 (성능 유지)
            logger.info("LLM 모델 설정 중...")
            
            # Ollama (로컬 LLM - 추천!)
            try:
                from langchain_community.llms import Ollama
                # 더 빠른 7B 모델 사용 (성능 유지하면서 속도 향상)
                self.llm = Ollama(model="llama2:7b", base_url="http://localhost:11434")
                logger.info("Ollama Llama2:7b 모델 설정 완료 (빠른 버전)")
                return
            except Exception as e:
                logger.warning(f"Ollama 설정 실패: {e}")
            
            # 템플릿 기반 응답 (최종 폴백)
            logger.warning("Ollama 설정 실패, 템플릿 기반 응답 사용")
            self.llm = None
            
        except Exception as e:
            logger.error(f"무료 LLM 설정 실패: {e}")
            self.llm = None
    
    def setup_vector_database(self):
        """벡터 데이터베이스를 설정합니다."""
        try:
            # ChromaDB 클라이언트 설정
            self.chroma_client = chromadb.PersistentClient(
                path="./data/chromadb",
                settings=Settings(anonymized_telemetry=False)
            )
            
            # 컬렉션 생성 또는 가져오기
            try:
                self.collection = self.chroma_client.get_collection(name=self.collection_name)
                logger.info(f"기존 컬렉션 로드: {self.collection_name}")
            except:
                self.collection = self.chroma_client.create_collection(name=self.collection_name)
                logger.info(f"새 컬렉션 생성: {self.collection_name}")
            
        except Exception as e:
            logger.error(f"벡터 데이터베이스 설정 실패: {e}")
    
    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """텍스트 리스트의 임베딩을 생성합니다."""
        try:
            if self.embedding_model is None:
                raise ValueError("임베딩 모델이 설정되지 않았습니다")
            
            embeddings = self.embedding_model.encode(texts)
            return embeddings.tolist()
            
        except Exception as e:
            logger.error(f"임베딩 생성 실패: {e}")
            return []
    
    def add_documents_to_database(self, documents: List[Dict[str, Any]]) -> bool:
        """문서들을 벡터 데이터베이스에 추가합니다."""
        try:
            if not documents:
                logger.warning("추가할 문서가 없습니다")
                return False
            
            all_texts = []
            all_metadatas = []
            all_ids = []
            
            for doc in documents:
                if not doc.get("success", False):
                    continue
                
                chunks = doc.get("chunks", [])
                file_name = doc.get("file_name", "")
                file_path = doc.get("file_path", "")
                
                # 디버깅 로그 추가
                logger.info(f"원본 file_name: {file_name}")
                logger.info(f"원본 file_path: {file_path}")
                
                # file_name이 없으면 file_path에서 추출
                if not file_name or file_name == "unknown":
                    import os
                    file_name = os.path.basename(file_path) if file_path else "unknown"
                    logger.info(f"추출된 file_name: {file_name}")
                
                logger.info(f"최종 저장할 file_name: {file_name} (청크 수: {len(chunks)})")
                
                for i, chunk in enumerate(chunks):
                    if chunk.strip():
                        all_texts.append(chunk)
                        metadata = {
                            "file_name": file_name,
                            "file_path": file_path,
                            "chunk_index": i,
                            "total_chunks": len(chunks),
                            "source_type": "document"
                        }
                        all_metadatas.append(metadata)
                        all_ids.append(f"{file_name}_{i}")
                        
                        # 각 청크의 메타데이터 로그
                        logger.info(f"청크 {i} 메타데이터: {metadata}")
        
            if not all_texts:
                logger.warning("추가할 텍스트가 없습니다")
                return False
            
            # 임베딩 생성
            embeddings = self.get_embeddings(all_texts)
            
            if not embeddings:
                logger.error("임베딩 생성에 실패했습니다")
                return False
            
            # 벡터 데이터베이스에 추가
            self.collection.add(
                embeddings=embeddings,
                documents=all_texts,
                metadatas=all_metadatas,
                ids=all_ids
            )
            
            logger.info(f"{len(all_texts)}개의 청크를 벡터 데이터베이스에 추가했습니다")
            return True
            
        except Exception as e:
            logger.error(f"문서 추가 실패: {e}")
            return False
    
    def add_images_to_database(self, image_results: List[Dict[str, Any]]) -> bool:
        """이미지 처리 결과를 벡터 데이터베이스에 추가합니다."""
        try:
            if not image_results:
                logger.warning("추가할 이미지 결과가 없습니다")
                return False
            
            all_texts = []
            all_metadatas = []
            all_ids = []
            
            for img_result in image_results:
                if not img_result.get("success", False):
                    continue
                
                image_name = img_result.get("image_name", "unknown")
                image_path = img_result.get("image_path", "")
                
                # OCR 텍스트 추가
                ocr_text = img_result.get("ocr_text", "")
                if ocr_text.strip():
                    all_texts.append(ocr_text)
                    all_metadatas.append({
                        "file_name": image_name,
                        "file_path": image_path,
                        "content_type": "ocr_text",
                        "source_type": "image"
                    })
                    all_ids.append(f"{image_name}_ocr")
                
                # 이미지 캡셔닝 추가
                caption = img_result.get("caption", "")
                if caption.strip():
                    all_texts.append(caption)
                    all_metadatas.append({
                        "file_name": image_name,
                        "file_path": image_path,
                        "content_type": "caption",
                        "source_type": "image"
                    })
                    all_ids.append(f"{image_name}_caption")
            
            if not all_texts:
                logger.warning("추가할 텍스트가 없습니다")
                return False
            
            # 임베딩 생성
            embeddings = self.get_embeddings(all_texts)
            
            if not embeddings:
                logger.error("임베딩 생성에 실패했습니다")
                return False
            
            # 벡터 데이터베이스에 추가
            self.collection.add(
                embeddings=embeddings,
                documents=all_texts,
                metadatas=all_metadatas,
                ids=all_ids
            )
            
            logger.info(f"{len(all_texts)}개의 이미지 텍스트를 벡터 데이터베이스에 추가했습니다")
            return True
            
        except Exception as e:
            logger.error(f"이미지 결과 추가 실패: {e}")
            return False
    
    def analyze_query_intent(self, query: str) -> Dict[str, Any]:
        """LLM을 사용하여 질문의 의도를 분석합니다."""
        try:
            if not self.llm:
                return {
                    "search_type": "all",
                    "is_document_query": False,
                    "is_image_query": False,
                    "is_general_query": True,
                    "specific_file": None
                }
            prompt = f"""다음 질문의 의도를 분석해주세요. JSON 형식으로 답변해주세요.

질문: "{query}"

분석해야 할 내용:
1. 이 질문이 파일명 목록을 요청하는지 (list_filenames, list_image_filenames, list_document_filenames)
2. 특정 파일을 찾는지 (specific_file)
3. 문서만 검색하는지 (documents_only)
4. 이미지만 검색하는지 (images_only)
5. 모든 자료를 검색하는지 (all)

JSON 응답 형식:
{{
    "search_type": "list_filenames|list_image_filenames|list_document_filenames|specific_file|documents_only|images_only|all",
    "is_document_query": true/false,
    "is_image_query": true/false,
    "is_general_query": true/false,
    "specific_file": "파일명 또는 null"
}}

예시:
- "db에 있는 이미지들 이름 알려줘" → {{"search_type": "list_image_filenames", "is_image_query": true}}
- "업로드된 파일 목록 보여줘" → {{"search_type": "list_filenames", "is_general_query": true}}
- "스크린샷 2025-07-16 내용 알려줘" → {{"search_type": "specific_file", "specific_file": "스크린샷 2025-07-16"}}
- "이미지에서 텍스트 찾아줘" → {{"search_type": "images_only", "is_image_query": true}}
- "문서 내용 요약해줘" → {{"search_type": "documents_only", "is_document_query": true}}

JSON만 답변해주세요:"""
            if hasattr(self.llm, 'invoke'):
                response = self.llm.invoke(prompt)
                result_text = response.content if hasattr(response, 'content') else str(response)
            elif hasattr(self.llm, 'predict'):
                response = self.llm.predict(prompt)
                result_text = response[0]['summary_text'] if isinstance(response, list) else str(response)
            else:
                raise Exception("LLM 호출 방법을 찾을 수 없습니다")
            import json, re
            json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                required_fields = ["search_type", "is_document_query", "is_image_query", "is_general_query", "specific_file"]
                for field in required_fields:
                    if field not in result:
                        if field == "specific_file":
                            result[field] = None
                        else:
                            result[field] = False
                logger.info(f"LLM 의도 분석 결과: {result}")
                return result
            else:
                raise Exception("JSON 응답을 찾을 수 없습니다")
        except Exception as e:
            logger.warning(f"LLM 의도 분석 실패, 기본값 사용: {e}")
            return {
                "search_type": "all",
                "is_document_query": False,
                "is_image_query": False,
                "is_general_query": True,
                "specific_file": None
            }
    
    def search_similar_documents(self, query: str, n_results: int = 5, search_type: str = "all", specific_file: str = None) -> List[Dict[str, Any]]:
        """쿼리와 유사한 문서들을 검색합니다."""
        try:
            if not query.strip():
                return []
            
            # 특정 파일 검색
            if search_type == "specific_file" and specific_file:
                logger.info(f"특정 파일 검색: {specific_file}")
                return self.search_specific_file(specific_file, n_results)
            
            # 쿼리 임베딩 생성
            query_embedding = self.get_embeddings([query])
            
            if not query_embedding:
                return []
            
            # 검색 범위에 따른 필터 설정
            where_filter = None
            if search_type == "documents_only":
                where_filter = {"source_type": "document"}
                logger.info("문서만 검색합니다")
            elif search_type == "images_only":
                where_filter = {"source_type": "image"}
                logger.info("이미지만 검색합니다")
            else:
                logger.info("모든 자료를 검색합니다")
            
            # 유사도 검색
            if where_filter:
                results = self.collection.query(
                    query_embeddings=query_embedding,
                    n_results=n_results,
                    where=where_filter
                )
            else:
                results = self.collection.query(
                    query_embeddings=query_embedding,
                    n_results=n_results
                )
            
            # 결과 포맷팅
            formatted_results = []
            if results['documents'] and results['documents'][0]:
                for i, (doc, metadata, distance) in enumerate(zip(
                    results['documents'][0],
                    results['metadatas'][0],
                    results['distances'][0]
                )):
                    # 디버깅 로그 추가
                    logger.info(f"검색 결과 {i+1} - 원본 메타데이터: {metadata}")
                    
                    formatted_result = {
                        "content": doc,
                        "metadata": metadata,
                        "similarity_score": 1 - distance,  # 거리를 유사도로 변환
                        "rank": i + 1
                    }
                    
                    # 디버깅 로그 추가
                    logger.info(f"검색 결과 {i+1} - 포맷된 결과: {formatted_result}")
                    
                    formatted_results.append(formatted_result)
            
            logger.info(f"검색 완료: {len(formatted_results)}개 결과")
            return formatted_results
            
        except Exception as e:
            logger.error(f"문서 검색 실패: {e}")
            return []
    
    def extract_filename_from_query(self, query: str) -> str:
        """질문에서 파일명을 추출합니다."""
        try:
            # 파일명 관련 키워드들
            file_keywords = ['이미지', '사진', '그림', '파일', '문서', 'image', 'photo', 'picture', 'file', 'document']
            
            # 질문을 단어로 분리
            words = query.split()
            
            # 파일명 후보들 찾기
            candidates = []
            for i, word in enumerate(words):
                # 파일명 키워드 앞의 단어들을 후보로 추가
                if word in file_keywords and i > 0:
                    # 앞의 단어들을 조합
                    filename_candidate = ' '.join(words[:i])
                    if len(filename_candidate) > 1:
                        candidates.append(filename_candidate)
                
                # 파일명 키워드 뒤의 단어들을 후보로 추가
                if word in file_keywords and i < len(words) - 1:
                    # 뒤의 단어들을 조합
                    filename_candidate = ' '.join(words[i+1:])
                    if len(filename_candidate) > 1:
                        candidates.append(filename_candidate)
            
            # 가장 긴 후보를 선택 (더 구체적인 파일명일 가능성)
            if candidates:
                return max(candidates, key=len)
            
            # 키워드가 없는 경우, 특수문자나 한글이 포함된 단어 찾기
            for word in words:
                if len(word) > 1 and (
                    any(c.isalpha() for c in word) or  # 영문자 포함
                    any('\u3131' <= c <= '\u318E' for c in word) or  # 한글 자모
                    any('\uAC00' <= c <= '\uD7A3' for c in word) or  # 한글 완성형
                    any(c in '_-' for c in word)  # 언더스코어, 하이픈 포함
                ):
                    return word
            
            return None
            
        except Exception as e:
            logger.error(f"파일명 추출 실패: {e}")
            return None
    
    def search_specific_file(self, file_pattern: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """특정 파일명 패턴으로 검색합니다."""
        try:
            import re
            
            # 모든 메타데이터 조회
            all_results = self.collection.get()
            
            if not all_results['metadatas']:
                return []
            
            # 파일명 패턴 매칭
            matched_results = []
            for i, metadata in enumerate(all_results['metadatas']):
                if not metadata:
                    continue
                
                file_name = metadata.get('file_name', '')
                
                # 패턴 매칭 (유연한 검색)
                if (file_pattern in file_name or 
                    re.search(file_pattern, file_name, re.IGNORECASE) or
                    file_pattern.replace('-', '').replace('_', '') in file_name.replace('-', '').replace('_', '') or
                    file_pattern.replace(' ', '') in file_name.replace(' ', '')):
                    
                    matched_results.append({
                        "content": all_results['documents'][i],
                        "metadata": metadata,
                        "similarity_score": 1.0,  # 정확한 매칭
                        "rank": len(matched_results) + 1
                    })
            
            # 결과 수 제한
            matched_results = matched_results[:n_results]
            
            logger.info(f"특정 파일 검색 완료: {len(matched_results)}개 결과 (패턴: {file_pattern})")
            return matched_results
            
        except Exception as e:
            logger.error(f"특정 파일 검색 실패: {e}")
            return []
    
    def get_llm_type(self):
        """현재 LLM이 어떤 종류인지 문자열로 반환"""
        if self.llm is None:
            return "None"
        # OpenAI (LangChain)
        if self.llm.__class__.__name__ == "ChatOpenAI":
            return "OpenAI"
        # Ollama (LangChain)
        if hasattr(self.llm, "model") and "llama" in str(getattr(self.llm, "model", "")).lower():
            return "Ollama"
        return "Unknown"
    
    def generate_response(self, query: str, context_documents: List[Dict[str, Any]]) -> str:
        """컨텍스트를 바탕으로 응답을 생성합니다."""
        try:
            if not context_documents:
                return "관련 문서를 찾을 수 없습니다."
            
            # 컨텍스트 구성
            context_text = "\n\n".join([
                f"[출처: {(doc.get('metadata', {}) or {}).get('file_name', 'unknown')}]\n{doc.get('content', '')}"
                for doc in context_documents
            ])
            llm_type = self.get_llm_type()
            # LLM이 설정된 경우
            if self.llm is not None:
                try:
                    # OpenAI, Ollama 등 LangChain LLM
                    if hasattr(self.llm, 'invoke'):
                        response = self.llm.invoke(context_text + f"\n\n질문: {query}\n\n답변:")
                        # OpenAI(ChatOpenAI) 응답 객체라면 content만 추출
                        answer = response.content if hasattr(response, 'content') else str(response)
                        if llm_type == "OpenAI":
                            notice = "💡 참고: 이는 OpenAI(GPT)에서 생성한 답변입니다."
                        elif llm_type == "Ollama":
                            notice = "💡 참고: 이는 Ollama(로컬 Llama)에서 생성한 답변입니다."
                        else:
                            notice = "💡 참고: 생성 모델 정보를 알 수 없습니다."
                        return f"📚 질문: {query}\n\n🤖 답변:\n{answer}\n\n{notice}"
                except Exception as e:
                    logger.warning(f"LLM 응답 생성 실패, 템플릿 기반 응답 사용: {e}")
            # LLM이 없거나 실패한 경우: 템플릿 기반 응답
            return self.generate_template_response(query, context_documents)
        except Exception as e:
            logger.error(f"응답 생성 실패: {e}")
            return f"응답 생성 중 오류가 발생했습니다: {str(e)}"
    
    def generate_template_response(self, query: str, context_documents: List[Dict[str, Any]]) -> str:
        """템플릿 기반 응답을 생성합니다."""
        try:
            # context_documents가 비어있으면 안내 메시지 반환
            if not context_documents:
                return "관련 문서를 찾을 수 없습니다."
            # 가장 관련성 높은 문서 찾기
            best_doc = max(context_documents, key=lambda x: x.get('similarity_score', 0))
            # 문서 내용에서 핵심 정보 추출
            content = best_doc.get('content', '')
            metadata = best_doc.get('metadata')
            # metadata가 dict가 아니면 빈 dict로 보정
            if not isinstance(metadata, dict):
                metadata = {}
            # file_name이 없으면 'unknown'으로 처리
            file_name = metadata.get('file_name', 'unknown')
            # 간단한 요약 생성
            lines = content.split('\n')
            key_info = []
            for line in lines:
                line = line.strip()
                if any(keyword in line.lower() for keyword in ['프로젝트', '주제', '활동', '참여', '기간', '목표']):
                    if len(line) > 10 and len(line) < 200:
                        key_info.append(line)
                if len(key_info) >= 5:  # 최대 5개까지만
                    break
            # 요약 텍스트 생성
            if key_info:
                summary = '\n'.join(key_info)
            else:
                summary = content[:600] + "..." if len(content) > 600 else content
            # 더 나은 템플릿 응답
            response = f"""📚 질문: {query}

🔍 문서 분석 결과:

📄 출처: {file_name}
📊 관련도: {best_doc.get('similarity_score', 0):.2f}

📝 핵심 내용:
{summary}

💡 참고: 이는 자동 생성된 분석입니다. 더 정확한 AI 요약을 위해서는 HuggingFace API 키를 설정하세요."""
            return response
        except Exception as e:
            # 예외 발생 시에도 상세 원인 안내
            import traceback
            tb = traceback.format_exc()
            print(f"템플릿 응답 생성 실패: {e}\n{tb}")
            return "응답을 생성할 수 없습니다."
    
    def query(self, question: str, n_results: int = 5) -> Dict[str, Any]:
        """질문에 대한 전체 RAG 파이프라인을 실행합니다."""
        try:
            intent = self.analyze_query_intent(question)
            search_type = intent["search_type"]
            specific_file = intent.get("specific_file")
            logger.info(f"질문 분석 결과: {intent}")
            if search_type in ["list_filenames", "list_image_filenames", "list_document_filenames"]:
                if search_type == "list_image_filenames":
                    file_type = "images"
                    title = "📷 업로드된 이미지 목록:"
                elif search_type == "list_document_filenames":
                    file_type = "documents"
                    title = "📄 업로드된 문서 목록:"
                else:
                    file_type = "all"
                    title = "📋 업로드된 파일 목록:"
                filenames_result = self.list_uploaded_filenames(file_type)
                if filenames_result["success"]:
                    response = f"{title}\n\n"
                    for filename in filenames_result["filenames"]:
                        response += f"• {filename}\n"
                    response += f"\n{filenames_result['message']}"
                else:
                    response = f"❌ 파일명 조회 실패: {filenames_result.get('error', '알 수 없는 오류')}"
                return {
                    "question": question,
                    "response": response,
                    "search_type": search_type,
                    "sources": [],
                    "total_sources": 0
                }
            similar_docs = self.search_similar_documents(question, n_results, search_type, specific_file)
            response = self.generate_response_with_history(question, similar_docs)
            self.conversation_history.append({
                "question": question,
                "response": response,
                "timestamp": datetime.now().isoformat()
            })
            return {
                "question": question,
                "response": response,
                "search_type": search_type,
                "sources": similar_docs,
                "total_sources": len(similar_docs)
            }
        except Exception as e:
            logger.error(f"RAG 쿼리 실행 실패: {e}")
            return {
                "question": question,
                "response": f"❌ 오류가 발생했습니다: {str(e)}",
                "search_type": "error",
                "sources": [],
                "total_sources": 0
            }
    
    def get_database_stats(self) -> Dict[str, Any]:
        """벡터 데이터베이스 통계를 반환합니다."""
        try:
            count = self.collection.count()
            
            # 메타데이터 분석
            all_metadatas = self.collection.get()["metadatas"]
            
            file_types = {}
            source_types = {}
            
            for metadata in all_metadatas:
                file_name = metadata.get("file_name", "unknown")
                source_type = metadata.get("source_type", "unknown")
                
                file_types[file_name] = file_types.get(file_name, 0) + 1
                source_types[source_type] = source_types.get(source_type, 0) + 1
            
            return {
                "total_chunks": count,
                "unique_files": len(file_types),
                "file_types": file_types,
                "source_types": source_types
            }
            
        except Exception as e:
            logger.error(f"데이터베이스 통계 조회 실패: {e}")
            return {"error": str(e)}
    
    def generate_response_with_history(self, query: str, context_documents: List[Dict[str, Any]]) -> str:
        """대화 히스토리를 포함한 응답을 생성합니다."""
        try:
            if not context_documents:
                return "관련 문서를 찾을 수 없습니다."
            context_text = "\n\n".join([
                f"[출처: {(doc.get('metadata', {}) or {}).get('file_name', 'unknown')}]\n{doc.get('content', '')}"
                for doc in context_documents
            ])
            
            # 이전 대화 히스토리 구성 (최근 3개)
            recent_history = self.conversation_history[-3:] if len(self.conversation_history) > 0 else []
            
            # 히스토리 텍스트 구성
            history_text = ""
            if recent_history:
                history_text = "\n\n이전 대화 히스토리:\n"
                for i, conv in enumerate(recent_history, 1):
                    # 응답에서 출처 정보 제거하고 핵심 내용만 추출
                    response_content = conv['response']
                    if "📚 참고 출처:" in response_content:
                        response_content = response_content.split("📚 참고 출처:")[0]
                    history_text += f"{i}. 질문: {conv['question']}\n   답변: {response_content[:150]}...\n"
            
            # 컨텍스트와 히스토리를 결합한 프롬프트 구성
            if history_text:
                enhanced_prompt = f"""다음은 이전 대화 히스토리와 관련 문서들입니다:

{history_text}

관련 문서들:
{context_text}

현재 질문: {query}

이전 대화의 맥락을 고려하여 현재 질문에 답변해주세요. 이전 대화에서 언급된 내용이 있다면 그것을 참고하여 더 정확하고 일관성 있는 답변을 제공해주세요."""
            else:
                enhanced_prompt = f"""다음 문서들을 참고하여 질문에 답변해주세요:

{context_text}

질문: {query}"""
            
            # LLM이 있는 경우 향상된 프롬프트 사용
            if self.llm:
                try:
                    llm_type = self.get_llm_type()
                    
                    # OpenAI, Ollama 등 LangChain LLM
                    if hasattr(self.llm, 'invoke'):
                        response = self.llm.invoke(enhanced_prompt)
                        answer = response.content if hasattr(response, 'content') else str(response)
                        
                        if llm_type == "OpenAI":
                            notice = "💡 참고: 이는 OpenAI(GPT)에서 생성한 답변입니다."
                        elif llm_type == "Ollama":
                            notice = "💡 참고: 이는 Ollama(로컬 Llama)에서 생성한 답변입니다."
                        else:
                            notice = "💡 참고: 생성 모델 정보를 알 수 없습니다."
                        
                        return f"📚 질문: {query}\n\n🤖 답변:\n{answer}\n\n{notice}"
                except Exception as e:
                    logger.warning(f"LLM 응답 생성 실패, 템플릿 기반 응답 사용: {e}")
            
            # LLM이 없거나 실패한 경우: 템플릿 기반 응답
            return self.generate_template_response(query, context_documents)
            
        except Exception as e:
            logger.error(f"대화 히스토리 응답 생성 실패: {e}")
            return self.generate_response(query, context_documents)
    
    def clear_conversation_history(self):
        """대화 히스토리를 초기화합니다."""
        self.conversation_history = []
        logger.info("대화 히스토리가 초기화되었습니다")
    
    def get_conversation_history(self) -> List[Dict[str, Any]]:
        """대화 히스토리를 반환합니다."""
        return self.conversation_history.copy()
    
    def clear_database(self) -> bool:
        """벡터 데이터베이스를 초기화합니다."""
        try:
            self.chroma_client.delete_collection(name=self.collection_name)
            self.setup_vector_database()
            logger.info("벡터 데이터베이스가 초기화되었습니다")
            return True
            
        except Exception as e:
            logger.error(f"데이터베이스 초기화 실패: {e}")
            return False 
    
    def list_uploaded_filenames(self, file_type: str = "all") -> Dict[str, Any]:
        """업로드된 파일명을 반환합니다. file_type: "all", "images", "documents"""
        try:
            all_metadatas = self.collection.get()["metadatas"]
            filenames = set()
            for metadata in all_metadatas:
                if not metadata:
                    continue
                file_name = metadata.get("file_name", "unknown")
                source_type = metadata.get("source_type", "unknown")
                if file_type == "images" and source_type == "image":
                    filenames.add(file_name)
                elif file_type == "documents" and source_type == "document":
                    filenames.add(file_name)
                elif file_type == "all":
                    filenames.add(file_name)
            filenames = sorted(list(filenames))
            if file_type == "images":
                message = f"총 {len(filenames)}개 이미지 파일"
            elif file_type == "documents":
                message = f"총 {len(filenames)}개 문서 파일"
            else:
                message = f"총 {len(filenames)}개 파일"
            return {
                "success": True,
                "filenames": filenames,
                "count": len(filenames),
                "message": message
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "파일명 조회에 실패했습니다."
            } 