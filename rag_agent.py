import os
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from utils import logger

class ReActDocStoreAgent:
    """ReAct DocStore Agent - 문서 저장소 기반의 지능형 에이전트"""
    
    def __init__(self, rag_system, document_processor, image_processor):
        self.rag_system = rag_system
        self.document_processor = document_processor
        self.image_processor = image_processor
        
        # ReAct DocStore 도구들
        self.tools = {
            "search_documents": self.search_documents,
            "search_images": self.search_images,
            "add_document": self.add_document,
            "add_image": self.add_image,
            "summarize": self.summarize_content,
            "extract_keypoints": self.extract_keypoints,
            "compare_documents": self.compare_documents,
            "analyze_image": self.analyze_image,
            "get_database_stats": self.get_database_stats,
            "get_conversation_history": self.get_conversation_history,
            "search_previous_context": self.search_previous_context,
            "list_uploaded_filenames": self.list_uploaded_filenames
        }
        
        # ReAct 실행 히스토리
        self.execution_history = []
        
    def search_documents(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        """문서 검색 도구"""
        try:
            results = self.rag_system.search_similar_documents(query, n_results, "documents_only")
            return {
                "success": True,
                "results": results,
                "count": len(results),
                "message": f"{len(results)}개의 문서를 찾았습니다."
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "문서 검색에 실패했습니다."
            }
    
    def search_images(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        """이미지 검색 도구"""
        try:
            results = self.rag_system.search_similar_documents(query, n_results, "images_only")
            return {
                "success": True,
                "results": results,
                "count": len(results),
                "message": f"{len(results)}개의 이미지를 찾았습니다."
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "이미지 검색에 실패했습니다."
            }
    
    def add_document(self, file_path: str) -> Dict[str, Any]:
        """문서 추가 도구"""
        try:
            result = self.document_processor.process_document(file_path)
            if result["success"]:
                success = self.rag_system.add_documents_to_database([result])
                if success:
                    return {
                        "success": True,
                        "message": f"문서 '{result['file_name']}'이 성공적으로 추가되었습니다.",
                        "chunk_count": result.get("chunk_count", 0)
                    }
                else:
                    return {
                        "success": False,
                        "message": "문서를 데이터베이스에 추가하는데 실패했습니다."
                    }
            else:
                return {
                    "success": False,
                    "message": f"문서 처리 실패: {result.get('error', '알 수 없는 오류')}"
                }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "문서 추가 중 오류가 발생했습니다."
            }
    
    def add_image(self, file_path: str) -> Dict[str, Any]:
        """이미지 추가 도구"""
        try:
            result = self.image_processor.process_image(file_path)
            if result["success"]:
                success = self.rag_system.add_images_to_database([result])
                if success:
                    return {
                        "success": True,
                        "message": f"이미지 '{result['image_name']}'이 성공적으로 추가되었습니다.",
                        "ocr_text": result.get("ocr_text", ""),
                        "caption": result.get("caption", "")
                    }
                else:
                    return {
                        "success": False,
                        "message": "이미지를 데이터베이스에 추가하는데 실패했습니다."
                    }
            else:
                return {
                    "success": False,
                    "message": f"이미지 처리 실패: {result.get('error', '알 수 없는 오류')}"
                }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "이미지 추가 중 오류가 발생했습니다."
            }
    
    def summarize_content(self, content: str, max_length: int = 200) -> Dict[str, Any]:
        """내용 요약 도구"""
        try:
            # 간단한 요약 로직
            sentences = content.split('.')
            summary = '. '.join(sentences[:3]) + '.'
            
            if len(summary) > max_length:
                summary = summary[:max_length] + "..."
            
            return {
                "success": True,
                "summary": summary,
                "original_length": len(content),
                "summary_length": len(summary)
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "요약 생성에 실패했습니다."
            }
    
    def extract_keypoints(self, content: str) -> Dict[str, Any]:
        """핵심 포인트 추출 도구"""
        try:
            lines = content.split('\n')
            keypoints = []
            
            # 핵심 키워드가 포함된 라인 찾기
            keywords = ['주요', '핵심', '중요', '목표', '결과', '결론', '요약']
            for line in lines:
                line = line.strip()
                if any(keyword in line for keyword in keywords):
                    if len(line) > 10 and len(line) < 200:
                        keypoints.append(line)
                if len(keypoints) >= 5:  # 최대 5개
                    break
            
            return {
                "success": True,
                "keypoints": keypoints,
                "count": len(keypoints)
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "핵심 포인트 추출에 실패했습니다."
            }
    
    def compare_documents(self, doc1_content: str, doc2_content: str) -> Dict[str, Any]:
        """문서 비교 도구"""
        try:
            # 간단한 비교 로직
            doc1_words = set(doc1_content.lower().split())
            doc2_words = set(doc2_content.lower().split())
            
            common_words = doc1_words.intersection(doc2_words)
            unique_doc1 = doc1_words - doc2_words
            unique_doc2 = doc2_words - doc1_words
            
            similarity = len(common_words) / len(doc1_words.union(doc2_words))
            
            return {
                "success": True,
                "similarity": similarity,
                "common_words": len(common_words),
                "unique_doc1": len(unique_doc1),
                "unique_doc2": len(unique_doc2),
                "analysis": f"문서 유사도: {similarity:.2f}, 공통 단어: {len(common_words)}개"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "문서 비교에 실패했습니다."
            }
    
    def analyze_image(self, image_path: str) -> Dict[str, Any]:
        """이미지 분석 도구"""
        try:
            result = self.image_processor.process_image(image_path)
            if result["success"]:
                return {
                    "success": True,
                    "ocr_text": result.get("ocr_text", ""),
                    "caption": result.get("caption", ""),
                    "file_size": result.get("file_size", 0),
                    "analysis": f"OCR 텍스트: {len(result.get('ocr_text', ''))}자, 캡션: {result.get('caption', '')}"
                }
            else:
                return {
                    "success": False,
                    "message": f"이미지 분석 실패: {result.get('error', '알 수 없는 오류')}"
                }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "이미지 분석 중 오류가 발생했습니다."
            }
    
    def get_database_stats(self) -> Dict[str, Any]:
        """데이터베이스 통계 도구"""
        try:
            stats = self.rag_system.get_database_stats()
            return {
                "success": True,
                "stats": stats,
                "message": f"총 {stats.get('total_chunks', 0)}개 청크, {stats.get('unique_files', 0)}개 파일"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "통계 조회에 실패했습니다."
            }
    
    def get_conversation_history(self) -> Dict[str, Any]:
        """대화 히스토리 조회 도구"""
        try:
            history = self.rag_system.get_conversation_history()
            return {
                "success": True,
                "history": history,
                "count": len(history),
                "message": f"총 {len(history)}개의 대화 기록이 있습니다."
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "대화 히스토리 조회에 실패했습니다."
            }
    
    def search_previous_context(self, query: str) -> Dict[str, Any]:
        """이전 대화 맥락에서 관련 정보 검색"""
        try:
            history = self.rag_system.get_conversation_history()
            if not history:
                return {
                    "success": False,
                    "message": "이전 대화 기록이 없습니다."
                }
            
            # 이전 대화에서 언급된 파일명이나 키워드 추출
            mentioned_files = []
            mentioned_topics = []
            
            for conv in history[-5:]:  # 최근 5개 대화만 확인
                question = conv.get('question', '')
                response = conv.get('response', '')
                
                # 개선된 파일명 패턴 찾기
                import re
                
                # 1. 확장자가 있는 파일명 (기존)
                file_patterns_with_ext = [
                    r'([가-힣a-zA-Z0-9_\-\.]+\.(?:txt|pdf|docx?|jpg|jpeg|png|bmp|tiff))',  # 모든 문자 + 확장자
                ]
                
                # 2. 확장자가 없는 파일명 (새로 추가)
                file_patterns_without_ext = [
                    r'([가-힣a-zA-Z0-9_\-\.]{2,20})',  # 2-20자 파일명 (확장자 없음)
                ]
                
                # 3. 날짜 패턴 (기존)
                date_patterns = [
                    r'(\d{4})',  # 4자리 숫자 (날짜)
                    r'(\d{2})',  # 2자리 숫자
                ]
                
                # 확장자가 있는 파일명 찾기
                for pattern in file_patterns_with_ext:
                    matches = re.findall(pattern, question + response)
                    mentioned_files.extend(matches)
                
                # 확장자가 없는 파일명 찾기 (더 정교한 필터링)
                for pattern in file_patterns_without_ext:
                    matches = re.findall(pattern, question + response)
                    # 필터링: 실제 파일명일 가능성이 높은 것만 선택
                    for match in matches:
                        # 너무 짧거나 일반적인 단어는 제외
                        if (len(match) >= 3 and 
                            match not in ['문서', '파일', '이미지', '보고서', '분석', '요약', '비교'] and
                            not match.isdigit()):  # 순수 숫자는 제외
                            mentioned_files.append(match)
                
                # 날짜 패턴 찾기
                for pattern in date_patterns:
                    matches = re.findall(pattern, question + response)
                    mentioned_files.extend(matches)
                
                # 키워드 추출
                keywords = ['문서', '이미지', '파일', '내용', '분석', '비교', '요약']
                for keyword in keywords:
                    if keyword in question or keyword in response:
                        mentioned_topics.append(keyword)
            
            # 중복 제거
            mentioned_files = list(set(mentioned_files))
            mentioned_topics = list(set(mentioned_topics))
            
            return {
                "success": True,
                "mentioned_files": mentioned_files,
                "mentioned_topics": mentioned_topics,
                "recent_history": history[-3:],  # 최근 3개 대화
                "message": f"이전 대화에서 {len(mentioned_files)}개 파일, {len(mentioned_topics)}개 주제가 언급되었습니다."
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "이전 맥락 검색에 실패했습니다."
            }
    
    def execute_react_cycle(self, query: str, max_steps: int = 10) -> Dict[str, Any]:
        """ReAct 사이클 실행 (대화 히스토리 통합)"""
        steps = []
        current_query = query
        
        for step in range(max_steps):
            # 1. Thought (사고)
            thought = self.generate_thought(current_query, steps)
            
            # 2. Action (행동)
            action_result = self.execute_action(thought, steps)
            
            # 3. 실제 도구 실행
            actual_result = self.execute_tool(action_result, current_query)
            
            # 4. Observation (관찰)
            observation = actual_result.get("message", action_result.get("message", "작업 완료"))
            
            # 단계 기록
            step_record = {
                "step": step + 1,
                "thought": thought,
                "action": action_result.get("action", ""),
                "observation": observation,
                "success": actual_result.get("success", False),
                "tool_result": actual_result
            }
            steps.append(step_record)
            
            # 작업이 완료되었는지 확인
            if self.is_task_complete(actual_result, current_query):
                break
            
            # 다음 단계를 위한 쿼리 업데이트
            current_query = f"이전 결과: {observation}. 다음 단계를 진행하세요."
        
        return {
            "success": True,
            "steps": steps,
            "final_result": self.generate_final_response(steps, query)
        }
    
    def execute_tool(self, action_result: Dict, query: str) -> Dict[str, Any]:
        """실제 도구 실행"""
        action = action_result.get("action", "")
        
        try:
            if action == "search_documents":
                search_query = action_result.get("search_query", query)
                return self.search_documents(search_query)
            
            elif action == "search_images":
                return self.search_images(query)
            
            elif action == "add_document":
                return self.add_document("")  # 파일 경로는 별도 처리 필요
            
            elif action == "add_image":
                return self.add_image("")  # 파일 경로는 별도 처리 필요
            
            elif action == "summarize":
                return self.summarize_content(query)
            
            elif action == "compare_documents":
                return self.compare_documents("", "")  # 문서 내용은 별도 처리 필요
            
            elif action == "analyze_image":
                return self.analyze_image("")  # 이미지 경로는 별도 처리 필요
            
            elif action == "get_database_stats":
                return self.get_database_stats()
            
            elif action == "get_conversation_history":
                return self.get_conversation_history()
            
            elif action == "search_previous_context":
                return self.search_previous_context(query)
            
            elif action == "list_uploaded_filenames":
                # LLM 분석 결과에서 file_type을 받아서 전달하도록 개선 필요
                file_type = action_result.get("file_type", "all")
                return self.list_uploaded_filenames(file_type)
            
            else:
                return {
                    "success": False,
                    "message": f"알 수 없는 도구: {action}"
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": f"도구 실행 중 오류 발생: {str(e)}"
            }
    
    def generate_thought(self, query: str, previous_steps: List[Dict]) -> str:
        """사고 과정 생성 (대화 히스토리 고려)"""
        # 대화 히스토리 확인
        history_result = self.get_conversation_history()
        context_result = self.search_previous_context(query)
        
        query_lower = query.lower()
        
        # 이전 대화 참조 키워드 확인
        reference_keywords = ['아까', '이전', '앞서', '방금', '지난번', '비교', '같이', '함께']
        is_reference = any(keyword in query_lower for keyword in reference_keywords)
        
        if is_reference and context_result.get("success", False):
            mentioned_files = context_result.get("mentioned_files", [])
            mentioned_topics = context_result.get("mentioned_topics", [])
            
            if mentioned_files:
                return f"이전 대화에서 언급된 파일들({', '.join(mentioned_files[:3])})을 참조하여 작업을 수행해야겠다."
            elif mentioned_topics:
                return f"이전 대화에서 언급된 주제들({', '.join(mentioned_topics)})을 고려하여 작업을 수행해야겠다."
            else:
                return "이전 대화 맥락을 확인하고 관련 작업을 수행해야겠다."
        
        # 일반적인 작업 분류
        if "검색" in query_lower or "찾" in query_lower:
            if "문서" in query_lower:
                return "문서를 검색해야겠다."
            elif "이미지" in query_lower:
                return "이미지를 검색해야겠다."
            else:
                return "관련 자료를 검색해야겠다."
        
        elif "추가" in query_lower or "업로드" in query_lower:
            if "문서" in query_lower:
                return "문서를 추가해야겠다."
            elif "이미지" in query_lower:
                return "이미지를 추가해야겠다."
            else:
                return "자료를 추가해야겠다."
        
        elif "요약" in query_lower:
            return "내용을 요약해야겠다."
        
        elif "비교" in query_lower:
            return "문서들을 비교해야겠다."
        
        elif "분석" in query_lower:
            return "자료를 분석해야겠다."
        
        else:
            return "사용자의 요청을 처리해야겠다."
    
    def execute_action(self, thought: str, previous_steps: List[Dict]) -> Dict[str, Any]:
        """행동 실행 (대화 히스토리 고려)"""
        # LLM 기반 의미 분류로 파일명 리스트 요청 판별
        # 만약 is_filename_list_request를 호출하는 코드가 있다면, 아래처럼 LLM 기반 analyze_query_intent만 사용하도록 변경
        # 예시:
        # 기존 코드
        # if self.is_filename_list_request(question):
        #     # 파일명 리스트 요청 처리
        #     ...

        # 수정 후
        # intent = self.analyze_query_intent(question)
        # if intent["search_type"] in ["list_filenames", "list_image_filenames", "list_document_filenames"]:
        #     # 파일명 리스트 요청 처리
        #     ...
        
        # 이전 대화 참조가 있는 경우
        if "이전 대화" in thought.lower() or "언급된" in thought.lower():
            context_result = self.search_previous_context("")
            if context_result.get("success", False):
                mentioned_files = context_result.get("mentioned_files", [])
                
                if mentioned_files:
                    # 이전에 언급된 파일들로 검색
                    search_query = " ".join(mentioned_files[:2])  # 최대 2개 파일명 사용
                    return {
                        "action": "search_documents",
                        "success": True,
                        "message": f"이전에 언급된 파일들({', '.join(mentioned_files[:3])})을 검색합니다.",
                        "search_query": search_query
                    }
                else:
                    return {
                        "action": "get_conversation_history",
                        "success": True,
                        "message": "이전 대화 히스토리를 확인합니다."
                    }
        
        # 사고에 따른 도구 선택
        if "검색" in thought.lower():
            if "문서" in thought.lower():
                return {
                    "action": "search_documents",
                    "success": True,
                    "message": "문서 검색을 수행합니다."
                }
            elif "이미지" in thought.lower():
                return {
                    "action": "search_images", 
                    "success": True,
                    "message": "이미지 검색을 수행합니다."
                }
            else:
                return {
                    "action": "search_documents",
                    "success": True,
                    "message": "일반 검색을 수행합니다."
                }
        
        elif "추가" in thought.lower():
            return {
                "action": "add_document",
                "success": True,
                "message": "자료 추가를 수행합니다."
            }
        
        elif "요약" in thought.lower():
            return {
                "action": "summarize",
                "success": True,
                "message": "요약을 수행합니다."
            }
        
        elif "비교" in thought.lower():
            return {
                "action": "compare_documents",
                "success": True,
                "message": "문서 비교를 수행합니다."
            }
        
        elif "분석" in thought.lower():
            return {
                "action": "analyze_image",
                "success": True,
                "message": "분석을 수행합니다."
            }
        
        else:
            return {
                "action": "get_database_stats",
                "success": True,
                "message": "기본 정보를 조회합니다."
            }
    
    def is_task_complete(self, action_result: Dict, original_query: str) -> bool:
        """작업 완료 여부 확인"""
        # 간단한 완료 조건
        if action_result.get("success", False):
            return True
        return False
    
    def generate_final_response(self, steps: List[Dict], original_query: str) -> str:
        """최종 응답 생성 (대화 히스토리 맥락 포함)"""
        successful_steps = [step for step in steps if step.get("success", False)]
        
        if not successful_steps:
            return "작업을 완료하지 못했습니다."
        
        # 대화 히스토리 확인
        history_result = self.get_conversation_history()
        context_result = self.search_previous_context(original_query)
        
        # 마지막 성공한 단계의 관찰 결과를 기반으로 응답 생성
        last_observation = successful_steps[-1].get("observation", "")
        last_tool_result = successful_steps[-1].get("tool_result", {})
        
        response = f"📋 작업 완료!\n\n"
        response += f"🔍 원본 질문: {original_query}\n\n"
        
        # 이전 대화 참조가 있는 경우 맥락 정보 추가
        reference_keywords = ['아까', '이전', '앞서', '방금', '지난번', '비교', '같이', '함께']
        is_reference = any(keyword in original_query.lower() for keyword in reference_keywords)
        
        if is_reference and context_result.get("success", False):
            mentioned_files = context_result.get("mentioned_files", [])
            if mentioned_files:
                response += f"🔄 이전 대화 참조: {', '.join(mentioned_files[:3])} 파일을 참조했습니다.\n\n"
        
        response += f"📊 실행 단계: {len(steps)}단계\n"
        response += f"✅ 성공 단계: {len(successful_steps)}단계\n\n"
        
        # 파일명 리스트 도구 결과 포맷팅
        if last_tool_result.get("filenames"):
            response += "업로드된 파일 목록:\n"
            for fname in last_tool_result["filenames"]:
                response += f"- {fname}\n"
            response += f"총 {last_tool_result['count']}개 파일\n\n"
        
        # 도구 실행 결과가 있는 경우 상세 정보 추가
        if last_tool_result:
            if "results" in last_tool_result:
                results = last_tool_result["results"]
                if results:
                    response += f"📄 검색된 자료: {len(results)}개\n"
                    for i, result in enumerate(results[:3], 1):
                        file_name = result.get("metadata", {}).get("file_name", "unknown")
                        response += f"  {i}. {file_name}\n"
                    response += "\n"
            
            elif "history" in last_tool_result:
                history = last_tool_result["history"]
                if history:
                    response += f"💬 대화 히스토리: {len(history)}개 기록 확인\n\n"
        
        response += f"📝 최종 결과:\n{last_observation}"
        
        return response
    
    def run(self, query: str) -> Dict[str, Any]:
        """Agent 실행"""
        try:
            logger.info(f"ReAct DocStore Agent 실행: {query}")
            
            # ReAct 사이클 실행
            result = self.execute_react_cycle(query)
            
            # 실행 히스토리에 추가
            self.execution_history.append({
                "query": query,
                "result": result,
                "timestamp": datetime.now().isoformat()
            })
            
            return result
            
        except Exception as e:
            logger.error(f"Agent 실행 실패: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "Agent 실행 중 오류가 발생했습니다."
            }
    
    def get_execution_history(self) -> List[Dict[str, Any]]:
        """실행 히스토리 반환"""
        return self.execution_history.copy()
    
    def clear_execution_history(self):
        """실행 히스토리 초기화"""
        self.execution_history = []
        logger.info("Agent 실행 히스토리가 초기화되었습니다.")

    def list_uploaded_filenames(self, file_type: str = "all") -> dict:
        """업로드된 모든 파일명을 반환하는 도구"""
        try:
            result = self.rag_system.list_uploaded_filenames(file_type)
            return result
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "message": "파일명 조회에 실패했습니다."
            } 