# file_name 오류 해결 리포트

## 1. 문제 현상

1.1. 모든 질문(문서/이미지/일반질문 등)에 대해  
`❌ 응답 생성 중 오류 발생: 'file_name'`  
KeyError가 반복적으로 발생함.

1.2. debug.log, 콘솔 등에서 `'file_name'` 관련 에러가 계속 기록됨.

---

## 2. 시행착오 및 수정 내용

### 2.1. 코드 방어 로직 추가 시도

2.1.1. `generate_template_response` 등 주요 함수에서  
`metadata.get('file_name', 'unknown')`  
패턴으로 file_name이 없을 때 안전하게 처리하도록 수정.

2.1.2. metadata가 None이거나 dict가 아닐 때도 빈 dict로 보정하는 코드 추가.

---

### 2.2. DB(벡터DB) 초기화 및 재업로드

2.2.1. 기존 DB에 잘못된 데이터가 남아있을 가능성을 고려해  
DB를 완전히 삭제/초기화 후, 문서와 이미지를 새로 업로드.

---

### 2.3. print/logger로 context_documents 구조 확인 시도

2.3.1. context_documents의 실제 구조를 print/logger로 출력해  
데이터 구조 문제를 파악하려 했으나,  
로그가 찍히지 않아 실행 경로/환경 문제도 의심.

---

### 2.4. 실행 환경/코드 경로 점검

2.4.1. 여러 번 서버 재시작,  
실행 경로/가상환경/코드 경로 일치 여부 확인.

---

### 2.5. 직접 참조 코드 발견 및 수정

2.5.1. app.py에서  
```python
response += f"{i}. {type_emoji} {source['file_name']} (유사도: {source['similarity_score']:.2f})\n"
```
처럼 file_name을 **직접 참조**하는 코드가 남아 있었음.

2.5.2. 이 부분에서 source에 file_name이 없으면 KeyError가 발생.

2.5.3. 아래와 같이 get 패턴으로 수정:
```python
response += f"{i}. {type_emoji} {source.get('file_name', 'unknown')} (유사도: {source.get('similarity_score', 0):.2f})\n"
```

---

### 2.6. 코드 전체에서 file_name 직접 참조 제거

2.6.1. rag_agent.py 등 다른 파일에서는 이미 get 패턴이 적용되어 있었음.

2.6.2. document_processor.py, image_processor.py 등에서는  
file_name이 항상 포함되어 반환되고 있었음.

---

## 3. 결과 및 추가 개선점

3.1. file_name 오류가 완전히 사라짐.

3.2. 챗봇이 정상적으로 답변을 생성함.

3.3. 일부 응답에서 file_name이 "unknown"으로 표시되는 것은  
DB에 저장할 때 metadata에 file_name이 누락된 경우임.  
→ add_documents_to_database, add_images_to_database 등에서  
metadata에 file_name이 항상 들어가도록 추가 점검 필요.

---

## 4. 요약

4.1. **문제의 본질:** file_name을 직접 참조하는 코드가 남아있었음.

4.2. **해결:** 모든 참조를 get 패턴으로 변경하여 KeyError 방지.

4.3. **추가:** DB 저장 시 metadata에 file_name이 항상 들어가도록 점검 필요.

--- 