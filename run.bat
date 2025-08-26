@echo off
echo RAG 챗봇 시스템을 시작합니다...

REM 가상환경 활성화
call venv\Scripts\activate

REM 의존성 설치 확인
echo 의존성을 확인하고 설치합니다...
pip install -r requirements.txt

REM 애플리케이션 실행
echo 애플리케이션을 시작합니다...
python app.py

pause 