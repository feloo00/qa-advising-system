FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV QA_REQUIRE_LOGIN=1 QA_USERS_FILE=/data/users.json QA_DATA_DIR=/data/dataset
VOLUME /data
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request as u;u.urlopen('http://localhost:8501/_stcore/health')"
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
