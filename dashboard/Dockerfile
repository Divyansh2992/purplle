FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir httpx
COPY web_dashboard.py .
CMD ["python", "web_dashboard.py", "--api", "http://api:8000", "--store", "ST1008", "--port", "8001"]
