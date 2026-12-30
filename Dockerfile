FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy scipy onnxruntime fastapi uvicorn
COPY nabda nabda
COPY models models
COPY web web
RUN useradd -m app
USER app
EXPOSE 8000
CMD ["uvicorn", "nabda.api:app", "--host", "0.0.0.0", "--port", "8000"]
