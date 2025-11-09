FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

COPY . .

ENV MLFLOW_TRACKING_URI=./mlruns
ENV PREFECT_HOME=/app/.prefect

CMD ["python", "src/prefect_flow.py"]
