FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY canonical.py worker.py verify_chain.py ./

CMD ["python", "-u", "worker.py"]
