FROM python:3.12-slim

# set working directory
WORKDIR /app

# system dependencies (optional but safe)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# copy requirements first (cache-friendly)
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# copy source code
COPY src ./src
COPY model.joblib ./model.joblib

# expose port
EXPOSE 8000

# run FastAPI via uvicorn
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
