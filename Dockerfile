FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy ALL required inference artifacts
COPY predict.py grade.py ./
COPY model.pkl feature_columns.pkl category_levels.pkl ./

ENTRYPOINT ["python", "grade.py"]