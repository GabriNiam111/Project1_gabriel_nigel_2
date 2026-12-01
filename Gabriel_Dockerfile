FROM python:3.13-slim

WORKDIR /app

COPY Requirements.txt .
RUN pip install --no-cache-dir -r Requirements.txt

COPY . .
RUN sed -i 's/\r$//' run.sh && chmod +x run.sh

CMD ["bash", "run.sh"]