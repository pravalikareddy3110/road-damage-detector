# Hugging Face Space (Docker) for the Road Damage Detector.
# It builds the app straight from the public GitHub repo, so the Space only needs this file and README.md.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git git-lfs \
    && rm -rf /var/lib/apt/lists/* && git lfs install --system
RUN useradd -m -u 1000 user

WORKDIR /app
ARG REPO=https://github.com/pravalikareddy3110/road-damage-detector.git
ARG REF=main
RUN git clone --depth 1 --branch "$REF" "$REPO" . && git lfs pull \
    && test "$(stat -c %s model/model.pth)" -gt 1000000 \
    && rm -rf .git && chown -R user /app

RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

USER user
ENV HOST=0.0.0.0 PYTHONUNBUFFERED=1
EXPOSE 5000
CMD ["python", "app.py"]
