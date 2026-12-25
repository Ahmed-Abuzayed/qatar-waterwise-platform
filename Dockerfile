# One image for the dashboard, the API and the scripts.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /app

# Packages come first, so that a change in the code does not install them again.
COPY requirements.txt ./
RUN grep -v '^-e' requirements.txt > /tmp/packages.txt && pip install -r /tmp/packages.txt

COPY . .
RUN pip install --no-deps -e .

# The program runs without root rights and can only write data and evaluation results.
RUN useradd --create-home waterwise && chown -R waterwise:waterwise data evaluation
USER waterwise

EXPOSE 8000 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
