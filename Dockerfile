FROM python:3.13-slim
RUN useradd -m -u 1000 app
WORKDIR /home/app/src
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=app:app . .
USER app
ENV HOME=/home/app PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
