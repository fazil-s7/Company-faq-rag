# Use Python 3.12 slim image for a smaller footprint and better security
FROM python:3.12-slim

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies (required for some Python packages and healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy only the requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install Python dependencies without caching the pip packages
RUN pip install --no-cache-dir -r requirements.txt

# Create necessary directories for persistent storage so the app doesn't fail on startup
RUN mkdir -p /app/data /app/chroma_db

# Copy the rest of the application source code
COPY . .

# Expose the default Streamlit port
EXPOSE 8501

# Streamlit-specific environment variables to run headlessly
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true

# Start the Streamlit frontend application
CMD ["streamlit", "run", "src/frontend/app.py"]
