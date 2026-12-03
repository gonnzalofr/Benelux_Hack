# The Dobot service for the Jetson (linux/arm64). Run `python sync_driver.py` first: it copies
# the driver from src/benelux_hack into vendor/, the only way it can reach this build context.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# pydobot pins pyserial==3.4; it works with 3.5, so it goes in without its dependencies.
RUN pip install --no-cache-dir "pyserial>=3.5" \
    && pip install --no-cache-dir --no-deps pydobot==1.3.2

WORKDIR /app
COPY vendor/benelux_hack/ /app/benelux_hack/
COPY app.py /app/app.py

EXPOSE 8070
CMD ["python", "app.py"]
