FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir -e ".[app]"
# The dataset is not baked in: run `make data benchmark report` first or mount data/ and results/.
VOLUME ["/app/data", "/app/results"]
EXPOSE 8000
CMD ["python", "-m", "clinical_risk.app", "--host", "0.0.0.0"]
