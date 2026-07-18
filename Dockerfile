FROM python:3.11-slim

WORKDIR /app

# No third-party dependencies -- stdlib only.
COPY . /app

# Sanity: fail the build if any disallowed import sneaks in.
RUN ! grep -RnE '^\s*(import|from)\s+(requests|urllib|socket|http|openai|pyarrow|pandas|lerobot|torch)\b' \
      --include='*.py' /app/migrate /app/data /app/tests /app/run_demo.py

RUN python3 -m unittest discover -s tests -v

CMD ["python3", "run_demo.py"]
