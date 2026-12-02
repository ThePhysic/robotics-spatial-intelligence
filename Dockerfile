FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ make libbullet-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /p4
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY simulation simulation
RUN cmake -S simulation -B /tmp/p4-build -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/p4-build --parallel 2 && ctest --test-dir /tmp/p4-build --output-on-failure && cp /tmp/p4-build/p4-sim /usr/local/bin/p4-sim
COPY slam slam
COPY evaluation evaluation
COPY integrations integrations
COPY scripts scripts
COPY tests tests
COPY pytest.ini .
ENV MPLBACKEND=Agg
CMD ["python","scripts/flagship.py","/usr/local/bin/p4-sim","/out/indoor"]
