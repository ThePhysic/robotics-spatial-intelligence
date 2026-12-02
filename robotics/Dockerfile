FROM ros:jazzy-ros-base
RUN apt-get update && apt-get install -y --no-install-recommends python3-opencv python3-scipy python3-pytest && rm -rf /var/lib/apt/lists/*
WORKDIR /p4
ENV PYTHONPATH=/p4
