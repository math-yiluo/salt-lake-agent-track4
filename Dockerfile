# Agenthon 2026 Track 4 submission image. Standard library only: nothing is downloaded at run
# time, no model weights are bundled, and the only egress is the House route via the injected
# proxy variables.
# Release packaging: pin the base resolved by the Final build.
FROM docker.io/library/python@sha256:2d44738ebf4ce5f63b9d9ea871e9c7cfdc0426f7b0c97cac915fd88ded1d86bb
LABEL qfbench2.interface_version="2.0"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
WORKDIR /app
COPY t4agent /app/t4agent
RUN python -m compileall -q /app/t4agent \
 && printf '#!/bin/sh\nexec python -m t4agent "$@"\n' > /usr/local/bin/analyze \
 && chmod 0755 /usr/local/bin/analyze \
 && chmod -R a+rX /app
# No ENTRYPOINT: the harness runs `<image> analyze --task ... --corpus ... --out ...`.
CMD ["analyze", "--help"]
