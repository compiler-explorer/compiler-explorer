FROM node:24-slim

WORKDIR /app

COPY package.json ./
COPY bin/ ./bin/
COPY src/ ./src/

RUN chmod +x /app/bin/cli.mjs \
    && mkdir -p /compilers \
    && chown -R node:node /app /compilers

USER node

ENV CE_LOCAL_HOST=0.0.0.0 \
    CE_LOCAL_PORT=10240 \
    CE_COMPILER_DIR=/compilers

EXPOSE 10240

ENTRYPOINT ["node", "/app/bin/cli.mjs"]
