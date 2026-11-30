FROM nginx:1.27-alpine

# Defaults point at the backend Service's cluster DNS name.
# Override with env vars (Kubernetes deployment.yaml, docker-compose.yml).
ENV BACKEND_HOST=backend-app-service.mlops.svc.cluster.local \
    BACKEND_PORT=80

# The nginx image renders /etc/nginx/templates/*.template into
# /etc/nginx/conf.d/ at startup, substituting environment variables.
COPY default.conf.template /etc/nginx/templates/default.conf.template

RUN rm -rf /usr/share/nginx/html/*
COPY index.html /usr/share/nginx/html/index.html

EXPOSE 80
