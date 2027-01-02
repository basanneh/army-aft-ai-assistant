# The web image (AFT-025): the production build, served by Nginx, which also
# forwards /api/ to the API. See the root README, "Containers".
#
# Every base image has a tag for readers and a digest, which is what is pulled.

FROM node:24.23.0-trixie-slim@sha256:83079001d4ca6bf276035aa1c7b819b9542fc87a858a4fdc52ccc014bbf92143 AS build
WORKDIR /build
COPY package.json package-lock.json .npmrc ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY . .
RUN npm run build \
    # The license notices must be served with the bundle, at a visible path.
    && mv dist/.vite/license.md dist/THIRD-PARTY-LICENSES.txt \
    && rmdir dist/.vite

FROM nginx:1.30.9-alpine-slim@sha256:2192246648c6f5e77d39051cc572201eca0eb006a4bad0347eeab4768415b682
# Security updates that are newer than the base image. Exact versions: a build
# gives these packages or fails. When Alpine replaces one, or the base image
# includes them, update or remove this list (README, "CI/CD").
RUN apk add --no-cache \
    busybox=1.37.0-r35 busybox-binsh=1.37.0-r35 ssl_client=1.37.0-r35 zlib=1.4-r0
# Without root, Nginx cannot change its user or write to /run.
RUN sed -i -e '/^user /d' -e 's,/run/nginx.pid,/tmp/nginx.pid,' /etc/nginx/nginx.conf
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /build/dist /usr/share/nginx/html
USER 101:101
# Fails the build if the configuration is invalid for this user.
RUN nginx -t && rm -rf /tmp/*
EXPOSE 8080
