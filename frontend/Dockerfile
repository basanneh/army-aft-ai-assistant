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

# Runs as the unprivileged user "nginx" (uid 101).
FROM nginxinc/nginx-unprivileged:1.30.6-alpine@sha256:f5116ed4606f3eb015dd4a8e28cb9b351476dc0ad4bc6e9f93b19cec130cdf03
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /build/dist /usr/share/nginx/html
EXPOSE 8080
