# The web app image: Folio compiled to static files, served by nginx.
#
# Two stages: Node compiles the app, then only the result (HTML, CSS,
# JavaScript, fonts) is copied into the nginx image. Node is not in it.

FROM node:24-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci
COPY . .
# The demo usernames for the "Sign in all" box of the login page (empty = no box).
# Vite writes them into the JavaScript, so they are chosen at build time.
ARG VITE_DEMO_USERS=
ENV VITE_DEMO_USERS=${VITE_DEMO_USERS}
RUN npm run build

FROM nginx:1.30-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
