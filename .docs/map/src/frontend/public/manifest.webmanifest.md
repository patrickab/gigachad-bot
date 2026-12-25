# `src/frontend/public/manifest.webmanifest`

Web app manifest that lets a phone install the phone UI to its home screen.

Consumes:
- The icons in `public/icons/`

Provides:
- A standalone app whose start page and scope are `./m`, relative so it works under a base path

Invariants:
- Its theme and background colour equal the phone layout's theme colour, the dark page colour, kept by hand

## Directory

- [`src/frontend/public/`](../public.md)
