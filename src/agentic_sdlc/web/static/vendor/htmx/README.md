# Vendored: htmx

| | |
|---|---|
| Project | htmx, by Big Sky Software and contributors — <https://htmx.org> |
| Version | 2.0.11 |
| Source | npm package `htmx.org@2.0.11`, file `dist/htmx.min.js` (unmodified) |
| npm integrity | `sha512-Thx/WtpeOQqSrqBCw/A1cwGJGg4UrVa3+sW0GmrM3p4gJgO89ecH4qtbnyzDDWFvBTqjnIMCgELTNt636dtamA==` |
| SHA-256 of `htmx.min.js` | `d6fdc75f204e6bdefa99b69bf1e6d4ac69b8a364f77929f45c13476b4000f717` |
| License | Zero-Clause BSD (0BSD) — full text in [`LICENSE`](LICENSE) |

## Why it is vendored

Serving htmx from this application, instead of a third-party CDN, lets the
Content-Security-Policy allow scripts from our own origin only, and removes a runtime
dependency on an external service.

## Upgrading

1. `npm pack htmx.org@<version>` in an empty temporary folder, then extract it.
2. Copy `package/dist/htmx.min.js` and `package/LICENSE` here, unmodified.
3. Update the version, integrity and SHA-256 values above (`shasum -a 256 htmx.min.js`).
