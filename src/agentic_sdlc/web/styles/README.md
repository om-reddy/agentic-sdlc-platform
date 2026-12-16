# Dashboard styles (Tailwind CSS)

- **Source:** `app.css` in this folder: Tailwind configuration (v4 uses CSS, not a JS config
  file) and a few reusable component classes.
- **Output:** `../static/css/app.css`: minified and **committed**, so the app runs and deploys
  without any build tools. This is a documented exception to the "do not commit generated
  files" rule.

## Rebuild after changing templates or `app.css`

```bash
scripts/build_css.sh            # build once
scripts/build_css.sh --watch    # rebuild on every change while developing
```

The script downloads the pinned Tailwind CSS standalone CLI (no Node.js project needed) into
`.tools/` (ignored by git) and verifies its SHA-256 checksum before using it. Commit the
updated `static/css/app.css` together with the template changes.

## Content-Security-Policy rules for templates

The app only allows scripts and styles from its own files, so in templates:

- no inline `<script>` blocks and no `style="..."` attributes (use Tailwind classes)
- no external fonts, scripts, stylesheets or images
