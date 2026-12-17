# Theme: Glassy Dark

`ui/theme.css` is the single source of colour tokens. It is served at `/theme.css` (listed in `ui/server.py`'s `_static`), linked in `index.html` before the page `<style>`, and read by `agent.css` through the same variable names. No framework, no build step, no `backdrop-filter`.

## Tokens
- Kept names: `--bg --surface --surface-2 --surface-3 --line --line-soft --ink --ink-soft --ink-muted --accent --accent-hover --accent-ink --accent-tint --accent-text --code-bg ...`. Only values change per theme.
- `--accent` stays a **solid** colour (mint `#7cf5e0`): `agent.css` uses it in `color-mix`, borders and focus rings. The gradient is `--accent-grad` (mint to violet) and is used only on the active rail icon, the user bubble, Send and the progress bars.
- `--surface` stays **opaque** for modals, popovers, the top bar and code blocks. `--glass` / `--glass-line` (translucent white) are for cards and panels only.
- Light theme keeps the old palette; `--glass` there is just `--surface`.
- The saved choice lives in `localStorage` key `colibri.mascot.theme` (a legacy key kept on purpose); `<html data-theme="dark">` is the default.

## Rules for new CSS
1. Use the tokens, not hex values. Dark-only overrides are prefixed `html[data-theme="dark"]` so they beat the page's later rules.
2. Glass = flat translucent fill + thin border over the two-gradient `body` background. No `backdrop-filter` and no `background-attachment: fixed` (slow in WebKitGTK).
3. Animate `transform` and `opacity` only; `prefers-reduced-motion` is honoured in `theme.css`.
4. No external fonts: the stack falls back to the system font.
5. Fixed palettes (mascot art, Monitor sparklines and map legend, code blocks) are deliberate and not themed: they read fine on the dark background.

Changing a token value is enough to retheme every page. Test with `python3 -m unittest discover -s ui/tests` and look at the page in the real window (WebKit), not only in Chromium.
