# Tradingbot (låtsaspengar)

Webbappen ligger i `docs/` och uppdateras automatiskt varje vardag 22:40 (svensk vintertid) av GitHub Actions.

## Kom igång (en gång)
1. Skapa ett nytt repo på github.com, t.ex. `tradingbot` (Public, så GitHub Pages är gratis).
2. Ladda upp alla filer från zip-filen (dra in hela innehållet på "uploading an existing file").
   Viktigt: mappen `.github/workflows` måste följa med.
3. Settings → Pages → Source: "Deploy from a branch", branch `main`, mapp `/docs` → Save.
4. Settings → Actions → General → Workflow permissions: "Read and write permissions" → Save.
5. (Valfritt) Settings → Secrets and variables → Actions → New secret
   `ANTHROPIC_API_KEY` = din nyckel, så läser Claude nyheterna.
6. Actions → "Daglig papperstrading" → "Run workflow" för att köra direkt.

Appen finns sedan på https://DITTNAMN.github.io/tradingbot/
Öppna den i mobilen → Dela → "Lägg till på hemskärmen".

## Tradingstilar (stilar.py)

Boten övar på fem sätt att handla med låtsaspengar, tre varianter var med 100 000 kr per variant:
scalping (minutdata, svenska aktier), daytrading (öppningsintervall-utbrott på 5-minutersdata), swingtrading
(köp dippar i uppåttrend, håll 2–15 dagar), copy trading (hedgefonderna via GURU, Warren Buffett via BRK-B)
och algotrading (= AI-portföljen). Alla avgifter räknas med. Resultaten syns i appen under "Tradingstilar".
Filer: `stilar_konton.json`, `stilar_historik.csv`, `stilar_affarer.csv`.
