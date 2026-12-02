# Agentkollen – Android-appen

Samma app som https://fredriklofsten.github.io/tradingbot/agenter/ men som en riktig app att installera.

- Webbkoden ligger i `../docs/agenter/` – ändra där, så byggs både webbappen och Android-appen om.
- GitHub Actions ("Bygg Agentkollen-appen") skapar en APK och lägger den under Releases.
- Ladda ner: https://github.com/fredriklofsten/tradingbot/releases/download/agentkollen/Agentkollen.apk
- `agentkollen.keystore` är en egen debug-nyckel (lösenord `android`) så att nya versioner kan installeras ovanpå den gamla.
