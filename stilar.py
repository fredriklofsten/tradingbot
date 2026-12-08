"""
Tradingstilar: boten övar på fem sätt att handla, med låtsaspengar.

  scalping     – mycket korta affärer (minuter) på minutdata
  daytrading   – köp och sälj samma dag (öppningsintervall-utbrott på 5-minutersdata)
  swing        – håll några dagar upp till två veckor (köp dippar i aktier som går uppåt)
  algotrading  – det är AI-portföljen i tradingbot.py (jämförs här)
  kopiera      – kopiera andra: proffsens hedgefonder (ETF:n GURU) och Warren Buffett (BRK-B)

Varje stil har tre varianter med olika inställningar som tävlar mot varandra med 100 000 kr var.
Så lär sig boten vilka inställningar – och vilka stilar – som faktiskt fungerar efter avgifter.

Körs efter den vanliga papperstradingen:  python stilar.py 2026-12-07   (börsdagen)

Förenklingar (ärligt):
  - Minutdata från Yahoo är ungefärlig: riktig scalping görs på sekunder med direkt börsdata.
  - Varje affär kostar som i tradingbot.py (0,15 % svenska, 0,40 % amerikanska inkl. valutaväxling)
    plus en spread. Det är just avgifterna som brukar äta upp korta affärer – det ska synas.
  - Värden räknas i procent på insatt belopp (valutakursens rörelse tas inte med).
"""
import json
import os
import sys
import warnings
from datetime import date

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DIR = os.path.dirname(os.path.abspath(__file__))
F_KONTON = os.path.join(DIR, "stilar_konton.json")
F_HIST = os.path.join(DIR, "stilar_historik.csv")
F_AFF = os.path.join(DIR, "stilar_affarer.csv")

US = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "JNJ", "XOM", "PG",
      "KO", "WMT", "V", "UNH", "HD"]
SE = ["VOLV-B.ST", "ERIC-B.ST", "INVE-B.ST", "ATCO-A.ST", "ABB.ST", "AZN.ST", "SEB-A.ST",
      "SHB-A.ST", "HM-B.ST", "SAND.ST", "ASSA-B.ST", "ESSITY-B.ST", "HEXA-B.ST", "SKF-B.ST",
      "TELIA.ST", "EVO.ST", "SWED-A.ST", "ALFA.ST"]
START_CASH = 100_000
SPREAD = 0.0005          # halva skillnaden köp/sälj-kurs, per affär


def kostnad(t):
    return 0.0015 + SPREAD + (0.0 if t.endswith(".ST") else 0.0025)


STILAR = {
    "scalping": {"namn": "Scalping", "farg": "#e03131",
                 "kort": "Minutaffärer: köper när kursen snabbt fallit under sitt snitt, säljer vid liten vinst.",
                 "varianter": {
                     "A": {"fall": 0.003, "mal": 0.002, "max_min": 5},
                     "B": {"fall": 0.005, "mal": 0.004, "max_min": 10},
                     "C": {"fall": 0.010, "mal": 0.007, "max_min": 20}}},
    "daytrading": {"namn": "Daytrading", "farg": "#f08c00",
                   "kort": "Köper om kursen bryter över dagens första högsta nivå, säljer senast vid stängning.",
                   "varianter": {
                       "A": {"oppning_min": 15},
                       "B": {"oppning_min": 30},
                       "C": {"oppning_min": 60}}},
    "swing": {"namn": "Swingtrading", "farg": "#2f9e44",
              "kort": "Köper dippar i aktier som går uppåt och håller några dagar till två veckor.",
              "varianter": {
                  "A": {"rsi_under": 5, "max_dagar": 10, "stopp": 0.08},
                  "B": {"rsi_under": 10, "max_dagar": 10, "stopp": 0.08},
                  "C": {"rsi_under": 20, "max_dagar": 15, "stopp": 0.10}}},
    "kopiera": {"namn": "Copy trading", "farg": "#1971c2",
                "kort": "Kopierar andra: hedgefondernas favoriter (GURU) eller Warren Buffett (BRK-B).",
                "varianter": {
                    "A": {"ticker": "GURU", "namn": "Hedgefonderna (GURU)"},
                    "B": {"ticker": "BRK-B", "namn": "Warren Buffett (BRK-B)"}}},
}
DAG_ANDEL = 0.10         # varje intradagsaffär använder 10 % av kontot
MAX_AFFARER_DAG = 10     # högst så många intradagsaffärer per variant och dag
SWING_ANDEL = 0.10       # 10 % per swingposition, högst 10 samtidigt


# ---------------- data ----------------
def hamta(tickers, **kw):
    import yfinance as yf
    df = yf.download(tickers, group_by="ticker", progress=False, auto_adjust=True, threads=True, **kw)
    ut = {}
    for t in tickers:
        try:
            d = df[t].dropna(how="all") if isinstance(df.columns, pd.MultiIndex) else df.dropna(how="all")
        except KeyError:
            continue
        if len(d):
            ut[t] = d
    return ut


def dagens_staplar(d: pd.DataFrame, t: str, dag: str) -> pd.DataFrame:
    tz = "Europe/Stockholm" if t.endswith(".ST") else "America/New_York"
    idx = d.index.tz_convert(tz) if d.index.tz is not None else d.index.tz_localize("UTC").tz_convert(tz)
    d = d.copy()
    d.index = idx
    return d[d.index.date == pd.Timestamp(dag).date()]


# ---------------- konton ----------------
def nytt_konto():
    return {"kassa": float(START_CASH), "poster": {}}


def las_konton():
    k = json.load(open(F_KONTON)) if os.path.exists(F_KONTON) else {"start": None, "senast": None, "konton": {}}
    for s, info in STILAR.items():
        for v in info["varianter"]:
            k["konton"].setdefault(f"{s}_{v}", nytt_konto())
    return k


def affar(rader, dag, konto, t, typ, belopp, pris, resultat=None):
    rader.append({"datum": dag, "konto": konto, "aktie": t, "typ": typ, "belopp": round(belopp, 2),
                  "pris": round(float(pris), 4), "resultat_pct": None if resultat is None else round(resultat * 100, 3)})


# ---------------- stilarna ----------------
def scalping(min1, dag, kontonamn, k, p, rader):
    """Köp när priset ligger `fall` under sitt 20-minuterssnitt, sälj vid `mal` vinst, stopp vid
    1,5 × mal förlust eller efter `max_min` minuter. Bara svenska aktier (amerikanska kostar för mycket i växling)."""
    affarer = 0
    for t in SE:
        if t not in min1 or affarer >= MAX_AFFARER_DAG:
            continue
        d = dagens_staplar(min1[t], t, dag)
        if len(d) < 60:
            continue
        c = d["Close"].to_numpy()
        snitt = pd.Series(c).rolling(20).mean().to_numpy()
        i = 20
        while i < len(c) - 1 and affarer < MAX_AFFARER_DAG:
            if c[i] < snitt[i] * (1 - p["fall"]):
                in_pris = c[i]
                ut_i = min(i + p["max_min"], len(c) - 1)
                for j in range(i + 1, ut_i + 1):
                    r = c[j] / in_pris - 1
                    if r >= p["mal"] or r <= -1.5 * p["mal"]:
                        ut_i = j
                        break
                r = c[ut_i] / in_pris - 1 - 2 * kostnad(t)
                belopp = k["kassa"] * DAG_ANDEL
                k["kassa"] += belopp * r
                affar(rader, dag, kontonamn, t, "köp+sälj", belopp, in_pris, r)
                affarer += 1
                i = ut_i + 1
            else:
                i += 1


def daytrading(min5, dag, kontonamn, k, p, rader):
    """Öppningsintervall-utbrott: notera högsta/lägsta första `oppning_min` minuterna. Köp när en
    5-minutersstapel stänger över högsta. Stopp vid lägsta, annars sälj vid sista stapeln."""
    affarer = 0
    for t in SE + US:
        if t not in min5 or affarer >= MAX_AFFARER_DAG:
            continue
        d = dagens_staplar(min5[t], t, dag)
        n_opp = p["oppning_min"] // 5
        if len(d) < n_opp + 6:
            continue
        hog, lag = d["High"].iloc[:n_opp].max(), d["Low"].iloc[:n_opp].min()
        resten = d.iloc[n_opp:]
        over = resten.index[resten["Close"] > hog]
        if not len(over):
            continue
        i0 = resten.index.get_loc(over[0])
        in_pris = float(resten["Close"].iloc[i0])
        ut_pris = float(resten["Close"].iloc[-1])
        efter = resten.iloc[i0 + 1:]
        stopp = efter.index[efter["Low"] <= lag]
        if len(stopp):
            ut_pris = float(lag)
        r = ut_pris / in_pris - 1 - 2 * kostnad(t)
        belopp = k["kassa"] * DAG_ANDEL
        k["kassa"] += belopp * r
        affar(rader, dag, kontonamn, t, "köp+sälj", belopp, in_pris, r)
        affarer += 1


def rsi2(c):
    d = c.diff()
    upp = d.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    ned = (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    return 100 - 100 / (1 + upp / ned.replace(0, np.nan))


def swing(dagl, dag, kontonamn, k, p, rader):
    """Köp: stängning över 50-dagarssnittet (uppåttrend) och RSI(2) under `rsi_under` (kort dipp).
    Sälj: stängning över 5-dagarssnittet, efter `max_dagar` dagar, eller −`stopp`."""
    D = pd.Timestamp(dag)
    sista = {}
    for t, d in dagl.items():
        c = d["Close"][d.index.tz_localize(None) <= D] if d.index.tz is not None else d["Close"][d.index <= D]
        if len(c) >= 60 and c.index[-1].date() == D.date():
            sista[t] = c
    # sälj först
    for t, pos in list(k["poster"].items()):
        if t not in sista:
            continue
        c = sista[t]
        r = c.iloc[-1] / pos["pris"] - 1
        dagar = int(np.busday_count(pos["dag"], dag))
        if c.iloc[-1] > c.iloc[-5:].mean() or dagar >= p["max_dagar"] or r <= -p["stopp"]:
            r_netto = (1 + r) * (1 - kostnad(t)) - 1
            k["kassa"] += pos["belopp"] * (1 + r_netto)
            affar(rader, dag, kontonamn, t, "sälj", pos["belopp"], c.iloc[-1], r_netto - kostnad(t))
            del k["poster"][t]
    # köp
    varde = konto_varde(k, sista)
    for t, c in sorted(sista.items(), key=lambda x: rsi2(x[1]).iloc[-1]):
        if len(k["poster"]) >= 10 or t in k["poster"]:
            continue
        if c.iloc[-1] > c.iloc[-50:].mean() and rsi2(c).iloc[-1] < p["rsi_under"]:
            belopp = min(varde * SWING_ANDEL, k["kassa"])
            if belopp < 1000:
                break
            k["kassa"] -= belopp
            k["poster"][t] = {"belopp": belopp * (1 - kostnad(t)), "pris": float(c.iloc[-1]), "dag": dag}
            affar(rader, dag, kontonamn, t, "köp", belopp, c.iloc[-1])


def kopiera(dagl, dag, kontonamn, k, p, rader):
    """Köp och behåll det man kopierar. Köps första dagen, sedan ligger pengarna kvar."""
    t = p["ticker"]
    if t not in dagl or k["poster"]:
        return
    c = dagl[t]["Close"]
    c = c[[i.date() <= pd.Timestamp(dag).date() for i in c.index]]
    if not len(c):
        return
    belopp = k["kassa"]
    k["kassa"] = 0.0
    k["poster"][t] = {"belopp": belopp * (1 - kostnad(t)), "pris": float(c.iloc[-1]), "dag": dag}
    affar(rader, dag, kontonamn, t, "köp", belopp, c.iloc[-1])


def konto_varde(k, kurser):
    v = k["kassa"]
    for t, pos in k["poster"].items():
        c = kurser.get(t)
        pris = float(c.iloc[-1]) if c is not None and len(c) else pos["pris"]
        v += pos["belopp"] * pris / pos["pris"]
    return v


# ---------------- huvudprogram ----------------
def kor(dag: str):
    konton = las_konton()
    if konton.get("senast") and konton["senast"] >= dag:
        print(f"Tradingstilarna är redan körda för {dag}.")
        return
    alla = SE + US
    print(f"Tradingstilar {dag}: hämtar minut-, 5-minuters- och dagsdata...")
    min1 = hamta(SE, period="7d", interval="1m")
    min5 = hamta(alla, period="30d", interval="5m")
    kopior = [v["ticker"] for v in STILAR["kopiera"]["varianter"].values()]
    dagl = hamta(alla + kopior, period="1y", interval="1d")
    if not dagl:
        print("Ingen data – hoppar över.")
        return
    rader, rad = [], {"datum": dag}
    D = pd.Timestamp(dag).date()
    dags_kurser = {t: d["Close"][[i.date() <= D for i in d.index]] for t, d in dagl.items()}
    for s, info in STILAR.items():
        for v, p in info["varianter"].items():
            namn = f"{s}_{v}"
            k = konton["konton"][namn]
            if s == "scalping":
                scalping(min1, dag, namn, k, p, rader)
            elif s == "daytrading":
                daytrading(min5, dag, namn, k, p, rader)
            elif s == "swing":
                swing(dagl, dag, namn, k, p, rader)
            elif s == "kopiera":
                kopiera(dagl, dag, namn, k, p, rader)
            rad[namn] = round(konto_varde(k, dags_kurser), 2)
    konton["senast"] = dag
    konton["start"] = konton["start"] or dag
    json.dump(konton, open(F_KONTON, "w"), ensure_ascii=False, indent=1)
    if rader:
        pd.DataFrame(rader).to_csv(F_AFF, mode="a", header=not os.path.exists(F_AFF), index=False)
    h = pd.read_csv(F_HIST) if os.path.exists(F_HIST) else pd.DataFrame()
    if len(h):
        h = h[h["datum"] != dag]
    h = pd.concat([h, pd.DataFrame([rad])], ignore_index=True).sort_values("datum")
    h.to_csv(F_HIST, index=False)
    for namn, val in rad.items():
        if namn != "datum":
            print(f"   {namn}: {val:,.0f} kr")
    print(f"   {len(rader)} affärer")


# ---------------- rapport (används av tradingbot.py) ----------------
def sammanfatta(ai_hist: pd.DataFrame | None = None) -> dict:
    """Vad har boten lärt sig om stilarna? Per stil: bästa variant, värde, träffsäkerhet och
    hur stor del av bruttovinsten avgifterna åt upp."""
    if not os.path.exists(F_HIST):
        return {}
    h = pd.read_csv(F_HIST)
    aff = pd.read_csv(F_AFF) if os.path.exists(F_AFF) else pd.DataFrame()
    ut = {"dagar": len(h), "start": h["datum"].iloc[0], "stilar": []}
    for s, info in STILAR.items():
        varianter = []
        for v, p in info["varianter"].items():
            namn = f"{s}_{v}"
            if namn not in h:
                continue
            varde = float(h[namn].iloc[-1])
            a = aff[aff["konto"] == namn] if len(aff) else aff
            stangda = a[a["resultat_pct"].notna()] if len(a) else a
            varianter.append({
                "variant": v, "installning": p, "varde": varde, "avkastning": varde / START_CASH - 1,
                "affarer": int(len(stangda)),
                "traffar": float((stangda["resultat_pct"] > 0).mean()) if len(stangda) else None,
                "snitt_pct": float(stangda["resultat_pct"].mean()) if len(stangda) else None})
        if not varianter:
            continue
        bast = max(varianter, key=lambda x: x["varde"])
        ut["stilar"].append({"id": s, "namn": info["namn"], "farg": info["farg"], "kort": info["kort"],
                             "bast": bast, "varianter": varianter})
    if ai_hist is not None and "ai" in ai_hist:
        a = ai_hist[ai_hist["datum"] >= ut["start"]]["ai"].dropna()
        if len(a) >= 2:
            ut["algo"] = float(a.iloc[-1] / a.iloc[0] - 1)
    return ut


def sektion(ai_hist=None, esc=lambda s: s) -> str:
    sm = sammanfatta(ai_hist)
    if not sm:
        return ""
    rader = ""
    for st in sorted(sm["stilar"], key=lambda s: -s["bast"]["avkastning"]):
        b = st["bast"]
        extra = ""
        if b["affarer"]:
            extra = (f" {b['affarer']} affärer, {b['traffar'] * 100:.0f} % vinnande, "
                     f"snitt {b['snitt_pct']:+.2f} % per affär efter avgifter.")
        varianter = " · ".join(f"{v['variant']}: {v['avkastning'] * 100:+.2f} %" for v in st["varianter"])
        rader += (f"<li class='lane' style='--c:{st['farg']}'><div class='lane-head'><span class='pname'>"
                  f"{esc(st['namn'])}</span><span class='pval'>{b['avkastning'] * 100:+.2f} %</span></div>"
                  f"<div class='lane-foot'><span class='desc'>{esc(st['kort'])} Bästa variant {b['variant']}."
                  f"{esc(extra)} Varianterna: {esc(varianter)}</span></div></li>")
    if "algo" in sm:
        rader += (f"<li class='lane' style='--c:#3b5bdb'><div class='lane-head'><span class='pname'>Algotrading"
                  f"</span><span class='pval'>{sm['algo'] * 100:+.2f} %</span></div><div class='lane-foot'>"
                  f"<span class='desc'>AI-portföljen ovan, samma period.</span></div></li>")
    return ("<section aria-labelledby='stil-h'><h2 id='stil-h'>Tradingstilar</h2>"
            f"<p class='lede'>Boten övar på fem sätt att handla med låtsaspengar, tre varianter var, sedan "
            f"{esc(sm['start'])} ({sm['dagar']} börsdagar). Alla avgifter är med – det är ofta de som avgör "
            "om korta affärer lönar sig.</p>"
            f"<ol class='lanes'>{rader}</ol></section>")


if __name__ == "__main__":
    kor(sys.argv[1] if len(sys.argv) > 1 else date.today().isoformat())
