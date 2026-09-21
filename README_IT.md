# polymarketv2

[English](README.md) | **Italiano**

Bot di paper trading e backtester per i mercati binari **Up/Down** crypto di Polymarket (`btc-updown-5m-…`, `btc-updown-4h-…`).
Si collega ai feed WebSocket reali di Chainlink e del CLOB ma **non invia mai un ordine vero**: l'esecuzione è un exchange
simulato, e ogni tick, trade stampato, segnale e fill viene salvato.

Fa trading con una sola regola: **nell'ultimo minuto prende il book quando la probabilità calcolata sul TWAP si discosta
di più di 25 punti, e tiene fino alla scadenza.** Tutto il resto è stato provato e perdeva (vedi sotto).

## Il contratto

Dal **7 agosto 2026 alle 00:00 UTC** questi mercati si risolvono sul TWAP a 60 secondi di Chainlink, non su un prezzo puntuale:

- strike (`priceToBeat`) = TWAP dell'oracolo nel minuto **prima** dell'inizio del ciclo;
- settlement = TWAP dell'oracolo nell'**ultimo** minuto del ciclo; vince Up se settlement ≥ strike.

Verificato sui tick registrati contro gli esiti ufficiali: TWAP dell'ultimo minuto 148/149, TWAP dell'intero ciclo 132/149.
Prima di quella data strike e settlement erano il primo prezzo dell'oracolo dopo il confine (57/61 sui dati di maggio).
`src/core/twap.py` applica la convenzione giusta in base alla data; dopo ogni settlement il bot chiede l'esito a Gamma e,
se non coincide con la sua ricostruzione, scrive una riga `SETTLE_ADJUST`.

## Stato (21-09-2026)

Dati 5m di settembre, tutti con le regole TWAP: 259 mila trade, 416 cicli, 38 ore.

| Cosa | Risultato |
|---|---|
| Market making (quote in attesa, rimosso) | Il lato passivo perde ~6 c/contratto a scadenza nella fascia 0.10–0.90; ultima notte live −396 USD sugli esiti ufficiali |
| Seguire chi aggredisce, 250 ms dopo, tenendo o uscendo a 60 s | −2 / −3 c/contratto dopo le fee; negativo in entrambe le metà del campione |
| **Regola ultimo minuto, edge 0.25** (`scratch/lastmin_bt.py`) | 178 trade / 66 cicli, +2.593 USD a 100 contratti; entrambe le metà positive; t ≈ 2,7 per ciclo sui fill confermati da trade reali |

L'ultima riga è **in-sample**: ho provato 5 soglie e tenuto la migliore, su 64 cicli. Nel complesso il modello è calibrato
peggio del book (Brier 0.124 contro 0.097) e vince solo dove i due sono in forte disaccordo, di solito quando lo spot
attraversa lo strike tardi mentre gran parte della media è già fissata. I parametri sono congelati e la regola gira in paper
per essere giudicata su dati che non ha mai visto. Fino ad allora è un'ipotesi.

Storia: la strategia originale era il pricer Hawkes–Merton con un router maker/taker alla Avellaneda–Stoikov. I segnali
taker non erano eseguibili con 150–300 ms di latenza (il book si muove ~2 s prima dell'oracolo, Binance ~4 s prima), e i
fill maker subivano adverse selection. Quel codice è stato eliminato il 21-09-2026; è nella storia git.

## Avvio rapido

Python 3.13+ e [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Wxlddd/polymarketv2 && cd polymarketv2
cp .env.example .env
uv sync
uv run python main.py --strategy merton        # dashboard web su http://localhost:8080
uv run python main.py --strategy merton --term # dashboard nel terminale (Rich)
```

Il trading parte dal **prossimo** confine di ciclo. Ogni valore di `.env` ha un default in `config/settings.py`; le chiavi
che non esistono più vengono ignorate.

## Farlo girare da solo

- **Windows**: basta avviarlo. Il processo impedisce la sospensione (schermo spento va bene, chiudere il coperchio no).
- **VPS Linux** (1 vCPU / 1 GB):

```ini
# /etc/systemd/system/polymarketv2.service
[Service]
WorkingDirectory=/opt/polymarketv2
ExecStart=/usr/local/bin/uv run python main.py --strategy merton
Restart=always
Environment=PYTHONUNBUFFERED=1
[Install]
WantedBy=multi-user.target
```

Con `WEB_SERVER_HOST=0.0.0.0` la dashboard è raggiungibile da remoto (senza autenticazione: tienila dietro SSH). Output per sessione:

```
logs/AAAA-MM-GG/merton/live_<unix_ts>/
├── ticks*.parquet   # ogni aggiornamento del CLOB (snapshot/delta) con oracolo, spot esterno, top of book ricostruito
├── prints*.parquet  # ogni trade stampato sul YES: prezzo, size, lato dell'aggressore, timestamp dell'exchange
├── signals.csv      # ogni segnale dell'ultimo minuto: p del modello, p del mercato, size, esito (fill o motivo del rifiuto)
└── trades.csv       # ogni fill paper, settlement e SETTLE_ADJUST con P&L e capitale
```

`logs/` è ignorata da git.

## Backtest

```bash
uv run python scratch/lastmin_bt.py                          # veloce: la regola su tutte le sessioni in logs5m/, esiti ufficiali
uv run python run_backtest.py --file logs5m/2026-09-21/merton/live_1789948781   # replay completo di una cartella di sessione
```

`scratch/lastmin_bt.py` valuta una volta al secondo, prende il prezzo 250 ms dopo se è ancora al limite, e chiude sull'esito
ufficiale di Gamma (in cache in `scratch/outcomes_5m.json`). `run_backtest.py` rigioca una sessione con lo stesso router,
client paper (book walk, fee, rifiuti casuali) e shadow book del live, e chiude sul TWAP ricostruito.

## Come fa trading

```
Oracolo Chainlink WS ─┐
CLOB L2 WS (YES) ─────┴─► ShadowOrderBook
                               │
   twap.last_minute_probability(tick oracolo, strike, t, scadenza)    None fuori dall'ultimo minuto
                               │
   LastMinuteRouter: 5 s ≤ τ ≤ 58 s e p − ask > 0.25  → IOC BUY_YES all'ask
                                       bid − p > 0.25  → IOC BUY_NO contro il bid
                     ≤ 100 contratti, ≤ 3 ingressi per ciclo, ≥ 1 s di distanza, tenuti fino al settlement
```

La probabilità: se una frazione `w` della media dell'ultimo minuto è già realizzata ad `A`, per vincere Up il resto del
percorso deve avere media sopra `K_eff = (K − w·A)/(1 − w)`; il resto è modellato come N(S, σ²·τ/3) attorno all'ultimo
prezzo dell'oracolo `S`, con σ la deviazione standard delle variazioni a 1 s dell'oracolo nei cinque minuti prima
dell'ultimo minuto.

La probabilità Hawkes–Merton viene ancora calcolata a ogni tick per la dashboard; non fa trading.

## Parametri

| Parametro | Default | Effetto |
|---|---|---|
| `CYCLE_DURATION_SEC` / `MARKET_SLUG_TYPE` | `300` / `5m` | Serie. `14400` / `4h` per il mercato a 4 ore. Cambiali entrambi. |
| `INITIAL_CAPITAL` | `10000` | Capitale paper. |
| `LASTMIN_EDGE` | `0.25` | Distanza minima tra probabilità e miglior prezzo. |
| `LASTMIN_TAU_MIN_SEC` / `LASTMIN_TAU_MAX_SEC` | `5` / `58` | Finestra di ingresso. Il feed passa al mercato successivo 5 s prima della scadenza. |
| `LASTMIN_MAX_QTY` / `LASTMIN_MAX_ENTRIES` | `100` / `3` | Size per ingresso, ingressi per ciclo. |
| `TAKER_FEE_MULTIPLIER` | `0.072` | Fee per contratto = `0.072·p(1−p)`. |

I valori dell'ultimo minuto sono stati fissati prima del test fuori campione. Cambiarli sugli stessi dati reintroduce il bias.

## Script di verifica

Nessun test runner; ogni script è indipendente.

```bash
PYTHONPATH=. uv run python tests/verify_last_minute.py   # router → client paper → settlement
PYTHONPATH=. uv run python tests/verify_settlement.py    # strike/settlement TWAP, riconciliazione con il venue
uv run python src/core/twap.py                           # convenzione del contratto e modello dell'ultimo minuto
```

Anche `verify_phase1/2/3.py`, `verify_data_collection.py`, `verify_binance_feed.py`, `verify_factory.py`, `verify_web_server.py`.

## Struttura

```
main.py                  LiveOrchestrator (feed, pricing, routing, settlement + riconciliazione, UI)
run_backtest.py          CLI di replay
config/settings.py       dataclass di configurazione immutabili
src/core/twap.py         convenzione del contratto, probabilità dell'ultimo minuto
src/execution/           engine.py (LastMinuteRouter), clients.py (exchange paper), shadow_book.py
src/strategies/          pricer Hawkes–Merton (solo dashboard)
src/ingestion/           live_feeds.py, binance_feed.py, market_manager.py (slug, rollover, API Gamma)
src/backtest/runner.py   BacktestRunner
src/logging/recorder.py  recorder parquet + csv
src/ui/                  web_server.py + dashboard.html, dashboard.py (Rich)
scratch/                 lastmin_bt.py, analyze_trades.py, backfill_binance.py
tests/                   verify_*.py
```

## Limiti noti

- L'unico risultato positivo è in-sample su 64 cicli. Servono qualche centinaio di cicli nuovi prima che significhi qualcosa.
- La capacità è piccola: 100 contratti al miglior prezzo, e spesso lì ce n'è meno.
- Le regole del mercato a 4 ore non sono state verificate contro gli esiti ufficiali; la regola è stata testata solo sul 5m.
- Il modello dei fill è ipotizzato, non misurato: rifiuti logistici, 150–300 ms di latenza. Gli utenti di Polymarket segnalano ritardi sugli ordini in questi mercati; qui non è misurato.
- Un asset e una durata di ciclo per processo.
