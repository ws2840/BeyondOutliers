"""
Raw fundamentals from WRDS for every ticker in the S&P 500 universe since 2018-05-01, saved to data/fundamentals/:
- link.parquet: ticker -> CRSP permno (by trading symbol, BRK.B -> BRKB) -> Compustat gvkey (CCM, LC/LU links, incl. secondary share classes)
  and I/B/E/S ticker (wrdsapps.ibcrsphist, best score), each with its date range
- fundq.parquet: Compustat quarterly fundamentals (comp.fundq, INDL / STD / D / C), with rdq = report date
- ibes_actuals.parquet: I/B/E/S quarterly EPS actuals with announcement date and time
- ibes_detail.parquet: I/B/E/S individual analyst EPS estimates for FY1 (fpi 1) and the next quarter (fpi 6),
  with the date and time each estimate was announced
Values are as WRDS serves them today (Compustat fundq holds the latest, possibly restated, numbers).
"""

from pathlib import Path

import pandas as pd
import wrds

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT_DIR = DATA_DIR / "fundamentals"
WRDS_USERNAME = "ws2840"  # <- change to your user id
START = "2015-01-01"  # accounting history before the 2018-05-01 data start, for growth and surprise windows
FUNDQ_COLUMNS = ["gvkey", "datadate", "fyearq", "fqtr", "rdq", "atq", "ltq", "ceqq", "seqq", "saleq", "cogsq", "xsgaq",
                 "oiadpq", "oibdpq", "niq", "ibq", "epspxq", "oancfy", "actq", "lctq", "cheq", "dlttq", "dlcq", "cshoq",
                 "prccq", "rectq", "invtq", "ppentq", "xrdq", "txtq", "xintq", "capxy", "dvpsxq", "ajexq"]


def download_fundamentals():
    universe = pd.read_csv(DATA_DIR / "universe" / "sp500_universe_early_end.csv", parse_dates=["start_date", "end_date"])
    tickers = universe.loc[universe["end_date"].isna() | (universe["end_date"] > "2018-05-01"), "ticker"].unique()
    symbols = {t.replace(".", ""): t for t in tickers}
    db = wrds.Connection(wrds_username=WRDS_USERNAME)

    names = db.raw_sql("select permno, tradingsymbol, secinfostartdt, secinfoenddt from crsp_q_stock.stksecurityinfohist "
                       "where tradingsymbol in %(s)s and secinfoenddt >= %(start)s",
                       params={"s": tuple(symbols), "start": START}, date_cols=["secinfostartdt", "secinfoenddt"])
    names["ticker"] = names["tradingsymbol"].map(symbols)
    permnos = tuple(int(p) for p in names["permno"].unique())
    ccm = db.raw_sql("select gvkey, lpermno as permno, linkdt, linkenddt from crsp.ccmxpf_lnkhist "
                     "where lpermno in %(p)s and linktype in ('LC', 'LU') and linkprim in ('P', 'C', 'J')",
                     params={"p": permnos}, date_cols=["linkdt", "linkenddt"])
    ibes_link = db.raw_sql("select ticker as ibes_ticker, permno, sdate, edate, score from wrdsapps.ibcrsphist "
                           "where permno in %(p)s", params={"p": permnos}, date_cols=["sdate", "edate"])
    ibes_link = ibes_link.sort_values("score").drop_duplicates(["permno", "sdate"])

    gvkeys = tuple(ccm["gvkey"].unique())
    fundq = db.raw_sql(f"select {', '.join(FUNDQ_COLUMNS)} from comp.fundq where gvkey in %(g)s and datadate >= %(start)s "
                       "and indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'",
                       params={"g": gvkeys, "start": START}, date_cols=["datadate", "rdq"])
    ibes_tickers = tuple(ibes_link["ibes_ticker"].unique())
    actuals = db.raw_sql("select ticker as ibes_ticker, pends, anndats, anntims, value from ibes.actu_epsus "
                         "where ticker in %(t)s and pdicity = 'QTR' and measure = 'EPS' and pends >= %(start)s",
                         params={"t": ibes_tickers, "start": START}, date_cols=["pends", "anndats"])
    detail = db.raw_sql("select ticker as ibes_ticker, analys, fpi, fpedats, value, anndats, anntims from ibes.det_epsus "
                        "where ticker in %(t)s and fpi in ('1', '6') and measure = 'EPS' and anndats >= %(start)s",
                        params={"t": ibes_tickers, "start": START}, date_cols=["fpedats", "anndats"])
    db.close()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    link = names.merge(ccm, on="permno", how="left").merge(ibes_link, on="permno", how="left")
    link.to_parquet(OUT_DIR / "link.parquet")
    fundq.to_parquet(OUT_DIR / "fundq.parquet")
    actuals.to_parquet(OUT_DIR / "ibes_actuals.parquet")
    detail.to_parquet(OUT_DIR / "ibes_detail.parquet")
    return link, fundq, actuals, detail


if __name__ == "__main__":
    for name, table in zip(["link", "fundq", "ibes_actuals", "ibes_detail"], download_fundamentals()):
        print(name, table.shape)
