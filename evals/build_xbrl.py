"""Build a question set whose answers come from the SEC's structured (XBRL) filing data.

python -m evals.build_xbrl --corpus-id <demo collection id>

The answers are what each company filed, not what a model read. A fact is kept only when its printed
value can also be found beside a matching label in the PDF text, which gives the gold page.
Apple and Tesla are the development split; Microsoft and NVIDIA are held out.
"""

import argparse
import json
import re
import urllib.request
from datetime import date
from pathlib import Path

import pypdfium2 as pdfium

from src.calculation import compute
from src.config import Settings
from src.store import CorpusStore

ROOT = Path(__file__).resolve().parents[1]
FILINGS = {  # company: (CIK, accession number, fiscal year end, split)
    "Apple": ("0000320193", "0000320193-23-000106", "2023-09-30", "dev"),
    "Microsoft": ("0000789019", "0000950170-23-035122", "2023-06-30", "test"),
    "NVIDIA": ("0001045810", "0001045810-24-000029", "2024-01-28", "test"),
    "Tesla": ("0001318605", "0001628280-24-002390", "2023-12-31", "dev"),
}
FLOW, BALANCE = "flow", "balance"
# (us-gaap tags, first match wins; period kind; label expected near the value; two ways of asking)
CONCEPTS = [
    (("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"), FLOW, r"total (net sales|revenues?)|^\s*revenue",
     ("What was {c}'s total revenue in fiscal {y}?", "How much did {c} bring in from sales in fiscal {y}?")),
    (("CostOfRevenue", "CostOfGoodsAndServicesSold"), FLOW, r"cost of (revenues?|sales)",
     ("What was {c}'s cost of revenue in fiscal {y}?", "How much did it cost {c} to deliver its sales in fiscal {y}?")),
    (("GrossProfit",), FLOW, r"gross (margin|profit)",
     ("What was {c}'s gross profit in fiscal {y}?", "How large was {c}'s gross margin in dollars in fiscal {y}?")),
    (("ResearchAndDevelopmentExpense",), FLOW, r"research and development",
     ("How much did {c} spend on research and development in fiscal {y}?", "What was {c}'s R&D expense in fiscal {y}?")),
    (("SellingGeneralAndAdministrativeExpense",), FLOW, r"selling, general",
     ("What were {c}'s selling, general and administrative expenses in fiscal {y}?",
      "How much did {c} report as SG&A for fiscal {y}?")),
    (("OperatingExpenses",), FLOW, r"total operating expenses|operating expenses",
     ("What were {c}'s total operating expenses in fiscal {y}?", "How much were operating costs in total at {c} in fiscal {y}?")),
    (("OperatingIncomeLoss",), FLOW, r"operating income|income from operations",
     ("What was {c}'s operating income in fiscal {y}?", "How much profit did {c} make from operations in fiscal {y}?")),
    (("IncomeTaxExpenseBenefit",), FLOW, r"provision for income taxes|income tax",
     ("What was {c}'s provision for income taxes in fiscal {y}?", "How much income tax expense did {c} record in fiscal {y}?")),
    (("NetIncomeLoss",), FLOW, r"net income",
     ("What was {c}'s net income in fiscal {y}?", "How much did {c} earn after all expenses in fiscal {y}?")),
    (("EarningsPerShareBasic",), FLOW, r"basic",
     ("What were {c}'s basic earnings per share in fiscal {y}?", "How much was basic EPS at {c} for fiscal {y}?")),
    (("EarningsPerShareDiluted",), FLOW, r"diluted",
     ("What were {c}'s diluted earnings per share in fiscal {y}?", "How much was diluted EPS at {c} for fiscal {y}?")),
    (("ShareBasedCompensation",), FLOW, r"(share|stock)-based compensation",
     ("How much share-based compensation did {c} record in fiscal {y}?",
      "What was {c}'s stock-based compensation expense in fiscal {y}?")),
    (("NetCashProvidedByUsedInOperatingActivities",), FLOW, r"operating activities",
     ("How much cash did {c} generate from operating activities in fiscal {y}?",
      "What was {c}'s operating cash flow in fiscal {y}?")),
    (("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"), FLOW,
     r"property and equipment|property, plant|capital expenditures|productive assets",
     ("How much did {c} pay for property and equipment in fiscal {y}?",
      "What were {c}'s capital expenditures in fiscal {y}?")),
    (("PaymentsForRepurchaseOfCommonStock",), FLOW, r"repurchase",
     ("How much did {c} spend repurchasing its common stock in fiscal {y}?",
      "What did share buybacks cost {c} in fiscal {y}?")),
    (("Assets",), BALANCE, r"total assets",
     ("What were {c}'s total assets at the end of fiscal {y}?", "How much did {c} hold in assets at fiscal {y} year end?")),
    (("Liabilities",), BALANCE, r"total liabilities",
     ("What were {c}'s total liabilities at the end of fiscal {y}?", "How much did {c} owe in total at fiscal {y} year end?")),
    (("StockholdersEquity",), BALANCE, r"(stockholders|shareholders).{0,3} equity",
     ("What was {c}'s total stockholders' equity at the end of fiscal {y}?",
      "How much shareholder equity did {c} report at fiscal {y} year end?")),
    (("CashAndCashEquivalentsAtCarryingValue",), BALANCE, r"cash and cash equivalents",
     ("How much cash and cash equivalents did {c} hold at the end of fiscal {y}?",
      "What was {c}'s cash and cash equivalents balance at fiscal {y} year end?")),
    (("InventoryNet",), BALANCE, r"inventor",
     ("What was the value of {c}'s inventories at the end of fiscal {y}?", "How much inventory did {c} carry at fiscal {y} year end?")),
    (("AccountsReceivableNetCurrent",), BALANCE, r"accounts receivable",
     ("What were {c}'s accounts receivable at the end of fiscal {y}?", "How much was {c} owed by customers at fiscal {y} year end?")),
    (("PropertyPlantAndEquipmentNet",), BALANCE, r"property (and|, plant)",
     ("What was {c}'s net property and equipment at the end of fiscal {y}?",
      "What was the net book value of {c}'s property and equipment at fiscal {y} year end?")),
    (("Goodwill",), BALANCE, r"goodwill",
     ("How much goodwill did {c} carry at the end of fiscal {y}?", "What was {c}'s goodwill balance at fiscal {y} year end?")),
    (("AssetsCurrent",), BALANCE, r"total current assets",
     ("What were {c}'s total current assets at the end of fiscal {y}?", "How much were current assets at {c} at fiscal {y} year end?")),
    (("LiabilitiesCurrent",), BALANCE, r"total current liabilities",
     ("What were {c}'s total current liabilities at the end of fiscal {y}?",
      "How much were current liabilities at {c} at fiscal {y} year end?")),
]


def company_facts(company, cik, cache):
    path = cache / f"{company}.json"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        request = urllib.request.Request(url, headers={"User-Agent": "research-client admin@example.com"})
        with urllib.request.urlopen(request, timeout=120) as response:
            path.write_bytes(response.read())
    return json.loads(path.read_text())["facts"]["us-gaap"]


def filed_values(facts, tags, kind, accession):
    """{period end date: (value, unit)} for one concept, as reported in one filing."""
    for tag in tags:
        found = {}
        for unit, rows in facts.get(tag, {}).get("units", {}).items():
            for row in rows:
                if row["accn"] != accession:
                    continue
                end = date.fromisoformat(row["end"])
                if kind == FLOW and not 340 <= (end - date.fromisoformat(row["start"])).days <= 380:
                    continue
                found[end] = (row["val"], unit)
        if found:
            return found
    return {}


def printed(value, unit):
    """The ways a filing prints this figure in its statements."""
    if unit == "USD/shares":
        return [f"{abs(value):.2f}"]
    return [f"{round(abs(value) / 1_000_000):,}"]


def gold_pages(pages, value, unit, label):
    wanted = [re.compile(rf"(?<![\d,.]){re.escape(text)}(?![\d,]|\.\d)") for text in printed(value, unit)]
    label = re.compile(label, re.IGNORECASE | re.MULTILINE)
    return [number for number, text in enumerate(pages, 1) if label.search(text) and any(w.search(text) for w in wanted)]


# (operation, numerator concept, denominator concept or None for the year before, wording)
CALCULATIONS = [
    ("percent_change", "RevenueFromContractWithCustomerExcludingAssessedTax", None, "What was {c}'s revenue growth in percent in fiscal {y}?"),
    ("percent_change", "NetIncomeLoss", None, "By what percentage did {c}'s net income change from fiscal {p} to fiscal {y}?"),
    ("percent_change", "ResearchAndDevelopmentExpense", None, "How fast did {c}'s research and development spending grow in fiscal {y}, as a percentage?"),
    ("percent_change", "Assets", None, "What was the percentage change of {c}'s total assets from fiscal {p} to fiscal {y}?"),
    ("percent_of", "NetIncomeLoss", "RevenueFromContractWithCustomerExcludingAssessedTax",
     "What was {c}'s net income as a percentage of revenue in fiscal {y}?"),
    ("percent_of", "ResearchAndDevelopmentExpense", "RevenueFromContractWithCustomerExcludingAssessedTax",
     "What share of {c}'s revenue went to research and development in fiscal {y}, as a percentage of revenue?"),
    ("percent_of", "OperatingIncomeLoss", "RevenueFromContractWithCustomerExcludingAssessedTax",
     "What was {c}'s operating margin percentage in fiscal {y}?"),
    ("ratio", "AssetsCurrent", "LiabilitiesCurrent", "What was {c}'s current ratio at the end of fiscal {y}?"),
    ("difference", "Assets", "Liabilities", "What was the difference between {c}'s total assets and total liabilities at the end of fiscal {y}?"),
]


def calculations(items):
    """Questions that need two filed figures and arithmetic, derived from the lookups already checked."""
    known = {}
    for item in items:
        if not item.get("unanswerable"):
            year = item["year"]
            known[item["company"], item["concept"], year] = item
    derived = []
    for operation, top, bottom, wording in CALCULATIONS:
        for company, (*_rest, year_end, split) in FILINGS.items():
            year = int(year_end[:4])
            first = known.get((company, top, year))
            second = known.get((company, bottom or top, year if bottom else year - 1))
            if not first or not second:
                continue
            value, _unit, _formula = compute(operation, first["gold_answer"], second["gold_answer"])
            derived.append({
                "question": wording.format(c=company, y=year, p=year - 1), "schema": "auto", "company": company, "split": split,
                "concept": operation, "gold_answer": value, "tolerance": 0.005,
                "gold_pages": sorted(set(first["gold_pages"]) | set(second["gold_pages"])),
            })
    return derived


def build(corpus_id):
    settings = Settings.from_env(ROOT)
    store = CorpusStore(settings.data_dir)
    version = store.current_version(corpus_id)
    documents = {d["company"]: d for d in store.load_manifest(corpus_id, version)["documents"]}
    items, dropped = [], 0
    for company, (cik, accession, year_end, split) in FILINGS.items():
        facts = company_facts(company, cik, ROOT / "data" / "xbrl")
        document = documents[company]
        pdf = pdfium.PdfDocument(next((ROOT / "data" / "eval_docs").glob(f"{company}_*.pdf")))
        pages = [page.get_textpage().get_text_range() for page in pdf]
        current = date.fromisoformat(year_end)
        for index, (tags, kind, label, wordings) in enumerate(CONCEPTS):
            values = filed_values(facts, tags, kind, accession)
            # This year and the one before; 52/53-week calendars move the end date by a few days.
            prior = [end for end in values if 340 <= (current - end).days <= 390]
            for offset, end in enumerate([current, *sorted(prior)[-1:]]):
                if end not in values:
                    continue
                value, unit = values[end]
                found = gold_pages(pages, value, unit, label)
                if not found or (unit != "USD/shares" and abs(value) < 1_000_000):
                    dropped += 1
                    continue
                items.append({
                    "question": wordings[(index + offset) % 2].format(c=company, y=end.year),
                    "schema": "number", "company": company, "split": split, "concept": tags[0], "year": end.year,
                    "gold_answer": value, "tolerance": 0.001, "gold_pages": found,
                    "gold_evidence": [{"document_id": document["document_id"], "page": page} for page in found],
                })
        for index in (0, 3, 8, 15, 18):  # a year no filing here can know about
            items.append({
                "question": CONCEPTS[index][3][0].format(c=company, y=current.year + 7), "schema": "number",
                "company": company, "split": split, "concept": CONCEPTS[index][0][0], "gold_answer": "N/A", "unanswerable": True,
            })
    return items, dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--out", default=str(ROOT / "evals" / "xbrl.jsonl"))
    args = parser.parse_args()
    items, dropped = build(args.corpus_id)
    derived = calculations(items)
    Path(args.out).with_name("xbrl_calc.jsonl").write_text(
        "# Arithmetic over SEC XBRL company facts.\n" + "".join(json.dumps(item) + "\n" for item in derived), encoding="utf-8"
    )
    print("calculation questions:", len(derived))
    header = "# Generated by evals/build_xbrl.py from SEC XBRL company facts. Amounts are in units.\n"
    Path(args.out).write_text(header + "".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    for split in ("dev", "test"):
        chosen = [item for item in items if item["split"] == split]
        print(split, len(chosen), "questions,", sum(bool(i.get("unanswerable")) for i in chosen), "unanswerable")
    print("dropped (value not found beside its label in the PDF text):", dropped)


if __name__ == "__main__":
    main()
