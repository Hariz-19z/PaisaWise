"""
Generates a realistic Indian bank transaction dataset for training & testing
ML transaction categorizers, plus sample downloadable bank statements (CSV & PDF)
representing real Indian banks (HDFC, SBI, ICICI, Axis) with UPI, IMPS, NEFT, POS, and ATM rows.
"""

import os
import csv
import random
from datetime import datetime, timedelta
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SAMPLES_DIR = os.path.join(BASE_DIR, "sample_statements")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)

# Categories and realistic Indian student / young professional transaction templates
CATEGORY_PATTERNS = {
    "Food & Dining": {
        "merchants": [
            ("ZOMATO", "zomato@hdfcbank", (120, 650)),
            ("SWIGGY", "swiggy@icici", (110, 580)),
            ("DOMINOS PIZZA", "dominos@axisbank", (250, 850)),
            ("MCDONALDS INDIA", "mcdonalds@paytm", (140, 480)),
            ("CAMPUS CANTEEN", "canteen.campus@sbi", (35, 180)),
            ("AMUL PARLOUR", "amulparlour@okaxis", (25, 150)),
            ("CHAI POINT", "chaipoint@ybl", (40, 220)),
            ("HALDIRAMS", "haldirams@icici", (150, 600)),
            ("STARBUCKS COFFEE", "starbucks@hdfcbank", (280, 650)),
            ("KFC INDIA", "kfc@axis", (220, 750)),
            ("SUBWAY SANDWICH", "subway@paytm", (160, 420)),
            ("BURGER KING", "burgerking@yesbank", (150, 520)),
            ("TEA POST", "teapost@okicici", (30, 160)),
            ("NIGHT MESS IIT", "nightmess@sbi", (45, 190)),
            ("SHARMA DHABA", "sharmadhaba@paytm", (90, 320)),
            ("CAFE COFFEE DAY", "ccd@hdfcbank", (180, 490)),
            ("BEHROUZ BIRYANI", "behrouz@axis", (320, 800)),
            ("EATCLUB BOX8", "eatclub@icici", (170, 450)),
            ("BAKERY AND SWEETS", "localbakery@okhdfcbank", (60, 300)),
            ("MOMOS CORNER", "momoscorner@ybl", (50, 180)),
        ],
        "notes": ["Dinner", "Lunch order", "Late night snacks", "Tea and samosa", "Breakfast", "Hostel food", "Order", "Canteen bill", "Food delivery", "Treat"],
    },
    "Groceries & Essentials": {
        "merchants": [
            ("BLINKIT GROFERS", "blinkit@hdfcbank", (80, 750)),
            ("ZEPTO NOW", "zepto@icici", (90, 680)),
            ("SWIGGY INSTAMART", "instamart@axis", (100, 820)),
            ("BIGBASKET", "bigbasket@yesbank", (250, 1400)),
            ("DMART AVENUE", "dmart@icici", (400, 2200)),
            ("RELIANCE SMART", "reliancesmart@hdfcbank", (300, 1800)),
            ("RATNADEEP SUPERMARKET", "ratnadeep@sbi", (150, 950)),
            ("MOTHER DAIRY", "motherdairy@paytm", (45, 220)),
            ("PATANJALI STORE", "patanjali@oksbi", (120, 650)),
            ("GUPTA KIRANA STORE", "guptakirana@ybl", (60, 480)),
            ("MORE SUPERMARKET", "moresuper@icici", (200, 1100)),
            ("SPENCERS RETAIL", "spencers@axis", (250, 1300)),
            ("NATURE BASKET", "naturesbasket@hdfcbank", (350, 1500)),
            ("LOCAL VEGETABLE VENDOR", "sabziwala@paytm", (40, 250)),
            ("FRESH FRUITS STALL", "fruitstall@okaxis", (70, 350)),
        ],
        "notes": ["Milk and bread", "Groceries", "Maggi and snacks", "Toiletries", "Monthly essentials", "Fruits", "Vegetables", "Hostel room supplies", "Detergent soap"],
    },
    "Transport & Commute": {
        "merchants": [
            ("UBER INDIA", "uber@axisbank", (85, 550)),
            ("OLA CABS", "olacabs@icici", (75, 490)),
            ("RAPIDO BIKE", "rapido@ybl", (35, 190)),
            ("IRCTC RAILWAYS", "irctc@sbi", (240, 1850)),
            ("DELHI METRO DMRC", "dmrc@paytm", (30, 200)),
            ("NAMMA METRO BMRCL", "bmrcl@icici", (25, 180)),
            ("REDBUS INDIA", "redbus@hdfcbank", (450, 1600)),
            ("INDIAN OIL PETROL", "iocl@sbi", (150, 800)),
            ("HPCL FUEL STATION", "hpcl@icici", (150, 900)),
            ("BHARAT PETROLEUM", "bpcl@axis", (150, 850)),
            ("AUTO RICKSHAW DRIVER", "autorickshaw@paytm", (40, 220)),
            ("CHALO BUS PASS", "chalobus@yesbank", (20, 350)),
            ("YULU BIKES", "yulu@icici", (25, 140)),
            ("INDIGO AIRLINES", "indigo@hdfcbank", (2800, 6500)),
            ("FASTAG TOLL PLAZA", "nhaitoll@icici", (65, 250)),
        ],
        "notes": ["Cab to college", "Auto fare", "Metro recharge", "Train ticket home", "Petrol refill", "Bus ticket", "Commute", "Bike ride", "Station drop"],
    },
    "Education & Academics": {
        "merchants": [
            ("COURSERA INC", "coursera@hdfcbank", (499, 3499)),
            ("UDEMY ONLINE", "udemy@icici", (389, 799)),
            ("NPTEL SWAYAM IIT", "nptel@sbi", (1000, 1500)),
            ("CAMPUS XEROX SHOP", "campusxerox@paytm", (20, 280)),
            ("CROSSWORD BOOKSTORE", "crossword@axis", (250, 1200)),
            ("COLLEGE LIBRARY FINE", "library@sbi", (50, 300)),
            ("UNACADEMY SUBSCRIPTION", "unacademy@icici", (999, 4500)),
            ("PHYSICSWALLAH EDU", "pw@yesbank", (499, 2999)),
            ("LEETCODE PREMIUM", "leetcode@hdfcbank", (1200, 2800)),
            ("STATIONERY MART", "stationery@okaxis", (45, 450)),
            ("TECHFEST WORKSHOP FEE", "techfest@sbi", (250, 1200)),
            ("SEMESTER EXAM FEE", "examcell@sbi", (800, 2500)),
            ("AMAZON BOOKS INDIA", "amazonbooks@icici", (220, 950)),
            ("GEEKSFORGEEKS COURSE", "gfg@axisbank", (799, 2499)),
        ],
        "notes": ["Notes printout", "Lab manual binding", "Online course", "Exam registration", "Textbooks", "Pens and notebooks", "Certification exam", "Project components"],
    },
    "Shopping & Lifestyle": {
        "merchants": [
            ("AMAZON PAY INDIA", "amazon@apl", (199, 2800)),
            ("FLIPKART PAYMENTS", "flipkart@axisbank", (249, 3200)),
            ("MYNTRA DESIGNS", "myntra@icici", (399, 2400)),
            ("AJIO FASHION", "ajio@hdfcbank", (450, 2100)),
            ("NYKAA E RETAIL", "nykaa@yesbank", (280, 1600)),
            ("MEESHO MARKETPLACE", "meesho@icici", (150, 950)),
            ("DECATHLON SPORTS", "decathlon@hdfcbank", (399, 2500)),
            ("ZUDIO TRENT", "zudio@axis", (299, 1499)),
            ("CROMA ELECTRONICS", "croma@icici", (499, 4500)),
            ("LENSKART EYEWEAR", "lenskart@paytm", (699, 2500)),
            ("BOAT LIFESTYLE", "boat@hdfcbank", (799, 2200)),
            ("MINISO LIFESTYLE", "miniso@okicici", (199, 899)),
            ("RELIANCE DIGITAL", "reliancedigital@hdfcbank", (599, 3800)),
            ("UNIQORN SALON", "salon@paytm", (150, 650)),
        ],
        "notes": ["Earphones", "Tshirt and jeans", "Shoes", "Skincare", "Birthday gift", "Phone case", "Sports gear", "Haircut", "Backpack", "Online shopping"],
    },
    "Bills, Recharge & Utilities": {
        "merchants": [
            ("JIO PREPAID RECHARGE", "jiopay@icici", (239, 749)),
            ("AIRTEL PAYMENTS", "airtel@axisbank", (265, 839)),
            ("VI VODAFONE IDEA", "vi@hdfcbank", (199, 699)),
            ("BESCOM ELECTRICITY", "bescom@sbi", (350, 1650)),
            ("TATA POWER BILL", "tatapower@icici", (400, 1800)),
            ("ACT FIBERNET WIFI", "actfibernet@hdfcbank", (599, 1199)),
            ("JIOFIBER BROADBAND", "jiofiber@sbi", (470, 999)),
            ("INDANE GAS CYLINDER", "indanegas@sbi", (850, 1100)),
            ("LAUNDRY SERVICES", "campuslaundry@paytm", (120, 450)),
            ("GOOGLE ONE CLOUD", "googlecloud@axis", (130, 650)),
            ("APPLE ICLOUD STORAGE", "apple@hdfcbank", (75, 219)),
            ("MAHANAGAR GAS BILL", "mgl@icici", (250, 750)),
        ],
        "notes": ["Mobile recharge", "WiFi bill", "Electricity share", "Data pack", "Cloud storage", "Laundry wash", "Monthly utility", "Broadband bill"],
    },
    "Entertainment & Subscriptions": {
        "merchants": [
            ("NETFLIX COM", "netflix@hdfcbank", (149, 649)),
            ("SPOTIFY INDIA", "spotify@icici", (59, 199)),
            ("BOOKMYSHOW", "bookmyshow@axis", (220, 950)),
            ("PVR INOX CINEMAS", "pvrcinemas@hdfcbank", (250, 1100)),
            ("YOUTUBE PREMIUM", "youtube@icici", (79, 189)),
            ("AMAZON PRIME MEMBERSHIP", "prime@apl", (299, 1499)),
            ("DISNEY HOTSTAR", "hotstar@paytm", (149, 899)),
            ("STEAM GAMES VALVE", "steam@yesbank", (250, 1800)),
            ("PLAYSTATION NETWORK", "psn@hdfcbank", (499, 2499)),
            ("BOWLING ARCADE ZONE", "gamezone@okaxis", (300, 900)),
            ("WONDERLA AMUSEMENT", "wonderla@icici", (850, 1650)),
            ("SONY LIV SUBSCRIPTION", "sonyliv@axis", (299, 699)),
        ],
        "notes": ["Movie tickets", "Monthly subscription", "Music premium", "Weekend outing", "Gaming pass", "Popcorn and movie", "OTT renewal", "Concert pass"],
    },
    "Housing & Hostel": {
        "merchants": [
            ("STANZA LIVING PG", "stanzaliving@icici", (6500, 14000)),
            ("ZOLO STAYS HOSTEL", "zolostays@hdfcbank", (6000, 13500)),
            ("HOSTEL WARDEN OFFICE", "hostelfee@sbi", (4500, 12000)),
            ("HOUSE OWNER RENT", "sharma.landlord@okMp", (5000, 11000)),
            ("PG ACCOMMODATION RENT", "pgowner@ybl", (5500, 10500)),
            ("SOCIETY MAINTENANCE", "residentwelfare@sbi", (500, 1800)),
            ("WATER CAN SUPPLIER", "bislerican@paytm", (80, 320)),
            ("MAID DIDI SALARY", "cleaningmaid@paytm", (500, 1500)),
            ("COOK BHAIYA SHARE", "flatcook@ybl", (800, 2000)),
            ("URBAN COMPANY REPAIR", "urbancompany@hdfcbank", (299, 1200)),
        ],
        "notes": ["Monthly PG rent", "Hostel mess & room", "Flat rent share", "Maid salary share", "Drinking water cans", "Cook monthly share", "AC servicing", "Room maintenance"],
    },
    "Health & Fitness": {
        "merchants": [
            ("APOLLO PHARMACY", "apollopharmacy@icici", (85, 950)),
            ("PHARMEASY HEALTH", "pharmeasy@axis", (150, 1200)),
            ("TATA 1MG MEDS", "tata1mg@hdfcbank", (140, 1100)),
            ("MEDPLUS CHEMIST", "medplus@sbi", (65, 780)),
            ("CULT FIT GYM", "cultfit@icici", (999, 2499)),
            ("GOLD GYM MEMBERSHIP", "goldsgym@hdfcbank", (1200, 3000)),
            ("PRACTO CONSULTATION", "practo@axis", (299, 800)),
            ("DR LAL PATHLABS", "lalpathlabs@sbi", (400, 1800)),
            ("HEALTHKART PROTEIN", "healthkart@icici", (899, 2800)),
            ("CITY HOSPITAL CLINIC", "cityclinic@paytm", (300, 1500)),
        ],
        "notes": ["Medicines", "Gym membership", "Doctor consultation", "Cold and fever meds", "Vitamins", "First aid supplies", "Blood test", "Protein supplement"],
    },
    "Income & Pocket Money": {
        "merchants": [
            ("PAPA FAMILY TRANSFER", "rajesh.sharma@sbi", (5000, 18000)),
            ("MAA POCKET MONEY", "sunita.devi@hdfcbank", (3000, 12000)),
            ("INTERNSHIP STIPEND TECH", "hr.techcorp@icici", (8000, 25000)),
            ("AICTE SCHOLARSHIP DBT", "pfms.govt@sbi", (5000, 15000)),
            ("FREELANCE CLIENT PAY", "clientpay@axis", (2000, 10000)),
            ("TEACHING ASSISTANT PAY", "dean.acad@sbi", (4000, 8000)),
            ("CASHBACK REWARD CREDIT", "gpayrewards@okaxis", (15, 150)),
            ("FRIEND SPLITWISE SETTLE", "rahul.verma@ybl", (150, 1800)),
            ("SAVINGS INTEREST CREDIT", "int.pd@sbi", (80, 450)),
        ],
        "notes": ["Monthly pocket money", "Allowance from home", "Internship stipend", "Splitwise settlement", "Scholarship credit", "Freelance project", "Quarterly interest", "Expense share refund"],
    }
}

BANK_TEMPLATES = [
    "UPI/{ref}/{merchant}/{vpa}/{note}",
    "UPI-{merchant}-{vpa}-{BankCode}-{ref}-{note}",
    "UPI/P2M/{ref}/{merchant}/{note}/HDFC BANK",
    "UPI/P2A/{ref}/{merchant}/{vpa}",
    "POS {card} {merchant} MUMBAI IN {note}",
    "POS/{merchant}/CARD-{card}/{note}",
    "IMPS-IN/{ref}/{merchant}/{note}",
    "NEFT-CR-{ref}-{merchant}-{note}",
    "ACH D-{merchant}-{ref}",
    "BY TRANSFER-UPI/DR/{ref}/{merchant}/SBIN/{vpa}/{note}",
]


def format_bank_narration(merchant, vpa, note, is_credit=False):
    ref = str(random.randint(300000000000, 999999999999))
    card = f"XXXX{random.randint(1000, 9999)}"
    bank_code = random.choice(["HDFC000012", "SBIN000432", "ICIC000011", "UTIB000055", "YESB000001"])
    if is_credit:
        templates = [
            f"UPI/CR/{ref}/{merchant}/{vpa}/{note}",
            f"NEFT-CR-{ref}-{merchant}-{note}",
            f"IMPS-IN/{ref}/{merchant}/{note}",
            f"BY TRANSFER-UPI/CR/{ref}/{merchant}/{vpa}/{note}",
        ]
    else:
        templates = [
            f"UPI/{ref}/{merchant}/{vpa}/{note}",
            f"UPI-{merchant}-{vpa}-{bank_code}-{ref}-{note}",
            f"UPI/P2M/{ref}/{merchant}/{note}",
            f"POS {card} {merchant} IN {note}",
            f"BY TRANSFER-UPI/DR/{ref}/{merchant}/SBIN/{vpa}/{note}",
            f"IMPS-OUT/{ref}/{merchant}/{note}",
        ]
    narration = random.choice(templates)
    # Occasionally lowercase or vary punctuation to make ML robust
    r = random.random()
    if r < 0.15:
        narration = narration.lower()
    elif r < 0.25:
        narration = f"{merchant} - {note} (Ref {ref})"
    return narration, ref


def generate_training_dataset(num_rows=1800):
    rows = []
    start_date = datetime(2026, 1, 1)

    categories = list(CATEGORY_PATTERNS.keys())
    # Weighted probabilities so everyday categories appear often, while all classes have >100 examples
    weights = [0.20, 0.13, 0.14, 0.09, 0.11, 0.09, 0.08, 0.05, 0.05, 0.06]

    for i in range(num_rows):
        cat = random.choices(categories, weights=weights, k=1)[0]
        info = CATEGORY_PATTERNS[cat]
        merchant, vpa, (low, high) = random.choice(info["merchants"])
        note = random.choice(info["notes"])
        is_credit = (cat == "Income & Pocket Money")
        narration, ref = format_bank_narration(merchant, vpa, note, is_credit=is_credit)

        amount = round(random.uniform(low, high), 2)
        if amount > 100 and random.random() < 0.6:
            amount = float(int(round(amount / 5.0) * 5))

        tx_date = start_date + timedelta(days=random.randint(0, 320))
        txn_type = "CREDIT" if is_credit else "DEBIT"
        mode = "NEFT/IMPS" if "NEFT" in narration.upper() or "IMPS" in narration.upper() else ("POS" if "POS" in narration.upper() else "UPI")

        rows.append({
            "txn_id": f"TXN{10000 + i}",
            "date": tx_date.strftime("%Y-%m-%d"),
            "description": narration,
            "merchant": merchant,
            "amount": amount,
            "type": txn_type,
            "payment_mode": mode,
            "category": cat,
        })

    train_path = os.path.join(DATA_DIR, "indian_bank_training_data.csv")
    with open(train_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["txn_id", "date", "description", "merchant", "amount", "type", "payment_mode", "category"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} training rows at {train_path}")
    return train_path


def generate_student_statement_records(days=45, starting_balance=4200.0):
    """Generates a realistic chronological student bank statement over ~45 days."""
    base_date = datetime(2026, 10, 15)
    raw_events = []

    # Fixed monthly credits & big expenses
    raw_events.append((datetime(2026, 10, 15), "Income & Pocket Money", ("PAPA FAMILY TRANSFER", "rajesh.sharma@sbi"), "October pocket money", 15000.0, True))
    raw_events.append((datetime(2026, 10, 16), "Housing & Hostel", ("STANZA LIVING PG", "stanzaliving@icici"), "October PG Rent", 7500.0, False))
    raw_events.append((datetime(2026, 10, 28), "Income & Pocket Money", ("INTERNSHIP STIPEND TECH", "hr.techcorp@icici"), "Part time dev stipend", 8000.0, True))
    raw_events.append((datetime(2026, 11, 1), "Income & Pocket Money", ("PAPA FAMILY TRANSFER", "rajesh.sharma@sbi"), "November pocket money", 15000.0, True))
    raw_events.append((datetime(2026, 11, 2), "Housing & Hostel", ("STANZA LIVING PG", "stanzaliving@icici"), "November PG Rent", 7500.0, False))
    raw_events.append((datetime(2026, 11, 12), "Income & Pocket Money", ("FRIEND SPLITWISE SETTLE", "rahul.verma@ybl"), "Goa trip settle", 1250.0, True))

    # Daily student life transactions (make Food & Dining and Shopping noticeably high to trigger alerts)
    expense_cats = [
        ("Food & Dining", 0.34),
        ("Shopping & Lifestyle", 0.16),
        ("Transport & Commute", 0.14),
        ("Groceries & Essentials", 0.11),
        ("Entertainment & Subscriptions", 0.08),
        ("Education & Academics", 0.07),
        ("Bills, Recharge & Utilities", 0.06),
        ("Health & Fitness", 0.04),
    ]
    cats = [c[0] for c in expense_cats]
    c_weights = [c[1] for c in expense_cats]

    for d in range(days):
        curr_date = base_date + timedelta(days=d)
        num_tx = random.choices([1, 2, 3, 4], weights=[0.25, 0.40, 0.25, 0.10])[0]
        for _ in range(num_tx):
            cat = random.choices(cats, weights=c_weights)[0]
            info = CATEGORY_PATTERNS[cat]
            merchant, vpa, (low, high) = random.choice(info["merchants"])
            note = random.choice(info["notes"])
            # Keep daily amounts realistic for a student budget
            amt = round(random.uniform(low, min(high, 1100)), 2)
            if amt > 50:
                amt = float(int(round(amt / 5.0) * 5))
            raw_events.append((curr_date, cat, (merchant, vpa), note, amt, False))

    raw_events.sort(key=lambda x: x[0])

    records = []
    balance = starting_balance
    for idx, (dt, cat, (merchant, vpa), note, amt, is_credit) in enumerate(raw_events):
        narration, ref = format_bank_narration(merchant, vpa, note, is_credit=is_credit)
        if is_credit:
            balance = round(balance + amt, 2)
            debit_str = ""
            credit_str = f"{amt:.2f}"
        else:
            balance = round(balance - amt, 2)
            debit_str = f"{amt:.2f}"
            credit_str = ""

        records.append({
            "Date": dt.strftime("%d/%m/%Y"),
            "Value Date": dt.strftime("%d/%m/%Y"),
            "Narration": narration,
            "Chq./Ref.No.": ref,
            "Withdrawal Amt.": debit_str,
            "Deposit Amt.": credit_str,
            "Closing Balance": f"{balance:.2f}",
            "True_Category": cat,
        })

    return records


def save_sample_csvs(records):
    # 1. HDFC / Standard Indian Bank Statement Format (Withdrawal Amt. / Deposit Amt.)
    hdfc_path = os.path.join(SAMPLES_DIR, "HDFC_Student_Bank_Statement_Oct_Nov_2026.csv")
    with open(hdfc_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["Date", "Narration", "Chq./Ref.No.", "Value Date", "Withdrawal Amt.", "Deposit Amt.", "Closing Balance"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in fieldnames})

    # 2. SBI / Unified Amount + Type Format
    sbi_path = os.path.join(SAMPLES_DIR, "SBI_UPI_Passbook_Statement_2026.csv")
    with open(sbi_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["Txn Date", "Description", "Ref No", "Debit", "Credit", "Balance"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records[:75]:
            writer.writerow({
                "Txn Date": r["Date"],
                "Description": r["Narration"],
                "Ref No": r["Chq./Ref.No."],
                "Debit": r["Withdrawal Amt."],
                "Credit": r["Deposit Amt."],
                "Balance": r["Closing Balance"],
            })

    print(f"Saved sample CSV statements:\n  - {hdfc_path}\n  - {sbi_path}")
    return hdfc_path, sbi_path


def save_sample_pdf(records):
    """Generates a real multi-page vector text PDF bank statement that PDF parsers can read."""
    pdf_path = os.path.join(SAMPLES_DIR, "ICICI_Student_Account_Statement_2026.pdf")
    subset = records[-60:]  # 60 recent transactions across 2 pages
    rows_per_page = 30

    with PdfPages(pdf_path) as pdf:
        for page_idx in range(0, len(subset), rows_per_page):
            page_rows = subset[page_idx:page_idx + rows_per_page]
            fig = plt.figure(figsize=(8.27, 11.69))  # A4 size
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")

            y = 0.95
            ax.text(0.05, y, "ICICI BANK LTD - STUDENT SAVINGS ACCOUNT STATEMENT", fontsize=12, fontweight="bold", family="monospace")
            y -= 0.025
            ax.text(0.05, y, "Account Holder: AARAV SHARMA (B.Tech CSE, 3rd Year)   A/C No: 001201548921", fontsize=8.5, family="monospace")
            y -= 0.02
            ax.text(0.05, y, "Branch: Campus Tech Park Branch | IFSC: ICIC0000124 | Currency: INR", fontsize=8, family="monospace")
            y -= 0.03

            header = f"{'DATE':<11} {'DESCRIPTION / NARRATION':<48} {'DEBIT(DR)':>11} {'CREDIT(CR)':>11} {'BALANCE':>12}"
            ax.text(0.04, y, header, fontsize=7.8, fontweight="bold", family="monospace")
            y -= 0.012
            ax.text(0.04, y, "-" * 98, fontsize=7.5, family="monospace")
            y -= 0.02

            for r in page_rows:
                dt = r["Date"]
                narr = r["Narration"][:46]
                dr = r["Withdrawal Amt."] if r["Withdrawal Amt."] else "0.00"
                cr = r["Deposit Amt."] if r["Deposit Amt."] else "0.00"
                bal = r["Closing Balance"]
                line = f"{dt:<11} {narr:<48} {dr:>11} {cr:>11} {bal:>12}"
                ax.text(0.04, y, line, fontsize=7.2, family="monospace")
                y -= 0.024

            ax.text(0.04, 0.04, f"Page {(page_idx // rows_per_page) + 1} | Generated for PaisaWise Student Finance Manager", fontsize=7.5, family="monospace")
            pdf.savefig(fig)
            plt.close(fig)

    print(f"Saved sample PDF statement: {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    generate_training_dataset(1800)
    recs = generate_student_statement_records(days=45, starting_balance=4200.0)
    save_sample_csvs(recs)
    save_sample_pdf(recs)
