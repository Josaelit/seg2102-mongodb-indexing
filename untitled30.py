
"""
Original file is accessible at: https://colab.research.google.com/drive/1g5yYfhw6v9uNdLWHXpy57AQfi7Fv5sAK
"""
#HOW TO RUN:
#Put the code in a cell and run it


import os, sys, shutil, subprocess

def run_shell(cmd):

    print("$", cmd)
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-1500:], result.stderr[-1500:])
    return result.returncode == 0

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pymongo"], check=True)

MONGOD_BIN = os.environ.get("MONGOD_BIN") or shutil.which("mongod")

if MONGOD_BIN is None:
    codename = "jammy"
    with open("/etc/os-release") as f:
        for line in f:
            if line.startswith("VERSION_CODENAME="):
                codename = line.strip().split("=")[1]
    print("Ubuntu release:", codename)
    run_shell("apt-get install -y -qq gnupg curl > /dev/null")
    run_shell("curl -fsSL https://www.mongodb.org/static/pgp/server-8.0.asc"
              " | gpg -o /usr/share/keyrings/mongodb-server-8.0.gpg --dearmor --yes")
    run_shell('echo "deb [ arch=amd64,arm64 signed-by=/usr/share/keyrings/mongodb-server-8.0.gpg ] '
              f'https://repo.mongodb.org/apt/ubuntu {codename}/mongodb-org/8.0 multiverse" '
              "> /etc/apt/sources.list.d/mongodb-org-8.0.list")
    run_shell("apt-get update -qq > /dev/null 2>&1")
    run_shell("apt-get install -y -qq mongodb-org-server > /dev/null")
    MONGOD_BIN = shutil.which("mongod")

if MONGOD_BIN is None:
    print("apt install did not work - using the conda-forge fallback")
    run_shell("curl -fsSL -o /tmp/micromamba "
              "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64"
              " && chmod +x /tmp/micromamba")
    run_shell("/tmp/micromamba create -y -q -p /content/mongo_env -c conda-forge mongodb")
    if os.path.exists("/content/mongo_env/bin/mongod"):
        MONGOD_BIN = "/content/mongo_env/bin/mongod"

assert MONGOD_BIN, "MongoDB could not be installed - check the messages above."
print("mongod binary:", MONGOD_BIN)
print(subprocess.run([MONGOD_BIN, "--version"], capture_output=True, text=True).stdout.splitlines()[0])


#START MONGODB AND RECORD THE ENVIRONMENT
# The server runs on `localhost:27017` with a fixed 2 GB WiredTiger cache, so every size and configuration runs with the same memory budget.


import json, platform, time
import numpy as np
import pandas as pd
import pymongo
from pymongo import MongoClient

BASE_DIR = os.environ.get("BENCH_BASE_DIR", "/content" if IN_COLAB else os.path.abspath("bench_workdir"))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
DATA_DIR = os.path.join(RESULTS_DIR, "data")
for folder in (RESULTS_DIR, FIGURES_DIR, DATA_DIR):
    os.makedirs(folder, exist_ok=True)

MONGO_PORT = 27017
WT_CACHE_GB = 2
DB_NAME = "benchdb"
COLL_NAME = "orders"

def mongod_is_running(port):
    try:
        MongoClient("127.0.0.1", port, serverSelectionTimeoutMS=1000).admin.command("ping")
        return True
    except Exception:
        return False

def start_mongod(port, db_path, cache_gb, extra_args=()):
    os.makedirs(db_path, exist_ok=True)
    cmd = [MONGOD_BIN, "--dbpath", db_path, "--port", str(port), "--bind_ip", "127.0.0.1",
           "--logpath", os.path.join(db_path, "mongod.log"), "--fork",
           "--wiredTigerCacheSizeGB", str(cache_gb), *extra_args]
    subprocess.run(cmd, check=True, capture_output=True)
    for _ in range(30):
        if mongod_is_running(port):
            return
        time.sleep(1)
    raise RuntimeError(f"mongod on port {port} did not start")

if not mongod_is_running(MONGO_PORT):
    start_mongod(MONGO_PORT, os.path.join(BASE_DIR, "mongo_data"), WT_CACHE_GB)

client = MongoClient("127.0.0.1", MONGO_PORT)
db = client[DB_NAME]
coll = db[COLL_NAME]

def read_cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()

def read_total_ram_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024**2, 1)
    except OSError:
        pass
    return None

server_info = client.server_info()
environment = {
    "platform": "Google Colab" if IN_COLAB else "local",
    "os": platform.platform(),
    "cpu_model": read_cpu_model(),
    "logical_cpus": os.cpu_count(),
    "ram_gb": read_total_ram_gb(),
    "mongodb_version": server_info["version"],
    "storage_engine": db.command("serverStatus")["storageEngine"]["name"],
    "wiredtiger_cache_gb": WT_CACHE_GB,
    "python_version": platform.python_version(),
    "pymongo_version": pymongo.version,
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "run_started": time.strftime("%Y-%m-%d %H:%M:%S"),
    "mongod_startup_options": client.admin.command("getCmdLineOpts")["parsed"],
}
with open(os.path.join(RESULTS_DIR, "environment.json"), "w") as f:
    json.dump(environment, f, indent=2)
print(pd.Series({k: v for k, v in environment.items() if k != "mongod_startup_options"}, name="value")
      .to_frame().to_string())



# EXPERIMENT PARAMETERS


QUICK_MODE = False
if os.environ.get("BENCH_QUICK") == "1":
    QUICK_MODE = True

SEED = 42
if QUICK_MODE:
    DATA_SIZES = [10_000, 25_000, 50_000]
    N_WARMUP, N_RUNS = 2, 5
    SWEEP_WARMUP, SWEEP_RUNS = 1, 3
    WRITE_DOCS, WRITE_REPEATS = 2_000, 2
else:
    DATA_SIZES = [100_000, 250_000, 500_000, 1_000_000]
    N_WARMUP, N_RUNS = 3, 15
    SWEEP_WARMUP, SWEEP_RUNS = 2, 10
    WRITE_DOCS, WRITE_REPEATS = 20_000, 5
if os.environ.get("BENCH_SIZES"):          # used for automated testing only
    DATA_SIZES = [int(x) for x in os.environ["BENCH_SIZES"].split(",")]

CHUNK_SIZE = 50_000          # documents generated and inserted per batch
WRITE_BATCH = 1_000          # documents per insert_many call in the write test
N_CUSTOMERS = 200_000        # customer_id range (high-cardinality field)
SWEEP_SELECTIVITIES = [0.001, 0.005, 0.01, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 0.95]

TEXT_KEYWORDS = {            # level: (word, share of reviews that contain it)
    "rare": ("waterproof", 0.002),
    "medium": ("durable", 0.02),
    "common": ("comfortable", 0.20),
}


print("QUICK_MODE =", QUICK_MODE, "| sizes =", DATA_SIZES, "| runs =", N_RUNS)


# SIMULATED DATASET
#
# Each document is one e-commerce order line. Values follow controlled, skewed distributions (Zipf for category,
# brand and review words) so that
#
# Data is generated in chunks of 50,000 with a seed per chunk, so the 100k dataset is exactly the first 100k
# documents of the 1M dataset.


from datetime import datetime

CATEGORIES = ["Electronics", "Fashion", "Home & Kitchen", "Beauty", "Sports", "Books", "Toys",
              "Grocery", "Automotive", "Health", "Garden", "Pet Supplies", "Office", "Music",
              "Baby", "Tools", "Jewellery", "Shoes", "Furniture", "Stationery"]
BRANDS = [f"brand_{i:03d}" for i in range(1, 201)]
COUNTRIES = ["Malaysia", "Singapore", "Indonesia", "Thailand", "Philippines", "Vietnam", "India",
             "Australia", "Japan", "South Korea", "China", "United States", "United Kingdom",
             "Germany", "Canada"]
STATUSES = ["delivered", "shipped", "processing", "cancelled", "returned"]
STATUS_P = [0.70, 0.12, 0.08, 0.05, 0.05]
RATING_P = [0.05, 0.07, 0.13, 0.35, 0.40]

# Review vocabulary. Words that share a stem with the control keywords

VOCAB = ("the and is it this very with for was but not product item quality price value delivery "
         "package seller order arrived quickly slowly fast slow great good nice bad poor excellent "
         "perfect amazing awesome terrible okay decent cheap expensive affordable worth recommend "
         "recommended love like dislike works working broken stopped fine easy hard simple design "
         "color colour size fit small large light heavy sturdy solid flimsy soft smooth rough "
         "battery screen sound noise loud quiet charger cable box packaging gift friend family kids "
         "home office kitchen travel daily use used using month week year again return refund "
         "replacement service support customer staff helpful reply fast shipping courier late early "
         "expected described picture photo real genuine original fake material fabric plastic metal "
         "wood glass leather stitching button zip strap handle wheel lid bottle cup pan pot knife "
         "phone laptop tablet watch camera headphones speaker shoes shirt jacket bag wallet book toy "
         "game ball bike lamp chair table bed pillow towel cream soap shampoo vitamin snack coffee "
         "tea rice").split()
VOCAB = list(dict.fromkeys(VOCAB))           # remove duplicates, keep order
KEYWORDS = [word for word, _ in TEXT_KEYWORDS.values()]
assert not set(KEYWORDS) & set(VOCAB)
WORDS = np.array(VOCAB + KEYWORDS)

def zipf_weights(n, s):
    w = 1.0 / np.arange(1, n + 1) ** s
    return w / w.sum()

CATEGORY_P = zipf_weights(len(CATEGORIES), 1.0)
BRAND_P = zipf_weights(len(BRANDS), 1.1)
COUNTRY_P = zipf_weights(len(COUNTRIES), 0.8)
VOCAB_P = zipf_weights(len(VOCAB), 0.9)
START_DATE = np.datetime64("2023-01-01T00:00:00")
DATE_SPAN_S = int((np.datetime64("2026-01-01T00:00:00") - START_DATE) / np.timedelta64(1, "s"))

def make_review_texts(rng, n):
    lengths = rng.integers(12, 31, size=n)
    words = WORDS[rng.choice(len(VOCAB), size=(n, 30), p=VOCAB_P)]
    for word, share in TEXT_KEYWORDS.values():
        rows = np.flatnonzero(rng.random(n) < share)
        positions = (rng.random(rows.size) * lengths[rows]).astype(int)
        words[rows, positions] = word
    return [" ".join(row[:length]) for row, length in zip(words, lengths)]

def generate_chunk(chunk_index, first_order_id, seed=SEED):
    # Generate CHUNK_SIZE documents. The same chunk_index always gives the same data.
    rng = np.random.default_rng([seed, chunk_index])
    n = CHUNK_SIZE
    order_dates = (START_DATE + rng.integers(0, DATE_SPAN_S, n).astype("timedelta64[s]")).tolist()
    columns = {
        "order_id": range(first_order_id, first_order_id + n),
        "customer_id": rng.integers(1, N_CUSTOMERS + 1, n).tolist(),
        "category": np.array(CATEGORIES)[rng.choice(len(CATEGORIES), n, p=CATEGORY_P)].tolist(),
        "brand": np.array(BRANDS)[rng.choice(len(BRANDS), n, p=BRAND_P)].tolist(),
        "price": np.round(np.clip(np.exp(rng.normal(4.0, 1.0, n)), 1, 5000), 2).tolist(),
        "rating": rng.choice([1, 2, 3, 4, 5], n, p=RATING_P).tolist(),
        "quantity": rng.integers(1, 6, n).tolist(),
        "country": np.array(COUNTRIES)[rng.choice(len(COUNTRIES), n, p=COUNTRY_P)].tolist(),
        "status": np.array(STATUSES)[rng.choice(len(STATUSES), n, p=STATUS_P)].tolist(),
        "order_date": order_dates,
        "review_text": make_review_texts(rng, n),
    }
    keys = list(columns)
    return [dict(zip(keys, values)) for values in zip(*columns.values())]

def load_dataset(n_docs):
    # Drop the collection and insert the first n_docs simulated documents.
    coll.drop()
    t0 = time.perf_counter()
    inserted, chunk_index = 0, 0
    while inserted < n_docs:
        docs = generate_chunk(chunk_index, first_order_id=inserted + 1)[: n_docs - inserted]
        coll.insert_many(docs, ordered=False)
        inserted += len(docs)
        chunk_index += 1
    client.admin.command("fsync")
    return time.perf_counter() - t0

preview = pd.DataFrame(generate_chunk(0, 1)[:5])
print("Sample of the simulated data:")
print(preview.drop(columns="review_text").to_string(index=False))
print("review_text example:", preview.review_text[0])



# STEP 5 – BENCHMARK HELPERS, QUERIES AND INDEX CONFIGURATIONS


import hashlib


IDX_CUSTOMER = ("idx_customer", [("customer_id", 1)], {})
IDX_CATEGORY = ("idx_category", [("category", 1)], {})
IDX_CAT_PRICE = ("idx_category_price", [("category", 1), ("price", 1)], {})
IDX_ESR = ("idx_category_rating_price", [("category", 1), ("rating", -1), ("price", 1)], {})
IDX_TEXT = ("idx_review_text", [("review_text", "text")], {"default_language": "english"})
IDX_PRICE = ("idx_price", [("price", 1)], {})


def q1_equality(customer_id):
    return {"filter": {"customer_id": customer_id}}

Q2_CATEGORY, Q2_PRICE_MIN, Q2_PRICE_MAX = "Home & Kitchen", 100, 300
def q2_compound():
    return {"filter": {"category": Q2_CATEGORY, "price": {"$gte": Q2_PRICE_MIN, "$lte": Q2_PRICE_MAX}},
            "sort": [("rating", -1)], "limit": 20}

def q3_regex(word):
    return {"filter": {"review_text": {"$regex": rf"\b{word}\b", "$options": "i"}},
            "projection": {"_id": 0, "order_id": 1}}

def q3_text(word):
    return {"filter": {"$text": {"$search": word}}, "projection": {"_id": 0, "order_id": 1}}

def build_run_plan(q1_customer_id):

    no_index_runs = [("Q1", "No index", q1_equality(q1_customer_id)),
                     ("Q2", "No index", q2_compound())]
    no_index_runs += [(f"Q3_{level}", "No index + $regex", q3_regex(word))
                      for level, (word, _) in TEXT_KEYWORDS.items()]
    return [
        {"index_set": "No secondary index", "specs": [], "runs": no_index_runs},
        {"index_set": "Single-field {customer_id}", "specs": [IDX_CUSTOMER],
         "runs": [("Q1", "Single-field {customer_id}", q1_equality(q1_customer_id))]},
        {"index_set": "Single-field {category}", "specs": [IDX_CATEGORY],
         "runs": [("Q2", "Single-field {category}", q2_compound())]},
        {"index_set": "Compound {category, price}", "specs": [IDX_CAT_PRICE],
         "runs": [("Q2", "Compound {category, price}", q2_compound())]},
        {"index_set": "Compound ESR {category, rating, price}", "specs": [IDX_ESR],
         "runs": [("Q2", "Compound ESR {category, rating, price}", q2_compound())]},
        {"index_set": "Text {review_text}", "specs": [IDX_TEXT],
         "runs": [(f"Q3_{level}", "Text index + $text", q3_text(word))
                  for level, (word, _) in TEXT_KEYWORDS.items()]},
        {"index_set": "All indexes together",
         "specs": [IDX_CUSTOMER, IDX_CATEGORY, IDX_CAT_PRICE, IDX_ESR, IDX_TEXT], "runs": []},
    ]

# running and timing
def run_query(query, collection=None):
    cursor = (collection or coll).find(query["filter"], query.get("projection"))
    if query.get("sort"):
        cursor = cursor.sort(query["sort"])
    if query.get("limit"):
        cursor = cursor.limit(query["limit"])
    if query.get("hint"):
        cursor = cursor.hint(query["hint"])
    return list(cursor)

def time_query(query, n_warmup=None, n_runs=None):
    n_warmup = N_WARMUP if n_warmup is None else n_warmup
    n_runs = N_RUNS if n_runs is None else n_runs
    for _ in range(n_warmup):
        run_query(query)
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        docs = run_query(query)
        times_ms.append((time.perf_counter() - t0) * 1000)
    return times_ms, docs

def collect_values(node, key):

    found = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key and isinstance(v, str):
                found.append(v)
            else:
                found += collect_values(v, key)
    elif isinstance(node, list):
        for item in node:
            found += collect_values(item, key)
    return found

def explain_query(query):
    command = {"find": COLL_NAME, "filter": query["filter"]}
    for key in ("projection", "limit", "hint"):
        if query.get(key) is not None:
            command[key] = query[key]
    if query.get("sort"):
        command["sort"] = dict(query["sort"])
    out = db.command("explain", command, verbosity="executionStats")
    stats = out["executionStats"]
    stages = collect_values(out["queryPlanner"]["winningPlan"], "stage")
    return {
        "winning_plan": " > ".join(dict.fromkeys(stages)),
        "uses_collscan": "COLLSCAN" in stages,
        "index_used": ", ".join(dict.fromkeys(collect_values(out["queryPlanner"]["winningPlan"], "indexName"))) or "-",
        "keys_examined": stats["totalKeysExamined"],
        "docs_examined": stats["totalDocsExamined"],
        "n_returned": stats["nReturned"],
        "server_time_ms": stats["executionTimeMillis"],
    }

def result_signature(query_id, docs):

    if query_id == "Q2":
        content = [d["rating"] for d in docs]
    else:
        content = sorted(d["order_id"] for d in docs)
    return hashlib.md5(json.dumps(content).encode()).hexdigest()[:12]

#  index management
def apply_indexes(specs):
    # Drop all secondary indexes, build the given ones, return build time per index
    coll.drop_indexes()
    build_s = {}
    for name, keys, options in specs:
        t0 = time.perf_counter()
        coll.create_index(keys, name=name, **options)
        build_s[name] = time.perf_counter() - t0
    client.admin.command("fsync")      # flush to disk so index sizes are accurate
    return build_s

def storage_stats():
    stats = next(coll.aggregate([{"$collStats": {"storageStats": {}}}]))["storageStats"]
    return stats


def write_throughput(n_docs, repeat):

    docs = []
    chunk_index = 10_000 + repeat
    while len(docs) < n_docs:
        new = generate_chunk(chunk_index, first_order_id=10**9 + len(docs), seed=SEED + 1)
        docs += new[: n_docs - len(docs)]
        chunk_index += 100
    for d in docs:
        d["bench_write"] = True
    t0 = time.perf_counter()
    for start in range(0, n_docs, WRITE_BATCH):
        coll.insert_many(docs[start:start + WRITE_BATCH], ordered=False)
    elapsed = time.perf_counter() - t0
    coll.delete_many({"bench_write": True})
    return n_docs / elapsed

print("Helpers ready.")


# MAIN EXPERIMENT AT EVERY DATA SIZE



raw_rows, explain_rows, index_rows, write_rows, load_rows, storage_rows = [], [], [], [], [], []

def save_main_results():
    pd.DataFrame(raw_rows).to_csv(os.path.join(RESULTS_DIR, "raw_runs.csv"), index=False)
    pd.DataFrame(explain_rows).to_csv(os.path.join(RESULTS_DIR, "explain_stats.csv"), index=False)
    pd.DataFrame(index_rows).to_csv(os.path.join(RESULTS_DIR, "index_stats.csv"), index=False)
    pd.DataFrame(write_rows).to_csv(os.path.join(RESULTS_DIR, "write_overhead.csv"), index=False)
    pd.DataFrame(load_rows).to_csv(os.path.join(RESULTS_DIR, "data_load.csv"), index=False)
    pd.DataFrame(storage_rows).to_csv(os.path.join(RESULTS_DIR, "storage_overhead.csv"), index=False)

experiment_start = time.perf_counter()
for n_docs in DATA_SIZES:
    print(f"\n===== {n_docs:,} documents =====")
    load_s = load_dataset(n_docs)
    base_stats = storage_stats()
    load_rows.append({"n_docs": n_docs, "load_s": round(load_s, 2),
                      "data_size_mb": base_stats["size"] / 1024**2,
                      "storage_size_mb": base_stats["storageSize"] / 1024**2,
                      "avg_doc_bytes": base_stats["avgObjSize"]})
    print(f"loaded in {load_s:.1f}s, data size {base_stats['size'] / 1024**2:.1f} MB")

    q1_customer_id = coll.find_one({"order_id": 1})["customer_id"]
    for entry in build_run_plan(q1_customer_id):
        build_s = apply_indexes(entry["specs"])
        stats = storage_stats()
        sizes = stats["indexSizes"]
        secondary_mb = (stats["totalIndexSize"] - sizes["_id_"]) / 1024**2
        storage_rows.append({"n_docs": n_docs, "index_set": entry["index_set"], "n_indexes": len(entry["specs"]),
                             "data_size_mb": stats["size"] / 1024**2,
                             "data_storage_mb": stats["storageSize"] / 1024**2,
                             "total_index_mb": stats["totalIndexSize"] / 1024**2,
                             "secondary_index_mb": secondary_mb,
                             "index_overhead_pct_of_data": 100 * secondary_mb / (stats["size"] / 1024**2)})
        for name, seconds in build_s.items():
            index_rows.append({"n_docs": n_docs, "index_set": entry["index_set"], "index_name": name,
                               "build_s": seconds, "size_mb": sizes[name] / 1024**2})
        index_rows.append({"n_docs": n_docs, "index_set": entry["index_set"], "index_name": "_id_ (default)",
                           "build_s": np.nan, "size_mb": sizes["_id_"] / 1024**2})

        for query_id, config, query in entry["runs"]:
            times_ms, docs = time_query(query)
            for run_no, t in enumerate(times_ms, 1):
                raw_rows.append({"n_docs": n_docs, "query_id": query_id, "config": config,
                                 "run": run_no, "latency_ms": t})
            plan = explain_query(query)
            explain_rows.append({"n_docs": n_docs, "query_id": query_id, "config": config,
                                 "client_returned": len(docs),
                                 "signature": result_signature(query_id, docs), **plan})
            print(f"  {query_id:10s} {config:40s} median {np.median(times_ms):9.2f} ms | "
                  f"{plan['winning_plan']} | docs examined {plan['docs_examined']:,}")

        for repeat in range(WRITE_REPEATS):
            write_rows.append({"n_docs": n_docs, "index_set": entry["index_set"], "repeat": repeat + 1,
                               "n_indexes": len(entry["specs"]),
                               "docs_per_s": write_throughput(WRITE_DOCS, repeat)})
        print(f"  write test with '{entry['index_set']}': "
              f"{np.median([r['docs_per_s'] for r in write_rows[-WRITE_REPEATS:]]):,.0f} docs/s")
    save_main_results()
print(f"\nMain experiment finished in {(time.perf_counter() - experiment_start) / 60:.1f} min")



# STEP 7 – EXP D: SELECTIVITY SWEEP (LARGEST DATA SIZE)
sweep_rows = []
n_docs = DATA_SIZES[-1]
if coll.estimated_document_count() != n_docs:
    load_dataset(n_docs)
apply_indexes([IDX_PRICE])
sample_prices = [d["price"] for d in coll.aggregate([{"$sample": {"size": 20_000}},
                                                     {"$project": {"_id": 0, "price": 1}}])]
for target in SWEEP_SELECTIVITIES:
    price_cut = float(np.quantile(sample_prices, target))
    base = {"filter": {"price": {"$lte": price_cut}}, "projection": {"_id": 0, "order_id": 1, "price": 1}}
    chosen = explain_query(base)
    for plan_name, hint in [("Collection scan (forced)", {"$natural": 1}),
                            ("Index scan {price} (forced)", "idx_price")]:
        query = {**base, "hint": hint}
        for _ in range(SWEEP_WARMUP):
            explain_query(query)                      # warm-up runs, not recorded
        runs = [explain_query(query) for _ in range(SWEEP_RUNS)]
        sweep_rows.append({
            "n_docs": n_docs, "target_selectivity": target, "price_cut": round(price_cut, 2),
            "actual_selectivity": runs[0]["n_returned"] / n_docs, "plan": plan_name,
            "median_server_ms": float(np.median([r["server_time_ms"] for r in runs])),
            "keys_examined": runs[0]["keys_examined"], "docs_examined": runs[0]["docs_examined"],
            "optimizer_choice": "COLLSCAN" if chosen["uses_collscan"] else "IXSCAN",
        })
    last = sweep_rows[-2:]
    print(f"selectivity {last[0]['actual_selectivity']:7.2%}: collscan {last[0]['median_server_ms']:7.1f} ms | "
          f"ixscan {last[1]['median_server_ms']:7.1f} ms | optimizer picks {last[0]['optimizer_choice']}")
pd.DataFrame(sweep_rows).to_csv(os.path.join(RESULTS_DIR, "selectivity_sweep.csv"), index=False)


# STEP 8 – EXP F: DATA INTEGRITY WITH A UNIQUE INDEX
# Shows how an index enforces integrity: without a unique index MongoDB silently accepts a duplicate `order_id` with one, duplicates are rejected individually and in bulk, and the unique index cannot even be built while duplicates exist.


from pymongo.errors import DuplicateKeyError, BulkWriteError, OperationFailure

integrity_rows = []
def log_step(step, action, outcome, detail):
    integrity_rows.append({"step": step, "action": action, "outcome": outcome, "detail": detail})
    print(f"{step}. {action}\n   -> {outcome}: {detail}")

demo = db["integrity_demo"]
demo.drop()
demo.insert_many(generate_chunk(9_999, first_order_id=1)[:1_000])

demo.insert_one({"order_id": 1, "customer_id": 0, "note": "duplicate"})
log_step(1, "Insert a second document with order_id = 1 (no unique index)", "ACCEPTED",
         f"{demo.count_documents({'order_id': 1})} documents now share order_id 1 - integrity silently broken")

try:
    demo.create_index("order_id", unique=True, name="uq_order_id")
    log_step(2, "Create unique index on order_id while the duplicate exists", "ACCEPTED", "unexpected")
except (DuplicateKeyError, OperationFailure) as e:
    log_step(2, "Create unique index on order_id while the duplicate exists", "REJECTED",
             f"error code {e.code} - index build fails until duplicates are removed")

demo.delete_one({"note": "duplicate"})
demo.create_index("order_id", unique=True, name="uq_order_id")
log_step(3, "Remove the duplicate and create the unique index", "ACCEPTED", "uq_order_id built")

try:
    demo.insert_one({"order_id": 1, "customer_id": 0, "note": "duplicate"})
    log_step(4, "Insert a duplicate order_id with the unique index", "ACCEPTED", "unexpected")
except DuplicateKeyError as e:
    log_step(4, "Insert a duplicate order_id with the unique index", "REJECTED",
             f"DuplicateKeyError, code {e.code}")

batch = [{"order_id": oid, "customer_id": 0} for oid in [2001, 2002, 5, 2003, 10, 2004, 2005, 20, 2006, 2007]]
try:
    demo.insert_many(batch, ordered=False)
except BulkWriteError as e:
    details = e.details
    log_step(5, "Bulk insert 10 documents, 3 with existing order_ids (ordered=False)", "PARTIAL",
             f"{details['nInserted']} inserted, {len(details['writeErrors'])} rejected as duplicates")

pd.DataFrame(integrity_rows).to_csv(os.path.join(RESULTS_DIR, "integrity_demo.csv"), index=False)
demo.drop()


# ACCESS CONTROL
import secrets
from pymongo.errors import OperationFailure

AUTH_PORT = 27018
acl_rows = []

subprocess.run(["pkill", "-f", "--", f"--port {AUTH_PORT}"], capture_output=True)   # stop an old demo server
time.sleep(2)
auth_path = os.path.join(BASE_DIR, "mongo_auth_demo")
shutil.rmtree(auth_path, ignore_errors=True)
start_mongod(AUTH_PORT, auth_path, 0.25, extra_args=["--auth"])

admin_pwd = secrets.token_urlsafe(16)
# The localhost exception allows creating the first admin user on a new server.
MongoClient("127.0.0.1", AUTH_PORT).admin.command(
    "createUser", "bench_admin", pwd=admin_pwd, roles=[{"role": "root", "db": "admin"}])
admin = MongoClient("127.0.0.1", AUTH_PORT, username="bench_admin", password=admin_pwd, authSource="admin")
acl_db = admin[DB_NAME]
acl_db.orders.insert_many(generate_chunk(9_998, first_order_id=1)[:1_000])
acl_db.command("createRole", "app_least_privilege_role",
               privileges=[{"resource": {"db": DB_NAME, "collection": ""},
                            "actions": ["find", "insert", "update", "remove"]}], roles=[])

users = {
    "analyst": [{"role": "read", "db": DB_NAME}],
    "app_writer": [{"role": "readWrite", "db": DB_NAME}],
    "app_least_privilege": [{"role": "app_least_privilege_role", "db": DB_NAME}],
    "dba": [{"role": "dbAdmin", "db": DB_NAME}, {"role": "read", "db": DB_NAME}],
}
passwords = {u: secrets.token_urlsafe(16) for u in users}
for user, roles in users.items():
    acl_db.command("createUser", user, pwd=passwords[user], roles=roles)

def try_action(action, func):
    try:
        func()
        return {"action": action, "allowed": True, "error": "-"}
    except OperationFailure as e:
        return {"action": action, "allowed": False, "error": e.details.get("codeName", str(e.code))}

for user, roles in users.items():
    if "acl_drop_target" not in acl_db.orders.index_information():
        acl_db.orders.create_index("country", name="acl_drop_target")
    user_coll = MongoClient("127.0.0.1", AUTH_PORT, username=user, password=passwords[user],
                            authSource=DB_NAME)[DB_NAME].orders
    checks = [
        try_action("find (read data)", lambda: user_coll.find_one()),
        try_action("insert document", lambda: user_coll.insert_one({"order_id": -1})),
        try_action("list indexes", lambda: list(user_coll.list_indexes())),
        try_action("create index", lambda: user_coll.create_index("brand", name="acl_test_idx")),
        try_action("drop index", lambda: user_coll.drop_index("acl_drop_target")),
    ]
    for check in checks:
        acl_rows.append({"user": user, "roles": " + ".join(r["role"] for r in roles), **check})
    acl_db.orders.delete_many({"order_id": -1})
    if "acl_test_idx" in acl_db.orders.index_information():
        acl_db.orders.drop_index("acl_test_idx")

try:
    admin.admin.command("shutdown")
except Exception:
    pass   # the server closes the connection while shutting down - expected

acl_table = pd.DataFrame(acl_rows)
acl_table.to_csv(os.path.join(RESULTS_DIR, "access_control_demo.csv"), index=False)
print(acl_table.pivot(index="user", columns="action", values="allowed")
      .reindex(columns=[c["action"] for c in checks]).to_string())



#SUMMARY STATISTICS, CORRECTNESS AND SIGNIFICANCE

from scipy.stats import mannwhitneyu, binom

def median_ci(values, level=0.95):
    # Distribution-free confidence interval for the median, taken from the ordered runs (binomial method).
    x = np.sort(np.asarray(values))
    n = len(x)
    k = int(binom.ppf((1 - level) / 2, n, 0.5))     # how many runs fall below the lower bound
    if k < 1:
        return x[0], x[-1]
    return x[k - 1], x[n - k]

raw = pd.read_csv(os.path.join(RESULTS_DIR, "raw_runs.csv"))
explain_df = pd.read_csv(os.path.join(RESULTS_DIR, "explain_stats.csv"))
index_df = pd.read_csv(os.path.join(RESULTS_DIR, "index_stats.csv"))
write_df = pd.read_csv(os.path.join(RESULTS_DIR, "write_overhead.csv"))
load_df = pd.read_csv(os.path.join(RESULTS_DIR, "data_load.csv"))
sweep_df = pd.read_csv(os.path.join(RESULTS_DIR, "selectivity_sweep.csv"))
storage_df = pd.read_csv(os.path.join(RESULTS_DIR, "storage_overhead.csv"))

BASELINE = {"Q1": "No index", "Q2": "No index"}
BASELINE.update({f"Q3_{level}": "No index + $regex" for level in TEXT_KEYWORDS})

summary = (raw.groupby(["n_docs", "query_id", "config"], sort=False)["latency_ms"]
              .agg(median_ms="median", mean_ms="mean", std_ms="std",
                   p95_ms=lambda s: s.quantile(0.95),
                   iqr_ms=lambda s: s.quantile(0.75) - s.quantile(0.25),
                   min_ms="min", max_ms="max", runs="count")
              .reset_index())

speedups, p_values, effect_sizes, ci_low, ci_high = [], [], [], [], []
for row in summary.itertuples():
    base_runs = raw[(raw.n_docs == row.n_docs) & (raw.query_id == row.query_id)
                    & (raw.config == BASELINE[row.query_id])]["latency_ms"]
    cfg_runs = raw[(raw.n_docs == row.n_docs) & (raw.query_id == row.query_id)
                   & (raw.config == row.config)]["latency_ms"]
    speedups.append(base_runs.median() / row.median_ms)
    low, high = median_ci(cfg_runs)
    ci_low.append(low)
    ci_high.append(high)
    if row.config == BASELINE[row.query_id]:
        p_values.append(np.nan)
        effect_sizes.append(np.nan)
    else:
        test = mannwhitneyu(base_runs, cfg_runs, alternative="two-sided")
        p_values.append(test.pvalue)
        effect_sizes.append(2 * test.statistic / (len(base_runs) * len(cfg_runs)) - 1)
summary["ci95_low_ms"] = ci_low
summary["ci95_high_ms"] = ci_high
summary["speedup_vs_baseline"] = speedups
summary["mann_whitney_p"] = p_values
summary["effect_size_r"] = effect_sizes
summary["throughput_qps"] = 1000 / summary["mean_ms"]     # one client, queries run back to back
summary = summary.merge(explain_df, on=["n_docs", "query_id", "config"], how="left")
summary.to_csv(os.path.join(RESULTS_DIR, "summary_latency.csv"), index=False)

correctness = (explain_df.groupby(["n_docs", "query_id"])
               .agg(configs=("config", "count"), distinct_results=("signature", "nunique"),
                    n_returned=("client_returned", "max"))
               .reset_index())
correctness["all_configs_agree"] = correctness["distinct_results"] == 1
correctness.to_csv(os.path.join(RESULTS_DIR, "correctness_checks.csv"), index=False)
print("Correctness check:", "PASSED" if correctness["all_configs_agree"].all() else "FAILED - see table")
print(correctness.to_string(index=False))

cols = ["query_id", "config", "median_ms", "ci95_low_ms", "ci95_high_ms", "p95_ms",
        "speedup_vs_baseline", "mann_whitney_p", "effect_size_r",
        "winning_plan", "keys_examined", "docs_examined", "n_returned"]
print(f"\nLatency summary at {summary.n_docs.max():,} documents:")
table = summary[summary.n_docs == summary.n_docs.max()][cols].round(3)
table["mann_whitney_p"] = table["mann_whitney_p"].map(lambda p: "-" if pd.isna(p) else f"{p:.1e}")
print(table.to_string(index=False))


# Figures plotting


import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 110,
})
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]     # fixed categorical order
MARKERS = ["o", "s", "^", "D"]
HATCHES = ["", "////", "....", "xxxx"]
SINGLE_COL = (3.5, 2.4)
size_label = FuncFormatter(lambda x, _: f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}k")
largest = int(raw.n_docs.max())
plain_number = FuncFormatter(lambda v, _: f"{v:g}")

def tidy_log_axes(ax, x_sizes=None):
    # Plain numbers on log axes and no cluttered minor tick labels.
    if ax.get_yscale() == "log":
        ax.yaxis.set_major_formatter(plain_number)
        ax.yaxis.set_minor_formatter(NullFormatter())
    if x_sizes is not None:
        ax.set_xticks(sorted(x_sizes))
        ax.xaxis.set_major_formatter(size_label)
        ax.xaxis.set_minor_formatter(NullFormatter())

def legend_below(ax, ncol=2):
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=ncol)

def save(fig, name):
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path)
    plt.show()
    print("saved", path)

def latency_vs_size(query_id, title, filename):
    data = summary[summary.query_id == query_id]
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    for i, (config, grp) in enumerate(data.groupby("config", sort=False)):
        ax.errorbar(grp.n_docs, grp.median_ms,
                    yerr=[grp.median_ms - grp.ci95_low_ms, grp.ci95_high_ms - grp.median_ms],
                    label=config, color=COLORS[i], marker=MARKERS[i], markersize=4,
                    linewidth=1.5, capsize=2, elinewidth=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    tidy_log_axes(ax, data.n_docs.unique())
    ax.set_xlabel("Collection size (documents)"); ax.set_ylabel("Median latency (ms, log)")
    ax.set_title(title); legend_below(ax, ncol=1 if data.config.nunique() > 2 else 2)
    save(fig, filename)


latency_vs_size("Q1", "Q1 equality lookup on customer_id", "fig1_q1_latency_vs_size.png")


latency_vs_size("Q2", "Q2 category + price range + sort by rating", "fig2_q2_latency_vs_size.png")


q2 = summary[(summary.query_id == "Q2") & (summary.n_docs == largest)]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
y = np.arange(len(q2)); h = 0.38
ax.barh(y - h / 2, q2.keys_examined.clip(lower=0.8), h, color=COLORS[0], label="Index keys examined")
ax.barh(y + h / 2, q2.docs_examined.clip(lower=0.8), h, color=COLORS[1], hatch="////",
        edgecolor="white", label="Documents examined")
for yi, (k, d) in enumerate(zip(q2.keys_examined, q2.docs_examined)):
    ax.text(max(k, 1) * 1.15, yi - h / 2, f"{k:,}", va="center", fontsize=6)
    ax.text(max(d, 1) * 1.15, yi + h / 2, f"{d:,}", va="center", fontsize=6)
ax.set_yticks(y); ax.set_yticklabels([c.replace(" {", "\n{") for c in q2.config])
ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlabel("Count (log scale)")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlim(0.8, max(q2.keys_examined.max(), q2.docs_examined.max()) * 8)
ax.set_title(f"Q2 work per query at {largest:,} documents (20 returned)")
ax.legend(frameon=False, loc="lower right")
save(fig, "fig3_q2_keys_docs_examined.png")


q3 = summary[summary.query_id.str.startswith("Q3") & (summary.n_docs == largest)].copy()
q3["level"] = q3.query_id.str.replace("Q3_", "")
levels = list(TEXT_KEYWORDS)
fig, ax = plt.subplots(figsize=(3.5, 2.6))
x = np.arange(len(levels)); w = 0.38
for i, config in enumerate(["No index + $regex", "Text index + $text"]):
    vals = q3[q3.config == config].set_index("level").loc[levels, "median_ms"]
    bars = ax.bar(x + (i - 0.5) * w, vals, w, color=COLORS[i], hatch=HATCHES[i], edgecolor="white", label=config)
    ax.bar_label(bars, fmt="%.1f", fontsize=6, padding=1)
ax.set_xticks(x)
ax.set_xticklabels([f"{lvl}: '{TEXT_KEYWORDS[lvl][0]}'\n({TEXT_KEYWORDS[lvl][1]:.1%} of reviews)" for lvl in levels],
                   fontsize=6)
ax.set_yscale("log"); tidy_log_axes(ax); ax.set_ylabel("Median latency (ms, log)")
ax.set_ylim(top=ax.get_ylim()[1] * 2.5)
ax.set_title(f"Q3 keyword search at {largest:,} documents")
ax.legend(frameon=False, loc="upper left", ncol=2)
save(fig, "fig4_q3_text_vs_regex.png")


fig, ax = plt.subplots(figsize=SINGLE_COL)
for i, (plan, grp) in enumerate(sweep_df.groupby("plan", sort=False)):
    ax.plot(grp.actual_selectivity * 100, grp.median_server_ms, label=plan,
            color=COLORS[i], marker=MARKERS[i], markersize=4, linewidth=1.5)
ax.set_xscale("log"); ax.set_xlabel("Selectivity (% of documents matched, log)")
ax.set_ylabel("Median server time (ms)")
ax.set_title(f"Range query price <= x at {int(sweep_df.n_docs.iloc[0]):,} documents")
ax.xaxis.set_major_formatter(plain_number); ax.xaxis.set_minor_formatter(NullFormatter())
legend_below(ax)
save(fig, "fig5_selectivity_sweep.png")


sizes = index_df[index_df.index_set != "All indexes together"].drop_duplicates(["n_docs", "index_name"])
order = ["_id_ (default)", "idx_customer", "idx_category", "idx_category_price",
         "idx_category_rating_price", "idx_review_text"]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
style = {"_id_ (default)": ("#666666", "o", "--"), "idx_customer": (COLORS[0], "o", "-"),
         "idx_category": (COLORS[1], "s", "-"), "idx_category_price": (COLORS[2], "^", "-"),
         "idx_category_rating_price": (COLORS[3], "D", "-"), "idx_review_text": ("#6a4ce2", "v", "-")}
for name in order:
    grp = sizes[sizes.index_name == name]
    if grp.empty:
        continue
    color, marker, ls = style[name]
    label = "default _id index" if name.startswith("_id_") else name
    ax.plot(grp.n_docs, grp.size_mb, label=label, color=color, marker=marker, linestyle=ls,
            markersize=4, linewidth=1.5)
ax.set_xscale("log"); ax.set_yscale("log"); tidy_log_axes(ax, sizes.n_docs.unique())
ax.set_xlabel("Collection size (documents)"); ax.set_ylabel("Index size on disk (MB, log)")
ax.set_title("Index storage cost"); legend_below(ax)
save(fig, "fig6_index_size.png")


builds = index_df[(index_df.index_set != "All indexes together") & index_df.build_s.notna()]
fig, ax = plt.subplots(figsize=SINGLE_COL)
for name in order[1:]:
    grp = builds[builds.index_name == name]
    if grp.empty:
        continue
    color, marker, ls = style[name]
    ax.plot(grp.n_docs, grp.build_s, label=name, color=color, marker=marker, markersize=4, linewidth=1.5)
ax.set_xscale("log"); ax.set_yscale("log"); tidy_log_axes(ax, builds.n_docs.unique())
ax.set_xlabel("Collection size (documents)"); ax.set_ylabel("Build time (s, log)")
ax.set_title("Index build time"); legend_below(ax)
save(fig, "fig7_index_build_time.png")


w_sum = (write_df[write_df.n_docs == largest].groupby("index_set", sort=False)["docs_per_s"]
         .median().reset_index())
fig, ax = plt.subplots(figsize=(3.5, 2.6))
bars = ax.barh(w_sum.index_set, w_sum.docs_per_s, color=COLORS[0])
bars[0].set_color("#999999")
ax.bar_label(bars, labels=[f"{v:,.0f}" for v in w_sum.docs_per_s], fontsize=6, padding=2)
ax.invert_yaxis(); ax.set_xlabel("Insert throughput (documents/s, median)")
ax.set_xlim(0, w_sum.docs_per_s.max() * 1.25)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
ax.set_title(f"Write overhead at {largest:,} documents")
save(fig, "fig8_write_overhead.png")



def median_of(query_id, config, n=largest):
    sel = summary[(summary.query_id == query_id) & (summary.config == config) & (summary.n_docs == n)]
    return float(sel.median_ms.iloc[0])

print(f"KEY FINDINGS at {largest:,} documents (median of {N_RUNS} timed runs)\n")
q1_none, q1_idx = median_of("Q1", "No index"), median_of("Q1", "Single-field {customer_id}")
print(f"Q1 equality : no index {q1_none:.2f} ms -> single-field {q1_idx:.3f} ms ({q1_none / q1_idx:,.0f}x faster)")
for cfg in ["Single-field {category}", "Compound {category, price}", "Compound ESR {category, rating, price}"]:
    v = median_of("Q2", cfg)
    print(f"Q2 {cfg:40s}: {v:9.3f} ms ({median_of('Q2', 'No index') / v:,.1f}x vs no index)")
esr, naive = median_of("Q2", "Compound ESR {category, rating, price}"), median_of("Q2", "Compound {category, price}")
print(f"   ESR key order vs non-ESR order: {naive / esr:,.1f}x faster")
for level, (word, share) in TEXT_KEYWORDS.items():
    rx, tx = median_of(f"Q3_{level}", "No index + $regex"), median_of(f"Q3_{level}", "Text index + $text")
    print(f"Q3 '{word}' ({share:.1%}): regex {rx:.1f} ms vs text index {tx:.1f} ms ({rx / tx:,.1f}x)")

pivot = sweep_df.pivot(index="actual_selectivity", columns="plan", values="median_server_ms").sort_index()
scan_wins = (pivot["Collection scan (forced)"] < pivot["Index scan {price} (forced)"]).tolist()
levels = pivot.index.tolist()
first_scan_win = next((i for i, w in enumerate(scan_wins) if w), len(levels))
scan_always_from = next((i for i in range(len(levels)) if all(scan_wins[i:])), len(levels))
if first_scan_win == len(levels):
    print("\nExp D: the index scan was faster at every selectivity tested.")
else:
    if first_scan_win > 0:
        print(f"\nExp D: the index scan was faster up to {levels[first_scan_win - 1]:.1%} selectivity;")
    if scan_always_from < len(levels):
        print(f"       the collection scan was faster at every level from {levels[scan_always_from]:.1%} upwards"
              + (f" (mixed results in between)." if scan_always_from > first_scan_win else "."))
        wrong = sweep_df[(sweep_df.plan == "Collection scan (forced)") & (sweep_df.optimizer_choice == "IXSCAN")
                         & (sweep_df.actual_selectivity >= levels[scan_always_from])]
        print(f"       the optimizer still chose the index scan at {len(wrong)} of those levels.")

last_sizes = index_df[(index_df.n_docs == largest) & (index_df.index_set != "All indexes together")]
print(f"\nIndex sizes: " + ", ".join(f"{r.index_name} {r.size_mb:.1f} MB"
                                      for r in last_sizes.drop_duplicates("index_name").itertuples()))
base_w = w_sum.set_index("index_set").docs_per_s
print("Insert throughput vs no index: " + ", ".join(
    f"{k}: {v / base_w.iloc[0] - 1:+.0%}" for k, v in base_w.iloc[1:].items()))
# Performance-storage-write trade-off per index set at the largest size [1], [2], [7]
CONFIG_OF = {"Single-field {customer_id}": "Single-field {customer_id}",
             "Single-field {category}": "Single-field {category}",
             "Compound {category, price}": "Compound {category, price}",
             "Compound ESR {category, rating, price}": "Compound ESR {category, rating, price}",
             "Text {review_text}": "Text index + $text"}
big = summary[summary.n_docs == largest]
tradeoff_rows = []
for r in storage_df[(storage_df.n_docs == largest) & (storage_df.n_indexes > 0)].itertuples():
    config = CONFIG_OF.get(r.index_set)
    speed = big[big.config == config] if config else big.iloc[0:0]
    tradeoff_rows.append({
        "index_set": r.index_set,
        "queries": ", ".join(speed.query_id) if len(speed) else "-",
        "speedup_vs_no_index": " / ".join(f"{x:,.1f}x" for x in speed.speedup_vs_baseline) if len(speed) else "-",
        "secondary_index_mb": round(r.secondary_index_mb, 1),
        "index_pct_of_data": round(r.index_overhead_pct_of_data, 1),
        "build_s": round(index_df[(index_df.n_docs == largest) & (index_df.index_set == r.index_set)].build_s.sum(), 2),
        "insert_change_vs_no_index": f"{base_w[r.index_set] / base_w.iloc[0] - 1:+.0%}",
    })
tradeoff = pd.DataFrame(tradeoff_rows)
tradeoff.to_csv(os.path.join(RESULTS_DIR, "tradeoff_summary.csv"), index=False)
print(f"\nTrade-off per index set at {largest:,} documents (speed-up / storage / build time / insert cost):")
print(tradeoff.to_string(index=False))

print("\nCorrectness:", "all configurations returned identical results" if correctness.all_configs_agree.all()
      else "MISMATCH - check correctness_checks.csv")

# dataset sample + generator settings for the public repository
pd.DataFrame(generate_chunk(0, 1)[:1_000]).to_csv(os.path.join(DATA_DIR, "orders_sample_1000.csv"), index=False)
with open(os.path.join(DATA_DIR, "generator_settings.json"), "w") as f:
    json.dump({"seed": SEED, "chunk_size": CHUNK_SIZE, "n_customers": N_CUSTOMERS, "data_sizes": DATA_SIZES,
               "text_keywords": TEXT_KEYWORDS, "categories": CATEGORIES, "category_zipf_s": 1.0,
               "brand_zipf_s": 1.1, "vocab_zipf_s": 0.9, "price": "lognormal(mu=4.0, sigma=1.0), clipped 1-5000",
               "rating_p": RATING_P, "status_p": dict(zip(STATUSES, STATUS_P))}, f, indent=2)

zip_path = shutil.make_archive(os.path.join(BASE_DIR, "mongodb_index_results"), "zip",
                               root_dir=BASE_DIR, base_dir="results")
print("\nAll results zipped to", zip_path)
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
