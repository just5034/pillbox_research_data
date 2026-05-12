"""Build CpGPT illumina_metadata.db from already-cloned InfiniumAnnotationV1 repo.

Run this on the login node after cloning the manifest repo:
    python scripts/build_cpgpt_metadata.py

Expects:
    cpgpt_deps/manifests/InfiniumAnnotationV1/  (cloned repo)

Creates:
    cpgpt_deps/illumina_metadata.db  (SQLite with probe-to-location mappings)
"""
import os
import sys
import logging
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
os.chdir(ROOT_DIR)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_cpgpt_metadata")

deps_dir = "cpgpt_deps"
manifests_dir = Path(deps_dir) / "manifests"
repo_dir = manifests_dir / "InfiniumAnnotationV1"
db_path = Path(deps_dir) / "illumina_metadata.db"

# Check repo exists
if not repo_dir.exists() or not any(repo_dir.iterdir()):
    logger.error(f"InfiniumAnnotationV1 not found at {repo_dir}")
    logger.error("Clone it first:")
    logger.error(f"  git clone --depth 1 https://github.com/zhou-lab/InfiniumAnnotationV1.git {repo_dir}")
    sys.exit(1)

logger.info(f"Manifest repo: {repo_dir}")
logger.info(f"Contents: {[x.name for x in repo_dir.iterdir()]}")

# Remove empty DB if it exists
if db_path.exists() and db_path.stat().st_size < 1000:
    logger.info(f"Removing empty DB: {db_path}")
    db_path.unlink()

# Initialize embedder (required by prober)
logger.info("Initializing DNALLMEmbedder...")
from cpgpt.data.components.dna_llm_embedder import DNALLMEmbedder
embedder = DNALLMEmbedder(dependencies_dir=deps_dir)

# Construct prober manually (bypass __init__ which tries git clone)
logger.info("Constructing IlluminaMethylationProber (bypassing __init__)...")
from cpgpt.data.components.illumina_methylation_prober import IlluminaMethylationProber

prober = object.__new__(IlluminaMethylationProber)
prober.dependencies_dir = deps_dir
prober.manifests_dir = manifests_dir
prober.embedder = embedder
prober.logger = logger
prober.illumina_metadata_dict = {"processed_files": []}

# Parse manifests into SQLite DB
logger.info("Parsing Illumina manifests into SQLite DB...")
logger.info("This takes 10-30 minutes. Please wait.")

try:
    prober.parse_illumina_metadata()
    logger.info("Parsing complete!")
except Exception as e:
    logger.error(f"Parsing failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Verify result
if db_path.exists():
    import sqlitedict
    with sqlitedict.SqliteDict(str(db_path)) as db:
        keys = list(db.keys())
        logger.info(f"DB created: {db_path} ({db_path.stat().st_size / 1e6:.1f} MB)")
        logger.info(f"Keys: {keys}")
        for k in keys[:5]:
            v = db[k]
            if isinstance(v, dict):
                logger.info(f"  {k}: {len(v)} entries")
else:
    logger.error("DB was not created!")
    sys.exit(1)

logger.info("Done. You can now run: bash slurm/run_encoding.sh")
