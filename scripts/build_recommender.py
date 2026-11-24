"""Build models/recommender_index.joblib from MongoDB (or the CSV fallback)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config
from app.services import catalog_store
from app.services.recommender import Recommender


def main() -> None:
    products = catalog_store.get_products()
    catalog_store.clear_cache()
    if not products:
        raise SystemExit(
            "No products found. Run generate_data.py, or export_mongo_data.py "
            "from a populated MongoDB."
        )
    index = Recommender.build(products, config.MODEL_VERSION)
    index.save()
    print(f"Indexed {len(index.product_ids)} products -> {config.RECOMMENDER_INDEX_PATH}")


if __name__ == "__main__":
    main()