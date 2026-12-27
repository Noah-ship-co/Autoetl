"""Table-level holdout split and dataset construction entry point."""

HELDOUT_INDUSTRY_TABLES = {
    "taxis",
    "finance_apple",
    "police_killings",
    "avengers",
    "airports",
}


def build_all_table_etl_datasets(
    data_root: str, verify_workers: int = 8, *, output_dir: str | None = None
) -> dict:
    from autoetl_rl.data.table_etl_builder import build_all_table_etl_datasets as build

    return build(data_root, verify_workers, output_dir=output_dir)
