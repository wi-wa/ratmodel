# Checks used for the raw data and article releases

`../export_hf_ratmodel.py` builds `data/raw_data/` and `data/articles/` of the Hugging Face dataset `Ambulare/ratmodel`.
The three scripts here are copied unchanged from the release folder on birget (`outputs/hf-ratmodel-20261221/`).
They find the release from their own location, so copy them into the release folder before running them.

- `resolve_links.py` filled in the source URL of 239 `scott_lesswrong` records, and of the 3,568 articles written from
  them, after the first export. It reads `../data_collection/raw_data/scott_lesswrong.jsonl` relative to the article
  generation folder.
- `verify_export.py` and `verify_final.py` re-read the written shards and check row counts, links to the source
  records, URLs, comment ids, body spans and unique article ids.

`../export_hf_dialogues.py` builds and validates `data/dialogues/` in one file.
