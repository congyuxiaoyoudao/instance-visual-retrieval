"""Persistence checks: edits must not corrupt or overwrite other annotations."""
import csv

import pytest

from instance_retrieval.annotate import AnnotationStore, case_id


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "results/coursework/failure_annotations.csv"
    path.parent.mkdir(parents=True)
    rows = [dict(dataset="roxford5k", protocol="hard", query_index="66",
                 query_name="query", method="dino_s14_518_cls", image_index=str(i),
                 image_name=f"image_{i}", category="", explanation="", figure="existing.png")
            for i in range(2)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return AnnotationStore(tmp_path)


def test_save_preserves_other_rows_and_updates_summary(store):
    fields, before = store.read()
    note = 'Same pattern, different facade.\nDetails: "window".'
    store.save(case_id(before[0]), ["", ""], "semantic_motif", note)
    after_fields, after = AnnotationStore(store.root).read()
    assert after_fields == fields
    assert after[1] == before[1]
    assert after[0]["explanation"] == note
    assert after[0]["figure"] == "existing.png"
    summary = store.path.with_name("E3_error_categories.csv").read_text()
    assert "semantic_motif" in summary and "dino_s14_518_cls,1" in summary


def test_stale_tab_cannot_overwrite_saved_annotation(store):
    _, rows = store.read()
    identity = case_id(rows[0])
    other_tab = AnnotationStore(store.root)
    store.save(identity, ["", ""], "viewpoint", "Perspective differs.")
    with pytest.raises(ValueError, match="another tab"):
        other_tab.save(identity, ["", ""], "other", "Stale edit.")
    assert store.read()[1][0]["category"] == "viewpoint"


@pytest.mark.parametrize("category,note", [("unknown", "Note"), ("lighting", "  ")])
def test_invalid_annotation_does_not_change_csv(store, category, note):
    before = store.path.read_bytes()
    with pytest.raises(ValueError):
        store.save(case_id(store.read()[1][0]), ["", ""], category, note)
    assert store.path.read_bytes() == before


def test_saving_another_row_keeps_concurrent_edits(store):
    _, rows = store.read()
    other_tab = AnnotationStore(store.root)
    store.save(case_id(rows[0]), ["", ""], "lighting", "Night versus day.")
    other_tab.save(case_id(rows[1]), ["", ""], "instance_detail", "Different window outline.")
    assert [r["category"] for r in store.read()[1]] == ["lighting", "instance_detail"]
