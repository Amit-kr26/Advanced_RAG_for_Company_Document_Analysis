import json

import pytest

from src.store import CorpusStore, validate_corpus_id


def make_store(tmp_path):
    return CorpusStore(tmp_path / "data")


def test_invalid_corpus_ids_rejected(tmp_path):
    store = make_store(tmp_path)
    for bad in ("../evil", "not-a-corpus", "", "XYZ123"):
        with pytest.raises(ValueError):
            store.corpus_dir(bad)


def test_manifest_roundtrip_and_publish(tmp_path):
    store = make_store(tmp_path)
    corpus_id = store.new_corpus_id()
    manifest = CorpusStore.new_manifest(corpus_id, 1, "job1", {"extract_model": "m"})
    store.write_manifest(corpus_id, 1, manifest)
    assert store.current_version(corpus_id) is None
    store.publish(corpus_id, 1)
    assert store.current_version(corpus_id) == 1
    loaded = store.load_manifest(corpus_id)
    assert loaded["job_id"] == "job1"
    assert store.next_version(corpus_id) == 2


def test_publish_requires_manifest(tmp_path):
    store = make_store(tmp_path)
    corpus_id = store.new_corpus_id()
    store.version_dir(corpus_id, 1).mkdir(parents=True)
    with pytest.raises(ValueError):
        store.publish(corpus_id, 1)


def test_corrupt_pointer_raises_value_error(tmp_path):
    store = make_store(tmp_path)
    corpus_id = store.new_corpus_id()
    store.corpus_dir(corpus_id).mkdir(parents=True)
    store.pointer_path(corpus_id).write_text("{}")
    with pytest.raises(ValueError):
        store.current_version(corpus_id)


def test_list_corpora_skips_broken_and_sorts_by_created_at(tmp_path):
    store = make_store(tmp_path)
    older = store.new_corpus_id()
    newer = store.new_corpus_id()
    broken = store.new_corpus_id()
    older_manifest = CorpusStore.new_manifest(older, 1, "j1", {})
    older_manifest["created_at"] = "2026-01-01T00:00:00+00:00"
    newer_manifest = CorpusStore.new_manifest(newer, 1, "j2", {})
    newer_manifest["created_at"] = "2026-02-01T00:00:00+00:00"
    store.write_manifest(older, 1, older_manifest)
    store.publish(older, 1)
    store.write_manifest(newer, 1, newer_manifest)
    store.publish(newer, 1)
    store.corpus_dir(broken).mkdir(parents=True)
    store.pointer_path(broken).write_text(json.dumps({"version": 1}))
    listed = store.list_corpora()
    assert [item["corpus_id"] for item in listed] == [older, newer]


def test_delete_removes_corpus(tmp_path):
    store = make_store(tmp_path)
    corpus_id = store.new_corpus_id()
    store.write_manifest(corpus_id, 1, CorpusStore.new_manifest(corpus_id, 1, "j", {}))
    store.publish(corpus_id, 1)
    store.delete(corpus_id)
    assert not store.corpus_dir(corpus_id).exists()


def test_validate_corpus_id_accepts_hex():
    assert validate_corpus_id("0123456789abcdef") == "0123456789abcdef"
