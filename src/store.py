import json
import os
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

CORPUS_ID_PATTERN = re.compile(r"^[a-f0-9]{12,32}$")


def validate_corpus_id(corpus_id):
    if not isinstance(corpus_id, str) or not CORPUS_ID_PATTERN.match(corpus_id):
        raise ValueError(f"Invalid corpus id {corpus_id!r}")
    return corpus_id


class CorpusStore:
    def __init__(self, data_dir):
        self.root = Path(data_dir) / "corpora"
        self.root.mkdir(parents=True, exist_ok=True)

    def new_corpus_id(self):
        return uuid.uuid4().hex[:16]

    def corpus_dir(self, corpus_id):
        validate_corpus_id(corpus_id)
        return self.root / corpus_id

    def pointer_path(self, corpus_id):
        return self.corpus_dir(corpus_id) / "current.json"

    def version_dir(self, corpus_id, version):
        return self.corpus_dir(corpus_id) / f"v{int(version)}"

    def current_version(self, corpus_id):
        pointer = self.pointer_path(corpus_id)
        if not pointer.exists():
            return None
        data = json.loads(pointer.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("version"), int):
            raise ValueError(f"Corrupt current pointer for corpus {corpus_id}")
        return int(data["version"])

    def latest_version(self, corpus_id):
        directory = self.corpus_dir(corpus_id)
        if not directory.exists():
            return None
        versions = []
        for child in directory.iterdir():
            if child.is_dir() and re.match(r"^v\d+$", child.name):
                versions.append(int(child.name[1:]))
        return max(versions) if versions else None

    def next_version(self, corpus_id):
        latest = self.latest_version(corpus_id)
        return 1 if latest is None else latest + 1

    def publish(self, corpus_id, version):
        directory = self.corpus_dir(corpus_id)
        directory.mkdir(parents=True, exist_ok=True)
        if not self.version_dir(corpus_id, version).exists():
            raise ValueError(f"Version {version} of corpus {corpus_id} does not exist")
        if not (self.version_dir(corpus_id, version) / "manifest.json").exists():
            raise ValueError(f"Version {version} of corpus {corpus_id} has no manifest")
        tmp_path = directory / f".current-{uuid.uuid4().hex}.tmp"
        tmp_path.write_text(json.dumps({"version": int(version)}), encoding="utf-8")
        os.replace(tmp_path, self.pointer_path(corpus_id))

    def write_manifest(self, corpus_id, version, manifest):
        version_dir = self.version_dir(corpus_id, version)
        version_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = version_dir / f".manifest-{uuid.uuid4().hex}.tmp"
        tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, version_dir / "manifest.json")

    def load_manifest(self, corpus_id, version=None):
        if version is None:
            version = self.current_version(corpus_id)
            if version is None:
                raise ValueError(f"Corpus {corpus_id} has no published version")
        path = self.version_dir(corpus_id, version) / "manifest.json"
        if not path.exists():
            raise ValueError(f"Corpus {corpus_id} version {version} has no manifest")
        return json.loads(path.read_text(encoding="utf-8"))

    def list_corpora(self):
        corpora = []
        if not self.root.exists():
            return corpora
        for child in sorted(self.root.iterdir()):
            if not child.is_dir() or not CORPUS_ID_PATTERN.match(child.name):
                continue
            try:
                version = self.current_version(child.name)
                if version is None:
                    continue
                manifest = self.load_manifest(child.name, version)
            except (ValueError, OSError, json.JSONDecodeError, KeyError, TypeError, AttributeError):
                continue
            if not isinstance(manifest, dict):
                continue
            documents = manifest.get("documents") if isinstance(manifest.get("documents"), list) else []
            corpora.append(
                {
                    "corpus_id": child.name,
                    "version": version,
                    "status": manifest.get("status"),
                    "created_at": manifest.get("created_at"),
                    "documents": documents,
                    "document_count": len(documents),
                    "examples": manifest.get("examples") or [],
                }
            )
        corpora.sort(key=lambda item: item.get("created_at") or "")
        return corpora

    def delete(self, corpus_id):
        directory = self.corpus_dir(corpus_id)
        if directory.exists():
            shutil.rmtree(directory)

    @staticmethod
    def new_manifest(corpus_id, version, job_id, settings_snapshot):
        return {
            "corpus_id": corpus_id,
            "version": version,
            "job_id": job_id,
            "status": "building",
            "created_at": datetime.now(UTC).isoformat(),
            "documents": [],
            "settings": settings_snapshot,
        }
