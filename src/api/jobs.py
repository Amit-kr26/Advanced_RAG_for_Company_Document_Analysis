import asyncio
import hashlib
import json
import logging
import os
import shutil
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.concurrency import run_in_threadpool

from src.api.middleware import AppError
from src.ingestion import safe_document_stem
from src.store import CorpusStore, validate_corpus_id

logger = logging.getLogger(__name__)

ALLOWED_SUFFIXES = (".pdf", ".csv", ".docx", ".html", ".htm")


class JobManager:
    def __init__(self, settings, store, pipeline_factory, queue=None):
        self.settings = settings
        self.store = store
        self.pipeline_factory = pipeline_factory
        # Set when REDIS_URL is configured: builds run in a separate worker process.
        self.queue = queue
        self.jobs = {}
        self.jobs_lock = threading.Lock()
        self.job_tasks = {}
        self.version_lock = asyncio.Lock()
        self.build_semaphore = asyncio.Semaphore(1)
        self.publish_lock = threading.Lock()

    def bind_loop_primitives(self):
        self.version_lock = asyncio.Lock()
        self.build_semaphore = asyncio.Semaphore(1)

    def _read_json_file(self, path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _write_json_atomic(self, path, data):
        tmp_path = path.parent / f".{path.name}-{uuid.uuid4().hex}.tmp"
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)

    def _sanitize_error(self, message):
        cleaned = str(message)
        for prefix in (str(self.settings.data_dir), str(self.settings.base_dir)):
            cleaned = cleaned.replace(prefix, "")
        return cleaned[:300]

    def job_record(self, job_id):
        with self.jobs_lock:
            record = self.jobs.get(job_id)
            return dict(record) if record is not None else None

    def update(self, job_id, **changes):
        with self.jobs_lock:
            record = self.jobs.get(job_id)
            if record is None:
                return None
            record.update(changes)
            record["updated_at"] = time.time()
            snapshot = dict(record)
        try:
            if not self.store.corpus_dir(record["corpus_id"]).exists():
                return snapshot
            version_dir = self.store.version_dir(record["corpus_id"], record["version"])
            version_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = version_dir / f".job-{uuid.uuid4().hex}.tmp"
            tmp_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            os.replace(tmp_path, version_dir / "job.json")
        except (OSError, ValueError):
            pass
        return snapshot

    def find(self, job_id):
        record = self.job_record(job_id)
        if record is not None:
            return record
        if not self.store.root.exists():
            return None
        for corpus_dir in self.store.root.iterdir():
            if not corpus_dir.is_dir():
                continue
            for version_dir in corpus_dir.iterdir():
                if not version_dir.is_dir():
                    continue
                job_data = self._read_json_file(version_dir / "job.json")
                manifest = self._read_json_file(version_dir / "manifest.json")
                job_matches = job_data is not None and job_data.get("job_id") == job_id
                manifest_matches = manifest is not None and manifest.get("job_id") == job_id
                if not job_matches and not manifest_matches:
                    continue
                merged = dict(job_data or {})
                if manifest_matches:
                    if manifest.get("status") in ("ready", "failed"):
                        merged["status"] = manifest.get("status")
                        merged["stage"] = manifest.get("stage")
                        merged["error"] = manifest.get("error")
                    merged.setdefault("corpus_id", manifest.get("corpus_id"))
                    merged.setdefault("version", manifest.get("version"))
                    merged.setdefault("job_id", job_id)
                return merged if merged.get("job_id") == job_id else None
        return None

    def register(self, job_id, corpus_id, version, file_count=0):
        record = {
            "job_id": job_id,
            "corpus_id": corpus_id,
            "version": version,
            "status": "queued",
            "stage": "queued",
            "error": None,
            "created_at": time.time(),
            "updated_at": time.time(),
            "files": file_count,
        }
        with self.jobs_lock:
            self.jobs[job_id] = record
        self.update(job_id)
        return record

    async def schedule_build(self, job_id, corpus_id, version):
        if self.queue is not None:
            # The worker owns the record from here; status is read back from job.json.
            await self.queue.enqueue_job("build_corpus", job_id, corpus_id, version, _job_id=job_id)
            with self.jobs_lock:
                self.jobs.pop(job_id, None)
            return
        task = asyncio.create_task(self.run_build(job_id, corpus_id, version))
        self.job_tasks[job_id] = task
        task.add_done_callback(lambda _task, jid=job_id: self.job_tasks.pop(jid, None))

    async def run_build(self, job_id, corpus_id, version):
        async with self.build_semaphore:
            self.update(job_id, status="running", stage="parsing")
            try:
                version_dir = self.store.version_dir(corpus_id, version)

                def progress(stage):
                    if not self.store.corpus_dir(corpus_id).exists():
                        raise RuntimeError("Corpus was deleted during build")
                    self.update(job_id, stage=stage)

                documents = await run_in_threadpool(self.pipeline_factory().build, version_dir, progress)
                manifest = self.store.load_manifest(corpus_id, version)
                manifest["documents"] = documents
                manifest["status"] = "ready"
                manifest["stage"] = "ready"
                self.store.write_manifest(corpus_id, version, manifest)
                with self.publish_lock:
                    current = self.store.current_version(corpus_id)
                    if current is None or version > current:
                        self.store.publish(corpus_id, version)
                    else:
                        logger.info("Corpus %s v%s built but not published; v%s is current", corpus_id, version, current)
                self.update(job_id, status="ready", stage="ready", error=None)
                logger.info("Corpus %s v%s ready with %d documents", corpus_id, version, len(documents))
            except asyncio.CancelledError:
                self.update(job_id, status="failed", stage="failed", error="Cancelled")
                raise
            except Exception as exc:
                logger.exception("Build job %s failed", job_id)
                message = self._sanitize_error(f"{type(exc).__name__}: {exc}")
                if self.store.corpus_dir(corpus_id).exists():
                    try:
                        manifest = self.store.load_manifest(corpus_id, version)
                    except Exception:
                        manifest = CorpusStore.new_manifest(corpus_id, version, job_id, self.settings.public_snapshot())
                    manifest["status"] = "failed"
                    manifest["stage"] = "failed"
                    manifest["error"] = message
                    try:
                        self.store.write_manifest(corpus_id, version, manifest)
                    except Exception:
                        logger.exception("Could not persist failed manifest for job %s", job_id)
                self.update(job_id, status="failed", stage="failed", error=message)

    async def stream_uploads(self, files, raw_dir, existing_hashes=None):
        if not files:
            raise AppError(400, "no_files", "No files provided")
        if len(files) > self.settings.max_files:
            raise AppError(413, "too_many_files", f"Too many files (max {self.settings.max_files})")
        raw_dir = Path(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        seen_hashes = set(existing_hashes or set())
        written = []
        skipped_duplicates = 0
        total = 0
        try:
            for upload in files:
                filename = upload.filename or ""
                suffix = Path(filename).suffix.lower()
                if suffix not in ALLOWED_SUFFIXES:
                    raise AppError(400, "invalid_file_type", "Only PDF, CSV, DOCX and HTML files are accepted")
                digest = hashlib.sha256()
                size = 0
                prefix = b""
                tmp_path = raw_dir / f".upload-{uuid.uuid4().hex}.tmp"
                try:
                    with open(tmp_path, "wb") as handle:
                        while True:
                            chunk = await upload.read(1024 * 1024)
                            if not chunk:
                                break
                            if len(prefix) < 5:
                                prefix += chunk[:5]
                            size += len(chunk)
                            if size > self.settings.max_file_size_bytes:
                                raise AppError(413, "file_too_large", f"File too large: {filename}")
                            total += len(chunk)
                            if total > self.settings.max_total_bytes:
                                raise AppError(413, "upload_too_large", "Total upload too large")
                            digest.update(chunk)
                            await asyncio.to_thread(handle.write, chunk)
                except BaseException:
                    tmp_path.unlink(missing_ok=True)
                    raise
                finally:
                    await upload.close()
                if suffix == ".pdf" and not prefix.startswith(b"%PDF-"):
                    tmp_path.unlink(missing_ok=True)
                    raise AppError(400, "invalid_file_type", "Uploaded content is not a PDF")
                if suffix == ".docx" and not prefix.startswith(b"PK"):
                    tmp_path.unlink(missing_ok=True)
                    raise AppError(400, "invalid_file_type", "Uploaded content is not a DOCX file")
                file_hash = digest.hexdigest()
                if file_hash in seen_hashes:
                    tmp_path.unlink(missing_ok=True)
                    skipped_duplicates += 1
                    logger.info("Skipped duplicate upload %s", filename)
                    continue
                seen_hashes.add(file_hash)
                stem = safe_document_stem(filename)
                final_path = raw_dir / f"{stem}-{file_hash[:12]}{suffix}"
                os.replace(tmp_path, final_path)
                written.append(final_path)
            if not written:
                raise AppError(400, "no_files", "No new files were stored (all duplicates)")
            return written, seen_hashes, skipped_duplicates
        except BaseException:
            for path in written:
                path.unlink(missing_ok=True)
            raise

    def copy_previous_raw(self, corpus_id, from_version, to_raw_dir):
        source = self.store.version_dir(corpus_id, from_version) / "raw"
        target = Path(to_raw_dir)
        target.mkdir(parents=True, exist_ok=True)
        hashes = set()
        if source.exists():
            for path in sorted(p for p in source.iterdir() if p.suffix.lower() in ALLOWED_SUFFIXES):
                shutil.copy2(path, target / path.name)
                digest = hashlib.sha256()
                with open(path, "rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                hashes.add(digest.hexdigest())
        return hashes

    def fail_version(self, job_id, corpus_id, version, exc):
        message = self._sanitize_error(f"{type(exc).__name__}: {exc}")
        if self.store.corpus_dir(corpus_id).exists():
            try:
                manifest = self.store.load_manifest(corpus_id, version)
            except Exception:
                manifest = CorpusStore.new_manifest(corpus_id, version, job_id, self.settings.public_snapshot())
            manifest["status"] = "failed"
            manifest["stage"] = "failed"
            manifest["error"] = message
            try:
                self.store.write_manifest(corpus_id, version, manifest)
            except Exception:
                logger.exception("Could not persist failed manifest for job %s", job_id)
        self.update(job_id, status="failed", stage="failed", error=message)

    async def create_corpus(self, files):
        async with self.version_lock:
            corpus_id = self.store.new_corpus_id()
            version = 1
            job_id = uuid.uuid4().hex
            version_dir = self.store.version_dir(corpus_id, version)
            (version_dir / "raw").mkdir(parents=True, exist_ok=True)
            manifest = CorpusStore.new_manifest(corpus_id, version, job_id, self.settings.public_snapshot())
            self.store.write_manifest(corpus_id, version, manifest)
        self.register(job_id, corpus_id, version)
        try:
            written, _hashes, skipped = await self.stream_uploads(files, version_dir / "raw")
        except BaseException as exc:
            self.fail_version(job_id, corpus_id, version, exc)
            raise
        self.update(job_id, files=len(written), duplicates_skipped=skipped)
        await self.schedule_build(job_id, corpus_id, version)
        return corpus_id, job_id, version

    def _latest_usable_version(self, corpus_id, latest):
        for version in range(latest, 0, -1):
            manifest = self._read_json_file(self.store.version_dir(corpus_id, version) / "manifest.json")
            if manifest is not None and manifest.get("status") != "failed":
                return version
        return None

    async def add_corpus_version(self, corpus_id, files):
        try:
            validate_corpus_id(corpus_id)
        except ValueError:
            raise AppError(400, "invalid_corpus", "Invalid corpus id") from None
        async with self.version_lock:
            latest = self.store.latest_version(corpus_id)
            if latest is None:
                raise AppError(404, "corpus_not_found", "Corpus not found")
            base_version = self._latest_usable_version(corpus_id, latest)
            if base_version is None:
                raise AppError(409, "no_usable_version", "Every version of this corpus failed; upload a new corpus")
            version = self.store.next_version(corpus_id)
            job_id = uuid.uuid4().hex
            version_dir = self.store.version_dir(corpus_id, version)
            (version_dir / "raw").mkdir(parents=True, exist_ok=True)
            manifest = CorpusStore.new_manifest(corpus_id, version, job_id, self.settings.public_snapshot())
            self.store.write_manifest(corpus_id, version, manifest)
            self.register(job_id, corpus_id, version)
            try:
                existing = await run_in_threadpool(self.copy_previous_raw, corpus_id, base_version, version_dir / "raw")
                written, _hashes, skipped = await self.stream_uploads(files, version_dir / "raw", existing)
            except BaseException as exc:
                self.fail_version(job_id, corpus_id, version, exc)
                raise
            self.update(job_id, files=len(written), duplicates_skipped=skipped)
            await self.schedule_build(job_id, corpus_id, version)
        return corpus_id, job_id, version

    def recover_interrupted(self):
        if not self.store.root.exists():
            return
        cutoff = datetime.now(UTC) - timedelta(days=7)
        for corpus_dir in self.store.root.iterdir():
            if not corpus_dir.is_dir():
                continue
            corpus_id = corpus_dir.name
            try:
                validate_corpus_id(corpus_id)
            except ValueError:
                continue
            try:
                current = self.store.current_version(corpus_id)
            except (ValueError, OSError, json.JSONDecodeError):
                current = None
            for version_dir in sorted(corpus_dir.iterdir()):
                if not version_dir.is_dir() or not version_dir.name.startswith("v"):
                    continue
                try:
                    version = int(version_dir.name[1:])
                except ValueError:
                    continue
                manifest = self._read_json_file(version_dir / "manifest.json")
                if manifest is None:
                    continue
                status = manifest.get("status")
                if status in ("building", "queued"):
                    manifest["status"] = "failed"
                    manifest["stage"] = "failed"
                    manifest["error"] = "InterruptedByRestart: build did not complete before restart"
                    try:
                        self._write_json_atomic(version_dir / "manifest.json", manifest)
                        job = self._read_json_file(version_dir / "job.json")
                        if job is not None:
                            job["status"] = "failed"
                            job["stage"] = "failed"
                            job["error"] = manifest["error"]
                            self._write_json_atomic(version_dir / "job.json", job)
                    except OSError:
                        logger.exception("Could not mark interrupted job in %s", version_dir)
                elif status == "ready" and (current is None or version > current):
                    try:
                        self.store.publish(corpus_id, version)
                        current = version
                    except (ValueError, OSError):
                        logger.exception("Could not publish ready orphan version %s of %s", version, corpus_id)
                elif status == "failed":
                    created_raw = manifest.get("created_at") or ""
                    try:
                        created = datetime.fromisoformat(str(created_raw).replace("Z", "+00:00"))
                    except ValueError:
                        continue
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=UTC)
                    if created < cutoff and version != current:
                        try:
                            shutil.rmtree(version_dir)
                        except OSError:
                            logger.exception("Could not prune failed version %s", version_dir)
