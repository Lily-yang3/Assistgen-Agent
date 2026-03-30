import json
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from app.core.config import ROOT_DIR


class TaskService:
    _lock = threading.Lock()

    def __init__(self):
        self.storage_dir = ROOT_DIR / "runtime" / "tasks"
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.tasks_file = self.storage_dir / "tasks.json"
        if not self.tasks_file.exists():
            self.tasks_file.write_text("{}", encoding="utf-8")

    def _read_all(self) -> Dict[str, Dict]:
        try:
            return json.loads(self.tasks_file.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _write_all(self, tasks: Dict[str, Dict]):
        self.tasks_file.write_text(
            json.dumps(tasks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def create_task(self, user_id: int, file_info: Dict) -> Dict:
        now = datetime.utcnow().isoformat()
        task = {
            "task_id": str(uuid.uuid4()),
            "user_id": user_id,
            "status": "pending",
            "created_at": now,
            "updated_at": now,
            "file_info": file_info,
            "result": None,
            "error": None,
        }

        with self._lock:
            tasks = self._read_all()
            tasks[task["task_id"]] = task
            self._write_all(tasks)

        return task

    def update_task(self, task_id: str, **updates) -> Optional[Dict]:
        with self._lock:
            tasks = self._read_all()
            task = tasks.get(task_id)
            if not task:
                return None

            task.update(updates)
            task["updated_at"] = datetime.utcnow().isoformat()
            tasks[task_id] = task
            self._write_all(tasks)
            return task

    def get_task(self, task_id: str) -> Optional[Dict]:
        with self._lock:
            return self._read_all().get(task_id)
