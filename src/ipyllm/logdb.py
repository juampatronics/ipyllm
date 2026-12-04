# Copyright 2026 Juan Pablo de la Cruz Gutiérrez
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Project-local storage for the LLM log database.

The ``llm`` library logs prompts and responses to a SQLite database in a
per-user application-support directory. ipyllm keeps the same logs with the
code they describe instead: ``<project root>/.ipyllm/logs.db``. The project
root is the top level of the enclosing git repository, so the database is
the same file no matter where IPython is started from within the project.
"""

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sqlite_utils

LOG_DIR_NAME = ".ipyllm"
LOG_DB_NAME = "logs.db"

# A local ``git rev-parse`` should be milliseconds; the timeout guards against
# an unresponsive git (locked index, a stuck pager) hanging prompt startup.
_GIT_TIMEOUT_SECONDS = 10


def project_root() -> Path:
    """The project root: the top level of the enclosing git repository.

    Resolved from the current working directory at call time, so the same
    extension instance logs to the right place even if the shell changes
    directory. Falls back to the current directory when git is unavailable
    or the directory is not inside a repository, so logging still works
    outside a git project.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.CalledProcessError):
        return Path.cwd()
    root = Path(completed.stdout.strip())
    return root if root.is_dir() else Path.cwd()


def log_db_path() -> Path:
    """The log database: ``<project root>/.ipyllm/logs.db``."""
    return project_root() / LOG_DIR_NAME / LOG_DB_NAME


def open_log_database() -> "sqlite_utils.Database":
    """Open the project log database, creating the file and schema if needed.

    Uses the ``llm`` library's own migrations, so the database stays
    compatible with ``llm logs`` and any other tool that reads it.
    """
    import sqlite_utils
    from llm.migrations import migrate

    path = log_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite_utils.Database(path)
    migrate(db)
    return db
