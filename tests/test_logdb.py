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

import os
import subprocess
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ipyllm.logdb import (
    LOG_DB_NAME,
    LOG_DIR_NAME,
    log_db_path,
    open_log_database,
    project_root,
)


def _run_git(*args, cwd):
    subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )


def _chdir(path):
    """Change the process working directory, returning the previous one."""
    old = Path.cwd()
    os.chdir(path)
    return old


class ProjectRootTests(unittest.TestCase):
    def test_repository_root_is_found_from_a_subdirectory(self):
        """The root is the repo top level regardless of the starting cwd."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _run_git("init", "-q", cwd=root)
            subdir = root / "src" / "pkg"
            subdir.mkdir(parents=True)
            old = _chdir(subdir)
            try:
                self.assertEqual(project_root(), root)
                self.assertEqual(
                    log_db_path(), root / LOG_DIR_NAME / LOG_DB_NAME
                )
            finally:
                os.chdir(old)

    def test_falls_back_to_cwd_outside_a_repository(self):
        with TemporaryDirectory() as tmp:
            old = _chdir(tmp)
            try:
                self.assertEqual(project_root(), Path(tmp))
                self.assertEqual(
                    log_db_path(), Path(tmp) / LOG_DIR_NAME / LOG_DB_NAME
                )
            finally:
                os.chdir(old)


class _StubModel:
    """Just enough of the llm Model API to build a real Response object."""

    model_id = "stub/test-model"
    supports_schema = False
    supports_conversation = True
    supports_tools = True
    supported_server_side_tools = ()

    class Options(dict):
        pass


def _real_response(text="Hello from the model"):
    """A completed ``llm`` Response, ready for ``log_to_db`` without a model call."""
    from llm.models import Prompt, Response
    from llm.parts import Message, TextPart

    model = _StubModel()
    response = Response(
        prompt=Prompt("Say hello", model=model), model=model, stream=False
    )
    now = time.time()
    response._start = now - 0.05
    response._end = now
    response.input_tokens = 4
    response.output_tokens = 9
    response._loaded_messages = [
        Message(role="assistant", parts=[TextPart(text=text)])
    ]
    response._done = True
    return response


class OpenLogDatabaseTests(unittest.TestCase):
    def test_creates_the_database_under_the_project_root(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _run_git("init", "-q", cwd=root)
            start = root / "src" / "pkg"
            start.mkdir(parents=True)
            old = _chdir(start)
            try:
                db = open_log_database()
                expected = root / LOG_DIR_NAME / LOG_DB_NAME
                main_db = next(db.query("pragma database_list"))
                self.assertEqual(Path(main_db["file"]), expected)
                self.assertTrue(expected.is_file())

                # The schema is the llm library's, so llm tooling can read it.
                tables = {
                    row["name"]
                    for row in db.query(
                        "select name from sqlite_master where type = 'table'"
                    )
                }
                for table in ("threads", "turns", "messages", "parts"):
                    self.assertIn(table, tables)

                # End to end: a real llm Response lands in the database.
                response = _real_response()
                response.log_to_db(db)

                turns = list(db.query("select * from turns"))
                self.assertEqual(len(turns), 1)
                self.assertEqual(turns[0]["model"], "stub/test-model")
                self.assertEqual(turns[0]["input_tokens"], 4)
                self.assertEqual(turns[0]["output_tokens"], 9)
                # ~50ms apart; integer truncation keeps it just under 50.
                self.assertGreaterEqual(turns[0]["duration_ms"], 40)
                self.assertLessEqual(turns[0]["duration_ms"], 50)

                prompts = [
                    row["text"]
                    for row in db.query("select * from parts where text is not null")
                ]
                self.assertIn("Say hello", prompts)
                self.assertIn("Hello from the model", prompts)

                threads = list(db.query("select * from threads"))
                self.assertEqual(len(threads), 1)
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
