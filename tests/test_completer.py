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
import tempfile
import unittest
from pathlib import Path

from IPython.core.interactiveshell import InteractiveShell

from ipyllm import load_ipython_extension, unload_ipython_extension
from ipyllm.completer import (
    at_file_matcher,
    fuzzy_file_matcher,
    install_completer,
    symbol_matcher,
    uninstall_completer,
)


class FakeContext:
    """Minimal stand-in for IPython's ``CompletionContext`` used by the matcher."""

    def __init__(
        self,
        token: str,
        text_until_cursor: str,
        limit: int | None = None,
        full_text: str | None = None,
        cursor_line: int = 0,
    ):
        self.token = token
        self.text_until_cursor = text_until_cursor
        self.limit = limit
        self.full_text = full_text if full_text is not None else text_until_cursor
        self.cursor_line = cursor_line


def texts(result: dict) -> list[str]:
    return [getattr(completion, "text", completion) for completion in result["completions"]]


class AtFileMatcherTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "alpha.py").write_text("alpha = 1\n", encoding="utf-8")
        (self.root / "beta.txt").write_text("beta", encoding="utf-8")
        self.sub = self.root / "sub"
        self.sub.mkdir()
        (self.sub / "gamma.py").write_text("gamma = 3\n", encoding="utf-8")
        self._old_cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self._old_cwd)

    def tearDown(self):
        self._tmp.cleanup()

    def test_lists_files_and_directories(self):
        result = at_file_matcher(FakeContext("", "prefix @"))
        self.assertEqual(texts(result), ["alpha.py", "beta.txt", "sub/"])
        self.assertTrue(result["suppress"])

    def test_directories_are_marked_with_trailing_slash(self):
        result = at_file_matcher(FakeContext("sub", "prefix @sub"))
        self.assertEqual(texts(result), ["sub/"])

    def test_filters_by_prefix(self):
        result = at_file_matcher(FakeContext("al", "prefix @al"))
        self.assertEqual(texts(result), ["alpha.py"])

    def test_completes_into_subdirectory(self):
        result = at_file_matcher(FakeContext("sub/", "prefix @sub/"))
        self.assertEqual(texts(result), ["gamma.py"])

    def test_prefix_matching_within_subdirectory(self):
        result = at_file_matcher(FakeContext("sub/ga", "prefix @sub/ga"))
        self.assertEqual(texts(result), ["gamma.py"])

    def test_does_not_trigger_for_in_word_at(self):
        result = at_file_matcher(FakeContext("", "email user@"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_does_not_trigger_without_at(self):
        result = at_file_matcher(FakeContext("alpha", "prefix alpha"))
        self.assertEqual(texts(result), [])

    def test_suppresses_competing_matchers_only_when_matching(self):
        self.assertTrue(at_file_matcher(FakeContext("a", "x @a"))["suppress"])
        self.assertFalse(at_file_matcher(FakeContext("", "email user@"))["suppress"])

    def test_empty_directory_yields_no_match(self):
        empty = self.root / "empty"
        empty.mkdir()
        result = at_file_matcher(FakeContext("empty/", "x @empty/"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_unreadable_directory_yields_no_match(self):
        blocked = self.root / "blocked"
        blocked.mkdir()
        os.chmod(blocked, 0)
        try:
            result = at_file_matcher(FakeContext("blocked/", "x @blocked/"))
            self.assertEqual(texts(result), [])
        finally:
            os.chmod(blocked, 0o755)


class FuzzyFileMatcherTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "alpha.py").write_text("alpha = 1\n", encoding="utf-8")
        (self.root / "beta.txt").write_text("beta", encoding="utf-8")
        sub = self.root / "sub"
        sub.mkdir()
        (sub / "gamma.py").write_text("gamma = 3\n", encoding="utf-8")
        data = self.root / "data"
        data.mkdir()
        (data / "customer_data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        reports = self.root / "reports"
        reports.mkdir()
        (reports / "sales_report_2023.xlsx").write_bytes(b"")
        # Excluded directories must never surface in the fuzzy index.
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
        (self.root / "__pycache__").mkdir()
        (self.root / "__pycache__" / "alpha.cpython-311.pyc").write_bytes(b"")
        self._old_cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self._old_cwd)

    def tearDown(self):
        self._tmp.cleanup()

    def test_empty_query_lists_first_tree_entries(self):
        result = fuzzy_file_matcher(FakeContext("", "prefix @@", limit=4))
        self.assertEqual(
            texts(result), ["@alpha.py", "@beta.txt", "@data/", "@reports/"]
        )
        self.assertTrue(result["suppress"])

    def test_excluded_directories_are_not_indexed(self):
        result = fuzzy_file_matcher(FakeContext("", "prefix @@", limit=50))
        self.assertNotIn("@.git/", texts(result))
        self.assertNotIn("@__pycache__/", texts(result))

    def test_fuzzy_matches_transposed_or_misspelled_names(self):
        result = fuzzy_file_matcher(FakeContext("", "prefix @@alpy"))
        self.assertEqual(texts(result)[0], "@alpha.py")
        self.assertTrue(result["suppress"])

    def test_fuzzy_matches_across_subdirectories(self):
        result = fuzzy_file_matcher(FakeContext("", "prefix @@gamma py"))
        self.assertEqual(texts(result)[0], "@sub/gamma.py")

    def test_fuzzy_matches_loose_multi_word_query(self):
        result = fuzzy_file_matcher(FakeContext("", "%llm summarize @@cust data"))
        # The directory and the file both surface; the file is a top hit.
        self.assertEqual(texts(result)[:2], ["@data/", "@data/customer_data.csv"])

    def test_completions_are_single_at_references(self):
        result = fuzzy_file_matcher(FakeContext("", "prefix @@alpy"))
        self.assertTrue(result["completions"])
        for completion in result["completions"]:
            self.assertTrue(completion.text.startswith("@"))
            self.assertNotIn("@@", completion.text)

    def test_matched_fragment_covers_trigger_and_query(self):
        result = fuzzy_file_matcher(FakeContext("", "prefix @@gamma py"))
        self.assertEqual(result["matched_fragment"], "@@gamma py")

    def test_does_not_trigger_for_single_at(self):
        result = fuzzy_file_matcher(FakeContext("", "prefix @alpha"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_does_not_trigger_for_in_word_trigger(self):
        result = fuzzy_file_matcher(FakeContext("", "email user@@x"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_no_match_for_nonsense_query(self):
        result = fuzzy_file_matcher(FakeContext("", "prefix @@zzqqxx"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_respects_context_limit(self):
        result = fuzzy_file_matcher(FakeContext("", "prefix @@alpy", limit=1))
        self.assertEqual(len(result["completions"]), 1)


class SymbolMatcherTests(unittest.TestCase):
    """The matcher completes session symbols inside a ``%llm`` prompt only."""

    def setUp(self):
        self._shell = InteractiveShell.instance()
        self._saved = dict(self._shell.user_ns)
        self._shell.user_ns.clear()
        self._shell.user_ns.update(
            {
                "customer_data": 1,
                "sales_report": 2,
                "model": 3,
                "alpha": 4,
                "_private": 5,
                "__dunder__": 6,
            }
        )

    def tearDown(self):
        self._shell.user_ns.clear()
        self._shell.user_ns.update(self._saved)

    def test_completes_partial_symbol(self):
        result = symbol_matcher(FakeContext("", "%llm explain cust"))
        self.assertEqual(texts(result)[0], "customer_data")
        self.assertTrue(result["suppress"])

    def test_fuzzy_matches_misspelled_symbol(self):
        result = symbol_matcher(FakeContext("", "%llm look at custm"))
        self.assertEqual(texts(result)[0], "customer_data")

    def test_triggers_on_any_line_of_cell_magic(self):
        result = symbol_matcher(
            FakeContext(
                "",
                "explain cust",
                full_text="%%llm\nexplain cust",
                cursor_line=1,
            )
        )
        self.assertEqual(texts(result)[0], "customer_data")

    def test_excludes_private_and_dunder_names(self):
        # "private" strongly resembles the private name ``_private``; the filter
        # must keep it (and ``__dunder__``) out regardless of which visible
        # names the query happens to fuzzy-match.
        result = symbol_matcher(FakeContext("", "%llm private"))
        for name in texts(result):
            self.assertFalse(name.startswith("_"), f"private name {name} surfaced")
        self.assertNotIn("_private", texts(result))
        self.assertNotIn("__dunder__", texts(result))

    def test_includes_visible_names(self):
        result = symbol_matcher(FakeContext("", "%llm alph"))
        self.assertEqual(texts(result)[0], "alpha")

    def test_no_trigger_outside_llm_prompt(self):
        result = symbol_matcher(FakeContext("cust", "cust"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_no_trigger_on_other_magic(self):
        result = symbol_matcher(FakeContext("", "%timeit cust"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_no_trigger_when_magic_name_is_longer(self):
        result = symbol_matcher(FakeContext("", "%llmsomething cust"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_no_trigger_on_double_percent_longer_magic(self):
        result = symbol_matcher(FakeContext("", "%%llmsomething cust"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_no_trigger_when_first_line_is_not_the_magic(self):
        result = symbol_matcher(
            FakeContext("", "%llm cust", full_text="x\n%llm cust", cursor_line=1)
        )
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_defers_to_file_matcher_for_at_reference(self):
        result = symbol_matcher(FakeContext("", "%llm @cust"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_defers_to_fuzzy_file_matcher_for_double_at(self):
        result = symbol_matcher(FakeContext("", "%llm @@cust"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_empty_word_yields_no_completion(self):
        result = symbol_matcher(FakeContext("", "%llm "))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_nonsense_word_yields_no_match(self):
        result = symbol_matcher(FakeContext("", "%llm zzqqxx"))
        self.assertEqual(texts(result), [])
        self.assertFalse(result["suppress"])

    def test_completions_are_bare_namespace_names(self):
        result = symbol_matcher(FakeContext("", "%llm cust"))
        self.assertTrue(result["completions"])
        for completion in result["completions"]:
            self.assertEqual(completion.type, "namespace")
            self.assertNotIn("@", completion.text)
            self.assertNotIn("/", completion.text)

    def test_matched_fragment_is_the_word_being_typed(self):
        result = symbol_matcher(FakeContext("", "%llm cust"))
        self.assertEqual(result["matched_fragment"], "cust")

    def test_respects_context_limit(self):
        result = symbol_matcher(FakeContext("", "%llm cust", limit=1))
        self.assertEqual(len(result["completions"]), 1)


class CompleterInstallTests(unittest.TestCase):
    def test_install_and_uninstall_toggle_the_matchers(self):
        shell = InteractiveShell.instance()
        install_completer(shell)
        install_completer(shell)  # idempotent

        for matcher in (at_file_matcher, fuzzy_file_matcher, symbol_matcher):
            self.assertEqual(shell.Completer.custom_matchers.count(matcher), 1)

        uninstall_completer(shell)
        uninstall_completer(shell)  # safe when absent

        for matcher in (at_file_matcher, fuzzy_file_matcher, symbol_matcher):
            self.assertNotIn(matcher, shell.Completer.custom_matchers)

    def test_extension_load_installs_and_unload_removes_the_matchers(self):
        shell = InteractiveShell.instance()
        for matcher in (at_file_matcher, fuzzy_file_matcher, symbol_matcher):
            self.assertNotIn(matcher, shell.Completer.custom_matchers)
        self.addCleanup(unload_ipython_extension, shell)

        load_ipython_extension(shell)
        for matcher in (at_file_matcher, fuzzy_file_matcher, symbol_matcher):
            self.assertIn(matcher, shell.Completer.custom_matchers)


if __name__ == "__main__":
    unittest.main()
